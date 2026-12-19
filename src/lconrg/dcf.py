"""Calculate annual, single-currency pre-tax project cash flows."""

from dataclasses import dataclass, field, replace
from math import fsum, isfinite

import numpy as np
import pandas as pd

from ._ledger import _dated_values, _discount_factors, _profile
from .fx import _finite, _require_currency
from .scenario import (
    _MAX_LEDGER_YEARS,
    COST_COLUMNS,
    Profile,
    YearMapping,
    calendar_year,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class DCFProject:
    """Annual project receipts and outlays in one currency's major units.

    Schedules accept year mappings or Series. Unscheduled amounts are zero.
    Use the total from :func:`lconrg.calculate_annual_revenue` for operating
    revenue. Revenue and operating costs may be signed. Positive operating
    costs reduce EBITDA. Enter capex, major maintenance, decommissioning and
    residual value as nonnegative amounts. Residual value is a receipt.

    The base year has a discount factor of one. Match the discount rate to
    the price basis of all schedules, using either nominal amounts and a
    nominal rate or a common real price base and a real rate.
    Provide both ``cash_flow_basis`` and ``discount_rate_basis`` to check this
    convention. With both omitted, the calculation uses the supplied rate
    and the basis remains unspecified.
    """

    currency: str
    base_year: int
    discount_rate: float
    revenue: YearMapping | pd.Series = field(default_factory=dict)
    operating_costs: YearMapping | pd.Series = field(default_factory=dict)
    capex: YearMapping | pd.Series = field(default_factory=dict)
    major_maintenance: YearMapping | pd.Series = field(default_factory=dict)
    decommissioning: YearMapping | pd.Series = field(default_factory=dict)
    residual_value: YearMapping | pd.Series = field(default_factory=dict)
    cash_flow_basis: str | None = None
    discount_rate_basis: str | None = None

    def _validate_basis(self) -> None:
        if self.cash_flow_basis is None and self.discount_rate_basis is None:
            return
        for field_name, basis in (
            ("cash_flow_basis", self.cash_flow_basis),
            ("discount_rate_basis", self.discount_rate_basis),
        ):
            if not isinstance(basis, str) or basis not in ("real", "nominal"):
                raise ValueError(f"{field_name} must be 'real' or 'nominal'.")
        if self.cash_flow_basis != self.discount_rate_basis:
            raise ValueError(
                f"DCF cash-flow basis {self.cash_flow_basis!r} does not match "
                f"discount-rate basis {self.discount_rate_basis!r}."
            )


@dataclass(frozen=True, slots=True)
class DCFResult:
    """Annual cash-flow ledger and total net present value in major units."""

    currency: str
    annual_cashflows: pd.DataFrame
    npv: float


def calculate_dcf(project: DCFProject) -> DCFResult:
    """Calculate an unlevered pre-tax DCF from explicit annual schedules.

    The ledger has one row per calendar year from the first scheduled amount
    to the last. It includes EBITDA, capex, lifecycle outlays, residual
    receipts, net cash, and discounted annual and cumulative cash. Lifecycle
    outlays are shown separately from the residual credit. NPV is the final
    cumulative discounted balance. Years before the base compound forward.
    No within-year timing, FX, inflation, tax or financing is calculated.
    """
    return _calculate_dcf(project)


_DCF_COSTS = {
    "operating_costs": tuple(
        column.removesuffix("_gbp") for column in COST_COLUMNS[1:]
    ),
    "capex": ("capital",),
    "major_maintenance": ("major_maintenance",),
    "decommissioning": ("decommissioning",),
    "residual_value": ("residual_value",),
    "development": ("development_cost",),
}


def _dcf_schedules(
    project: DCFProject, shared_ledger: pd.DataFrame | None
) -> dict[str, dict[int, float]]:
    schedules = {"revenue": _dated_values(project.revenue, "Revenue")}
    if shared_ledger is not None:
        mapped = {column for columns in _DCF_COSTS.values() for column in columns}
        if unmapped := set(shared_ledger.columns) - mapped - {"generation_mwh"}:
            raise ValueError(f"Unmapped shared cost components: {sorted(unmapped)}.")
    for name, columns in _DCF_COSTS.items():
        if shared_ledger is not None:
            amounts_by_column = shared_ledger.reindex(columns=columns, fill_value=0.0)
            sign = -1 if name == "residual_value" else 1
            schedules[name] = {
                year: sign * fsum(row)
                for year, row in zip(
                    amounts_by_column.index,
                    amounts_by_column.itertuples(index=False, name=None),
                    strict=True,
                )
            }
            continue
        if name == "development":
            continue
        label = name.replace("_", " ").capitalize()
        amounts = _dated_values(getattr(project, name), label)
        if name != "operating_costs" and any(amount < 0 for amount in amounts.values()):
            raise ValueError(f"{label} must be nonnegative.")
        schedules[name] = amounts
    return schedules


def _calculate_dcf(
    project: DCFProject, shared_ledger: pd.DataFrame | None = None
) -> DCFResult:
    project._validate_basis()
    _require_currency(project.currency)
    base_year = calendar_year(project.base_year)
    rate = _finite(project.discount_rate, "Discount rate")
    if rate <= -1:
        raise ValueError("Discount rate must be greater than -100%.")

    schedules = _dcf_schedules(project, shared_ledger)
    scheduled_years = {year for schedule in schedules.values() for year in schedule}
    if not scheduled_years:
        raise ValueError("A project must define at least one cash-flow year.")
    first, last = min(scheduled_years), max(scheduled_years)
    if min(first, base_year) < 1 or max(last, base_year) > 9999:
        raise ValueError("Cash-flow years and the base year must be from 1 to 9999.")
    if last - first + 1 > _MAX_LEDGER_YEARS:
        raise ValueError(f"The maximum cash-flow span is {_MAX_LEDGER_YEARS} years.")

    years = pd.RangeIndex(first, last + 1, name="year")
    ledger = pd.DataFrame(
        {
            name: pd.Series(amounts, dtype=float).reindex(years, fill_value=0.0)
            for name, amounts in schedules.items()
        },
        index=years,
    )
    ledger["discount_factor"] = _discount_factors(rate, base_year, years)
    range_error = "The inputs produce cash flows outside the supported numeric range."
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            ledger["ebitda"] = ledger["revenue"] - ledger["operating_costs"]
            ledger["lifecycle_costs"] = (
                ledger["major_maintenance"] + ledger["decommissioning"]
            )
            cash = ledger[list(schedules)].copy()
            outlays = [
                name for name in _DCF_COSTS if name in cash and name != "residual_value"
            ]
            cash[outlays] = -cash[outlays]
            ledger["net_cash"] = [
                fsum(row) for row in cash.itertuples(index=False, name=None)
            ]
            ledger["discounted_net_cash"] = (
                ledger["net_cash"] * ledger["discount_factor"]
            )
        zeroed = ledger["net_cash"].ne(0) & ledger["discounted_net_cash"].eq(0)
        if zeroed.any() or not np.isfinite(ledger.to_numpy()).all():
            raise ValueError(range_error)
        discounted = ledger["discounted_net_cash"].to_list()
        # Accurate prefixes keep small receipts visible when large flows cancel.
        cumulative = [fsum(discounted[:end]) for end in range(1, len(years) + 1)]
    except OverflowError as exc:
        raise ValueError(range_error) from exc

    ledger["cumulative_discounted_cash"] = cumulative
    if shared_ledger is not None:
        ledger["generation_mwh"] = shared_ledger.generation_mwh.reindex(
            years, fill_value=0.0
        )
    return DCFResult(project.currency, ledger, cumulative[-1])


@dataclass(frozen=True, slots=True)
class DCFBreakEvenTariffs:
    """Break-even prices per net MWh and the inputs to both price divisions.

    Prices and the residual PV are in the project's currency. The residual
    PV includes lifecycle costs less residual value and non-energy revenue.
    """

    currency: str
    flat_price_per_mwh: float
    indexed_price_per_mwh: float
    residual_cost_pv: float
    flat_revenue_weight_mwh: float
    indexed_revenue_weight_mwh: float


def calculate_dcf_break_even_tariffs(
    project: DCFProject,
    generation_mwh: YearMapping | pd.Series,
    *,
    index_multiplier: Profile = 1.0,
) -> DCFBreakEvenTariffs:
    """Solve flat and index-linked tariffs for zero annual pre-tax project NPV.

    Supply only non-energy receipts in ``project.revenue``. Omitted output
    years produce zero MWh, and outlays and non-energy receipts in these
    years still enter the DCF. Generation must be nonnegative and total
    discounted generation must be positive.

    Flat prices use the price basis of the project cash flows. Supply
    strictly positive, dimensionless index multipliers, one per supplied
    generation year or a scalar repeated across those years. The linked price
    is in the caller's index reference units. Multiply it by each year's
    multiplier to price that year's energy receipts in the project cash-flow
    basis. The multipliers do not change other receipts, costs or discounting.
    Either price may be negative if other receipts exceed net costs.
    Raises ValueError if either tariff produces unrepresentable project cash
    flows or leaves a material NPV after repricing.
    """
    generation = _dated_values(generation_mwh, "Net generation in MWh")
    if any(volume < 0 for volume in generation.values()):
        raise ValueError("Net generation must be nonnegative.")
    if not any(generation.values()):
        raise ValueError("Discounted generation must be positive.")

    years = pd.Index(sorted(generation), name="year")
    multipliers = _profile(index_multiplier, years, "Index multiplier").to_numpy()
    if (multipliers <= 0).any():
        raise ValueError("Index multipliers must be positive.")

    # Include generation-only years in the same valuation calendar as cash.
    revenue = dict.fromkeys(generation, 0.0)
    revenue.update(_dated_values(project.revenue, "Revenue"))
    project = replace(project, revenue=revenue)
    result = calculate_dcf(project)
    discount = result.annual_cashflows.loc[years, "discount_factor"].to_numpy()
    volume = pd.Series(generation, dtype=float).reindex(years).to_numpy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        flat_weights = volume * discount
        indexed_weights = flat_weights * multipliers

    flat_weight = _revenue_weight(flat_weights, volume, "Discounted generation")
    indexed_weight = _revenue_weight(
        indexed_weights, volume, "Discounted indexed generation"
    )
    residual_cost = -result.npv
    producing = volume > 0
    flat_price, flat_receipts = _break_even_price(
        residual_cost, flat_weight, volume[producing], 1.0, "tariff"
    )
    indexed_price, indexed_receipts = _break_even_price(
        residual_cost,
        indexed_weight,
        volume[producing],
        multipliers[producing],
        "tariff",
    )
    for receipts in (flat_receipts, indexed_receipts):
        _check_break_even_repricing(
            project, revenue, years[producing], receipts, result.npv, "tariff"
        )
    return DCFBreakEvenTariffs(
        result.currency,
        flat_price,
        indexed_price,
        residual_cost,
        flat_weight,
        indexed_weight,
    )


@dataclass(frozen=True, slots=True)
class DCFBreakEvenCapacityRates:
    """Flat and indexed rates in project currency per billed kW-year.

    The residual cost PV is the signed amount to recover in the DCF base
    year, before the capacity receipts priced here. The flat weight is
    discounted billed kW-years and the indexed weight also applies the
    caller's index multipliers.
    """

    currency: str
    flat_rate_per_kw_year: float
    indexed_rate_per_kw_year: float
    residual_cost_pv: float
    flat_revenue_weight_kw_years: float
    indexed_revenue_weight_kw_years: float


def calculate_dcf_break_even_capacity_rates(
    project: DCFProject,
    billed_capacity_kw: YearMapping | pd.Series,
    *,
    index_multiplier: Profile = 1.0,
) -> DCFBreakEvenCapacityRates:
    """Solve flat and index-linked rates for zero annual pre-tax project NPV.

    Supply the full unlevered project DCF before the capacity stream being
    priced. Include achieved energy receipts, all energy and other costs,
    separate receipts (including any other capacity receipts), and residual
    value. Include each receipt once.

    Supply paid or de-rated kW for each annual billing period of the capacity
    contract. One full year at 1 billed kW contributes 1 billed kW-year. Omitted
    and zero capacity years earn no capacity receipts. Billed capacity is
    independent of generation and must be nonnegative and positive in at
    least one year. The DCF base year and discount rate apply to all cash and
    capacity years, including when a year appears only in the capacity schedule.

    The flat rate is in the cash-flow price basis, with nominal cash and a
    nominal discount rate or a common real price base and a real rate. Supply
    positive dimensionless index multipliers as a scalar or for each supplied
    capacity year. The indexed rate uses the caller's index reference basis.
    Multiply it by the same year's multiplier to express the annual rate in
    the cash-flow basis, then by billed kW to get annual receipts. Either
    rate can be negative, which is an NPV result rather than a bid floor.
    """
    capacity = _dated_values(billed_capacity_kw, "Billed capacity in kW")
    if any(kw < 0 for kw in capacity.values()):
        raise ValueError("Billed capacity must be nonnegative.")
    if not any(capacity.values()):
        raise ValueError("Discounted billed capacity must be positive.")

    years = pd.Index(sorted(capacity), name="year")
    multipliers = _profile(
        index_multiplier, years, "Index multiplier", year_scope="contract years"
    )
    if (multipliers <= 0).any():
        raise ValueError("Index multipliers must be positive.")

    # Keep cash outside the contract and add rows for any capacity-only years.
    revenue = dict.fromkeys(capacity, 0.0)
    revenue.update(_dated_values(project.revenue, "Revenue"))
    project = replace(project, revenue=revenue)
    result = calculate_dcf(project)
    discount = result.annual_cashflows.loc[years, "discount_factor"].to_numpy()
    billed_kw = pd.Series(capacity, dtype=float).reindex(years).to_numpy()
    factors = multipliers.to_numpy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        flat_weights = billed_kw * discount
        indexed_weights = flat_weights * factors
    flat_weight = _revenue_weight(flat_weights, billed_kw, "Discounted billed capacity")
    indexed_weight = _revenue_weight(
        indexed_weights, billed_kw, "Discounted indexed billed capacity"
    )

    eligible = billed_kw > 0
    residual_cost = -result.npv
    flat_rate, flat_receipts = _break_even_price(
        residual_cost, flat_weight, billed_kw[eligible], 1.0, "capacity rate"
    )
    indexed_rate, indexed_receipts = _break_even_price(
        residual_cost,
        indexed_weight,
        billed_kw[eligible],
        factors[eligible],
        "capacity rate",
    )
    for receipts in (flat_receipts, indexed_receipts):
        _check_break_even_repricing(
            project, revenue, years[eligible], receipts, result.npv, "capacity rate"
        )
    return DCFBreakEvenCapacityRates(
        result.currency,
        flat_rate,
        indexed_rate,
        residual_cost,
        flat_weight,
        indexed_weight,
    )


def _check_break_even_repricing(
    project: DCFProject,
    revenue: dict[int, float],
    years: pd.Index,
    receipts: np.ndarray,
    baseline_npv: float,
    label: str,
) -> None:
    if baseline_npv == 0:
        return
    range_error = f"The {label} produces unrepresentable project cash flows."
    combined_revenue = revenue.copy()
    for year, receipt in zip(years, receipts, strict=True):
        existing = revenue[year]
        combined_revenue[year] = existing + float(receipt)
        if combined_revenue[year] == existing:
            raise ValueError(range_error)
    try:
        repriced = calculate_dcf(replace(project, revenue=combined_revenue))
    except ValueError as exc:
        raise ValueError(range_error) from exc
    # Allow cancellation noise in large gross cash flows with a small net PV,
    # while bounding the error relative to even a very small amount being priced.
    relative_tolerance = max(1e-12, min(1e-4, 1e-7 / abs(baseline_npv)))
    if abs(repriced.npv / baseline_npv) > relative_tolerance:
        raise ValueError(range_error)


def _revenue_weight(weights: np.ndarray, volume: np.ndarray, label: str) -> float:
    range_error = f"{label} must be positive and within the supported numeric range."
    if not np.isfinite(weights).all() or ((weights == 0) & (volume > 0)).any():
        raise ValueError(range_error)
    try:
        return fsum(weights)
    except OverflowError as exc:
        raise ValueError(range_error) from exc


def _break_even_price(
    residual_cost: float,
    weight: float,
    volume: np.ndarray,
    multiplier: np.ndarray | float,
    label: str,
) -> tuple[float, np.ndarray]:
    price = residual_cost / weight
    if not isfinite(price) or (price == 0 and residual_cost != 0):
        raise ValueError(
            f"The break-even {label} is outside the supported numeric range."
        )
    with np.errstate(over="ignore", under="ignore"):
        annual_prices = price * multiplier
        receipts = annual_prices * volume
    if not np.isfinite(receipts).all() or (price != 0 and (receipts == 0).any()):
        raise ValueError(f"The break-even {label} produces unrepresentable receipts.")
    return price, receipts
