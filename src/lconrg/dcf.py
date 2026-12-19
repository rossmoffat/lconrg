"""Calculate annual, single-currency pre-tax project cash flows."""

from dataclasses import dataclass, field, replace
from math import fsum, isfinite

import numpy as np
import pandas as pd

from ._ledger import _dated_values, _discount_factors, _profile
from .fx import _finite, _require_currency
from .scenario import _MAX_LEDGER_YEARS, Profile, YearMapping, calendar_year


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
    _require_currency(project.currency)
    base_year = calendar_year(project.base_year)
    rate = _finite(project.discount_rate, "Discount rate")
    if rate <= -1:
        raise ValueError("Discount rate must be greater than -100%.")

    schedules = {}
    for name, schedule in (
        ("revenue", project.revenue),
        ("operating_costs", project.operating_costs),
        ("capex", project.capex),
        ("major_maintenance", project.major_maintenance),
        ("decommissioning", project.decommissioning),
        ("residual_value", project.residual_value),
    ):
        label = name.replace("_", " ").capitalize()
        amounts = _dated_values(schedule, label)
        if name not in {"revenue", "operating_costs"} and any(
            amount < 0 for amount in amounts.values()
        ):
            raise ValueError(f"{label} must be nonnegative.")
        schedules[name] = amounts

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
            ledger["net_cash"] = [
                fsum((revenue, -opex, -capex, -maintenance, -decommissioning, residual))
                for revenue, opex, capex, maintenance, decommissioning, residual in (
                    ledger[list(schedules)].itertuples(index=False, name=None)
                )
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
    result = calculate_dcf(replace(project, revenue=revenue))
    discount = result.annual_cashflows.loc[years, "discount_factor"].to_numpy()
    volume = pd.Series(generation, dtype=float).reindex(years).to_numpy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        flat_weights = volume * discount
        indexed_weights = flat_weights * multipliers

    flat_weight = _tariff_weight(flat_weights, volume, "Discounted generation")
    indexed_weight = _tariff_weight(
        indexed_weights, volume, "Discounted indexed generation"
    )
    residual_cost = -result.npv
    producing = volume > 0
    flat_price = _tariff_price(residual_cost, flat_weight, volume[producing], 1.0)
    indexed_price = _tariff_price(
        residual_cost, indexed_weight, volume[producing], multipliers[producing]
    )
    return DCFBreakEvenTariffs(
        result.currency,
        flat_price,
        indexed_price,
        residual_cost,
        flat_weight,
        indexed_weight,
    )


def _tariff_weight(weights: np.ndarray, volume: np.ndarray, label: str) -> float:
    range_error = f"{label} must be positive and within the supported numeric range."
    if not np.isfinite(weights).all() or ((weights == 0) & (volume > 0)).any():
        raise ValueError(range_error)
    try:
        return fsum(weights)
    except OverflowError as exc:
        raise ValueError(range_error) from exc


def _tariff_price(
    residual_cost: float,
    weight: float,
    volume: np.ndarray,
    multiplier: np.ndarray | float,
) -> float:
    price = residual_cost / weight
    if not isfinite(price) or (price == 0 and residual_cost != 0):
        raise ValueError(
            "The break-even tariff is outside the supported numeric range."
        )
    with np.errstate(over="ignore", under="ignore"):
        annual_prices = price * multiplier
        receipts = annual_prices * volume
    if not np.isfinite(receipts).all() or (price != 0 and (receipts == 0).any()):
        raise ValueError("The break-even tariff produces unrepresentable receipts.")
    return price
