"""Calculate annual, single-currency pre-tax project cash flows."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from math import fsum, isfinite

import numpy as np
import pandas as pd

from ._ledger import (
    _dated_discount_factors,
    _dated_values,
    _dated_year_fractions,
    _discount_factors,
    _profile,
)
from .dated import (
    Timeline,
    _cpi_source,
    date_month,
    financial_period,
    inflation_levels,
    month,
    month_text,
)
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
    """Annual inputs for a single-currency, pre-tax, unlevered project DCF.

    Use one price basis for every receipt and outlay. For a real calculation,
    express all cash amounts in the same year's purchasing power and supply a
    real rate. For a nominal calculation, use payment-year money and a nominal
    rate. This class does not inflate amounts, translate currency, or calculate
    tax, debt service or equity returns.

    Parameters
    ----------
    currency : {"GBP", "EUR", "USD"}
        Currency of every input and output. Use major units, for example
        1_000_000 for GBP 1 million, not 1_000.
    base_year : int
        Discount valuation year. In the annual calculation its discount
        factor is one and earlier years compound forward. For dated shared
        costs it contains the exact valuation date. Set the purchasing-power
        period of real prices separately.
    discount_rate : float
        Annual rate as a fraction, for example 0.08 for 8%, greater than -1.
    revenue : mapping or pandas.Series, optional
        Total receipts by year, default empty. Negative values are allowed.
        Include each revenue stream once. A break-even calculation must exclude
        the specific stream being priced, while keeping all other receipts.
    operating_costs : mapping or pandas.Series, optional
        Operating cash outlays by year, default empty. Positive costs reduce
        EBITDA; negative amounts are operating credits.
    capex : mapping or pandas.Series, optional
        Nonnegative investment cash outlays by year, default empty.
    major_maintenance : mapping or pandas.Series, optional
        Nonnegative major maintenance outlays by year, default empty.
    decommissioning : mapping or pandas.Series, optional
        Nonnegative closure costs by year, default empty.
    residual_value : mapping or pandas.Series, optional
        Nonnegative terminal or disposal receipts by year, default empty.
        Enter receipts as positive amounts, not as negative capex.
    cash_flow_basis : {"real", "nominal"} or None, optional
        Basis of the supplied cash amounts, default None. With an explicit
        basis, also supply a matching ``discount_rate_basis``.
    discount_rate_basis : {"real", "nominal"} or None, optional
        Basis of the supplied rate, default None. If both basis fields are
        omitted, no real/nominal consistency check is made. A dated shared
        GBP project can apply a real rate to nominal cash using monthly CPI.

    Notes
    -----
    Schedules can be sparse: an omitted year has no cash in that category.
    Integer calendar years are simplest. Date-like keys map to calendar years,
    with at most one entry per calendar year in each schedule. For
    ``SharedAnnualCosts`` portfolio members, leave the independent DCF cost
    schedules out; the portfolio calculation resolves those costs from the
    plant and scenario instead.

    Examples
    --------
    GBP 100 of capex in the valuation year and GBP 110 of receipts in the
    following year break even at 10%:

    >>> from lconrg import DCFProject, calculate_dcf
    >>> project = DCFProject(
    ...     currency="GBP", base_year=2029, discount_rate=0.10,
    ...     capex={2029: 100}, revenue={2030: 110},
    ...     cash_flow_basis="real", discount_rate_basis="real",
    ... )
    >>> abs(calculate_dcf(project).npv) < 1e-10
    True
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

    def _validate_basis(self, *, dated_shared: bool = False) -> None:
        if self.cash_flow_basis is None and self.discount_rate_basis is None:
            return
        for field_name, basis in (
            ("cash_flow_basis", self.cash_flow_basis),
            ("discount_rate_basis", self.discount_rate_basis),
        ):
            if not isinstance(basis, str) or basis not in ("real", "nominal"):
                raise ValueError(f"{field_name} must be 'real' or 'nominal'.")
        if self.cash_flow_basis != self.discount_rate_basis and not (
            dated_shared and self.cash_flow_basis == "nominal"
        ):
            raise ValueError(
                f"DCF cash-flow basis {self.cash_flow_basis!r} does not match "
                f"discount-rate basis {self.discount_rate_basis!r}."
            )


@dataclass(frozen=True, slots=True)
class DCFResult:
    """Annual project cash flows and their present value.

    Attributes
    ----------
    currency : {'GBP', 'EUR', 'USD'}
        Currency supplied by the project. Monetary values use major units,
        such as pounds rather than pence.
    annual_cashflows : pandas.DataFrame
        One row per integer calendar year from the first to the last
        scheduled cash flow, with zero amounts in gaps. ``ebitda``
        subtracts operating costs from revenue. ``net_cash`` also deducts
        capex, maintenance and decommissioning, and adds residual
        proceeds. Shared-cost results also deduct ``development`` and
        report ``generation_mwh``. ``lifecycle_costs`` is the maintenance
        and decommissioning subtotal. ``discount_factor`` is dimensionless.
        ``discounted_net_cash`` is the product of cash and that factor.
        ``cumulative_discounted_cash`` is the running sum, valued in the
        same base year on every row.
    valuation_date : str or None, optional
        ISO discount valuation date for a dated shared GBP project.
        Its ledger includes an ISO ``payment_date`` per fiscal period. Where
        explicit capacity settlements differ from period ends, the ledger
        has separate rows indexed by service year and ordered by payment
        date. The same service year can therefore occur more than once.
        For annual calculations this is None.
    reporting_price_date : str or None, optional
        Reporting price month (YYYY-MM) for a dated real-hurdle result.
        The ledger retains nominal cash and the PV in valuation-month
        prices alongside the reported PV.
    npv : float
        Sum of discounted net cash in project currency, equal to the final
        cumulative discounted cash. Dated real-hurdle NPV is expressed in
        the reporting price month. A positive value indicates a surplus.

    Notes
    -----
    The amounts follow the supplied cash-flow convention. Keep the input's
    price basis, price year if real, discount year and hurdle alongside the
    ledger when comparing or exporting results.
    """

    currency: str
    annual_cashflows: pd.DataFrame
    npv: float
    valuation_date: str | None = None
    reporting_price_date: str | None = None


def calculate_dcf(project: DCFProject) -> DCFResult:
    """Calculate an unlevered pre-tax DCF from explicit annual schedules.

    Each payment year's net cash is multiplied by
    ``(1 + discount_rate) ** (base_year - year)``. Cash in the valuation
    year has a factor of one. Earlier cash compounds forward when the rate
    is positive. Supply annual amounts in one currency on a compatible price
    basis. Within-year timing, currency and price conversion, tax and
    financing are outside the annual DCF.

    Parameters
    ----------
    project : DCFProject
        Annual schedules and the valuation year, rate and money convention.

    Returns
    -------
    DCFResult
        Annual cash-flow ledger and NPV in the project currency.

    Raises
    ------
    ValueError
        If inputs are invalid, there is no scheduled year, or discounted
        cash cannot be represented.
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
    project: DCFProject,
    shared_ledger: pd.DataFrame | None = None,
    *,
    timeline: Timeline | None = None,
    hurdle_source: str | None = None,
    settled_revenue: Mapping[tuple[int, date], float] | None = None,
) -> DCFResult:
    project._validate_basis(dated_shared=timeline is not None)
    _require_currency(project.currency)
    base_year = calendar_year(project.base_year)
    rate = _finite(project.discount_rate, "Discount rate")
    if rate <= -1:
        raise ValueError("Discount rate must be greater than -100%.")

    schedules = _dcf_schedules(project, shared_ledger)
    settled_years = {year for year, _ in settled_revenue or {}}
    ledger = _dcf_ledger(schedules, base_year, settled_years)
    years = ledger.index
    real_audit = None
    if timeline is None:
        ledger["discount_factor"] = _discount_factors(rate, base_year, years)
    else:
        dates = [financial_period(year, timeline.year_end).end for year in years]
        if settled_revenue:
            ledger, dates = _insert_settled_receipts(ledger, dates, settled_revenue)
        ordinals = np.array([payment.toordinal() for payment in dates])
        ledger["discount_factor"] = _dated_discount_factors(
            rate, timeline.valuation, ordinals
        )
        if project.discount_rate_basis == "real":
            real_audit = _dated_real_audit(
                dates,
                ordinals,
                ledger["discount_factor"].to_numpy(),
                timeline,
                rate,
                hurdle_source,
            )
            real_audit.index = ledger.index
            ledger["discount_factor"] = (
                real_audit["nominal_discount_factor"].to_numpy()
                * real_audit["reporting_rebase_factor"].to_numpy()
            )
    npv = _discount_dcf_cash(ledger, list(schedules), real_audit)
    if shared_ledger is not None:
        generation = shared_ledger.generation_mwh.reindex(years, fill_value=0.0)
        if timeline is not None and settled_revenue:
            ledger["generation_mwh"] = [
                generation.get(year, 0.0)
                if payment == financial_period(year, timeline.year_end).end
                else 0.0
                for year, payment in zip(ledger.index, dates, strict=True)
            ]
        else:
            ledger["generation_mwh"] = generation
    valuation_date = None
    reporting_price_date = None
    if timeline is not None:
        ledger["payment_date"] = [payment.isoformat() for payment in dates]
        valuation_date = timeline.valuation.isoformat()
        if real_audit is not None:
            for column in real_audit:
                ledger[column] = real_audit[column].to_numpy()
            reporting_price_date = month_text(timeline.reporting_month)
    return DCFResult(
        project.currency, ledger, npv, valuation_date, reporting_price_date
    )


def _dcf_ledger(
    schedules: dict[str, dict[int, float]], base_year: int, settled_years: set[int]
) -> pd.DataFrame:
    scheduled_years = {year for schedule in schedules.values() for year in schedule}
    years_with_cash = scheduled_years | settled_years
    if not years_with_cash:
        raise ValueError("A project must define at least one cash-flow year.")
    first, last = min(years_with_cash), max(years_with_cash)
    if min(first, base_year) < 1 or max(last, base_year) > 9999:
        raise ValueError("Cash-flow years and the base year must be from 1 to 9999.")
    if last - first + 1 > _MAX_LEDGER_YEARS:
        raise ValueError(f"The maximum cash-flow span is {_MAX_LEDGER_YEARS} years.")

    years = (
        pd.RangeIndex(min(scheduled_years), max(scheduled_years) + 1, name="year")
        if scheduled_years
        else pd.RangeIndex(0, name="year")
    )
    return pd.DataFrame(
        {
            name: pd.Series(amounts, dtype=float).reindex(years, fill_value=0.0)
            for name, amounts in schedules.items()
        },
        index=years,
    )


def _insert_settled_receipts(
    ledger: pd.DataFrame,
    dates: list[date],
    receipts: Mapping[tuple[int, date], float],
) -> tuple[pd.DataFrame, list[date]]:
    """Add explicit settlements without assigning the year's costs a second time."""
    extra = pd.DataFrame(
        {"revenue": list(receipts.values())},
        index=pd.Index([year for year, _ in receipts], name="year"),
    ).reindex(columns=ledger.columns, fill_value=0.0)
    payments = dates + [payment for _, payment in receipts]
    combined = pd.concat([ledger, extra])
    order = sorted(range(len(combined)), key=lambda i: (payments[i], combined.index[i]))
    return combined.iloc[order], [payments[i] for i in order]


def _discount_dcf_cash(
    ledger: pd.DataFrame, schedule_names: list[str], real_audit: pd.DataFrame | None
) -> float:
    """Calculate signed cash and its present value in the ledger."""
    range_error = "The inputs produce cash flows outside the supported numeric range."
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            ledger["ebitda"] = ledger["revenue"] - ledger["operating_costs"]
            ledger["lifecycle_costs"] = (
                ledger["major_maintenance"] + ledger["decommissioning"]
            )
            cash = ledger[schedule_names].copy()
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
            if real_audit is not None:
                ledger["valuation_month_pv"] = (
                    ledger["net_cash"] * real_audit["nominal_discount_factor"]
                )
        zeroed = ledger["net_cash"].ne(0) & ledger["discounted_net_cash"].eq(0)
        if real_audit is not None:
            zeroed |= ledger["net_cash"].ne(0) & ledger["valuation_month_pv"].eq(0)
        if zeroed.any() or not np.isfinite(ledger.to_numpy()).all():
            raise ValueError(range_error)
        discounted = ledger["discounted_net_cash"].to_list()
        # Accurate prefixes keep small receipts visible when large flows cancel.
        cumulative = [fsum(discounted[:end]) for end in range(1, len(ledger) + 1)]
    except OverflowError as exc:
        raise ValueError(range_error) from exc

    ledger["cumulative_discounted_cash"] = cumulative
    return cumulative[-1]


def _dated_real_audit(
    dates: list[date],
    ordinals: np.ndarray,
    real_discount: np.ndarray,
    timeline: Timeline,
    rate: float,
    hurdle_source: str | None,
) -> pd.DataFrame:
    payment_months = [date_month(payment) for payment in dates]
    valuation_month = date_month(timeline.valuation)
    reporting_month = timeline.reporting_month
    levels = inflation_levels(
        {valuation_month, reporting_month, *payment_months},
        actuals=timeline.actuals,
        forecast=timeline.forecast,
    )
    actuals = timeline.actuals if isinstance(timeline.actuals, Mapping) else {}
    cutoff = max((month(key) for key in actuals.get("months", {})), default=None)
    anchor = min(levels)
    payment_cpi = np.array([levels[key] for key in payment_months])
    valuation_cpi = levels[valuation_month]
    reporting_cpi = levels[reporting_month]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        cpi_discount = valuation_cpi / payment_cpi
        nominal_discount = real_discount * cpi_discount
        reporting_rebase = np.float64(reporting_cpi) / valuation_cpi
        reporting_discount = nominal_discount * reporting_rebase
    for factor in (
        cpi_discount,
        nominal_discount,
        reporting_rebase,
        reporting_discount,
    ):
        if not (np.isfinite(factor) & (factor > 0)).all():
            raise ValueError(
                "The dated CPI discount factors must be positive and finite."
            )
    return pd.DataFrame(
        {
            "year_fraction": _dated_year_fractions(timeline.valuation, ordinals),
            "discount_rate": rate,
            "discount_rate_basis": "real",
            "discount_rate_source": hurdle_source,
            "valuation_month": month_text(valuation_month),
            "valuation_cpi": valuation_cpi,
            "valuation_cpi_source": _cpi_source(valuation_month, cutoff, anchor),
            "payment_month": [month_text(key) for key in payment_months],
            "payment_cpi": payment_cpi,
            "payment_cpi_source": [
                _cpi_source(key, cutoff, anchor) for key in payment_months
            ],
            "reporting_price_date": month_text(reporting_month),
            "reporting_cpi": reporting_cpi,
            "reporting_cpi_source": _cpi_source(reporting_month, cutoff, anchor),
            "cpi_actuals_vintage": actuals.get("vintage"),
            "real_discount_factor": real_discount,
            "cpi_discount_factor": cpi_discount,
            "nominal_discount_factor": nominal_discount,
            "reporting_rebase_factor": reporting_rebase,
        }
    )


@dataclass(frozen=True, slots=True)
class DCFBreakEvenTariffs:
    """Energy prices that recover the remaining project cash requirement.

    Attributes
    ----------
    currency : {'GBP', 'EUR', 'USD'}
        Project currency.
    flat_price_per_mwh : float
        Constant price per net MWh on the project's cash-flow basis.
    indexed_price_per_mwh : float
        Reference price per net MWh in the caller's index basis.
        Multiply by each year's supplied index to obtain its payment price.
    residual_cost_pv : float
        Signed cost PV less retained receipt PV, in project currency at
        the valuation year. Negative means retained receipts already
        exceed costs.
    flat_revenue_weight_mwh : float
        Sum of annual net MWh multiplied by the discount factors.
    indexed_revenue_weight_mwh : float
        Sum of annual net MWh multiplied by the discount factors and
        index multipliers. Each price times its own weight recovers the
        same signed residual PV.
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

    Attributes
    ----------
    currency : {'GBP', 'EUR', 'USD'}
        Project currency.
    flat_rate_per_kw_year : float
        Constant rate on the project's cash-flow basis. Apply it to the
        caller's billed kW for each paid year.
    indexed_rate_per_kw_year : float
        Reference rate in the caller's index basis. Apply the
        year's index multiplier and billed kW to obtain its receipt.
    residual_cost_pv : float
        Signed amount to recover in the DCF valuation year, in project
        currency before the capacity receipts priced here. Negative means
        retained receipts already exceed costs.
    flat_revenue_weight_kw_years : float
        Discounted billed kW-years over the paid schedule.
    indexed_revenue_weight_kw_years : float
        Billed kW-years weighted by both the discount factors and the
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
    """Find flat and index-linked capacity rates that make project NPV zero.

    Use the full project cash flows, including years before and after the
    capacity contract. Remove only the capacity receipt being priced. Keep
    market revenue, ancillary receipts, other contracts and any forecast
    capacity receipts outside the replacement period. The function does not
    identify or subtract a receipt embedded in total project revenue.

    Parameters
    ----------
    project : DCFProject
        Annual, pre-tax, unlevered cash flows in one currency, with the target
        capacity receipt excluded. Pass the resolved annual costs. The
        original DCF input object from a shared-cost portfolio does not
        contain those costs.
    billed_capacity_kw : mapping or pandas.Series
        Eligible billed capacity by calendar year, in kW, after de-rating
        and any contractual proration. For 700 MW at 90% eligibility, enter
        630_000. Supply only years covered by the target contract. Missing
        or zero billed capacity in a year gives it no denominator weight.
        At least one year must have positive billed capacity. Net electrical
        generation can be zero. The project discount rate and base year
        also apply to years found only in the capacity schedule.
    index_multiplier : float, mapping or pandas.Series, optional
        Positive, dimensionless multiplier, default 1.0. Pass one value for
        all billed years or a value for each supplied capacity year. The
        multiplier converts one unit of indexed quote into that year's
        cash-flow price basis. It does not inflate other project amounts.

    Returns
    -------
    DCFBreakEvenCapacityRates
        The flat price uses the project's cash-flow basis: a real project
        returns a constant real rate and a nominal project a constant nominal
        rate. The indexed price uses the multiplier's reference basis. Both
        are in project currency per billed kW-year. The result also exposes
        the remaining cost PV and both discounted billed-capacity weights.
        Negative rates are valid when retained receipts already exceed costs.

    Raises
    ------
    ValueError
        If project inputs, the capacity schedule or index factors are invalid,
        capacity weight is nonpositive, or putting the quote back into the
        project cannot represent the receipt or bring NPV to zero within the
        solver's numerical tolerance.

    See Also
    --------
    calculate_dcf_break_even_tariffs : Price a replacement energy stream.

    Examples
    --------
    Price a contract that covers 2030 only. The GBP 24.20 receipt in 2031
    stays in the DCF. The project has a GBP 40 shortfall at the 2029 valuation
    year, so 1,000 billed kW in 2030 need GBP 44 of additional cash:

    >>> from dataclasses import replace
    >>> from lconrg import DCFProject, calculate_dcf
    >>> from lconrg import calculate_dcf_break_even_capacity_rates
    >>> project = DCFProject(
    ...     currency="GBP", base_year=2029, discount_rate=0.10,
    ...     cash_flow_basis="real", discount_rate_basis="real",
    ...     capex={2029: 100}, revenue={2030: 44, 2031: 24.2},
    ... )
    >>> quote = calculate_dcf_break_even_capacity_rates(
    ...     project, {2030: 1_000}, index_multiplier=1.10
    ... )
    >>> round(quote.flat_rate_per_kw_year, 3)
    0.044
    >>> round(quote.indexed_rate_per_kw_year, 3)
    0.04
    >>> annual_payment = 1_000 * quote.flat_rate_per_kw_year
    >>> repriced = replace(
    ...     project, revenue={2030: 44 + annual_payment, 2031: 24.2}
    ... )
    >>> abs(calculate_dcf(repriced).npv) < 1e-10
    True
    """
    return _calculate_capacity_rates(project, billed_capacity_kw, index_multiplier)


def _calculate_capacity_rates(
    project: DCFProject,
    billed_capacity_kw: YearMapping | pd.Series,
    index_multiplier: Profile = 1.0,
    shared_ledger: pd.DataFrame | None = None,
) -> DCFBreakEvenCapacityRates:
    if index_multiplier is None:
        raise ValueError("Index multiplier must be a finite number.")
    project, result, billed = _prepare_capacity_valuation(
        project, billed_capacity_kw, shared_ledger
    )
    flat_weight, flat_multipliers = _capacity_weight(result, billed, None)
    indexed_weight, indexed_multipliers = _capacity_weight(
        result, billed, index_multiplier
    )
    flat_rate, _ = _price_capacity(
        project, result, billed, flat_weight, flat_multipliers, shared_ledger
    )
    indexed_rate, _ = _price_capacity(
        project, result, billed, indexed_weight, indexed_multipliers, shared_ledger
    )
    return DCFBreakEvenCapacityRates(
        result.currency,
        flat_rate,
        indexed_rate,
        -result.npv,
        flat_weight,
        indexed_weight,
    )


def _prepare_capacity_valuation(
    project: DCFProject,
    billed_capacity_kw: YearMapping | pd.Series,
    shared_ledger: pd.DataFrame | None,
) -> tuple[DCFProject, DCFResult, pd.Series]:
    capacity = _dated_values(billed_capacity_kw, "Billed capacity in kW")
    if any(kw < 0 for kw in capacity.values()):
        raise ValueError("Billed capacity must be nonnegative.")
    if not any(capacity.values()):
        raise ValueError("Discounted billed capacity must be positive.")

    revenue = dict.fromkeys(capacity, 0.0)
    revenue.update(_dated_values(project.revenue, "Revenue"))
    prepared = replace(project, revenue=revenue)
    result = _calculate_dcf(prepared, shared_ledger)
    billed = pd.Series(capacity, dtype=float).sort_index()
    return prepared, result, billed


def _capacity_weight(
    result: DCFResult, billed: pd.Series, index_multiplier: Profile | None
) -> tuple[float, np.ndarray | float]:
    years = billed.index
    label = "Discounted billed capacity"
    multipliers: np.ndarray | float = 1.0
    if index_multiplier is not None:
        profile = _profile(
            index_multiplier, years, "Index multiplier", year_scope="contract years"
        )
        if (profile <= 0).any():
            raise ValueError("Index multipliers must be positive.")
        multipliers = profile.to_numpy()
        label = "Discounted indexed billed capacity"

    discount = result.annual_cashflows.loc[years, "discount_factor"].to_numpy()
    capacity = billed.to_numpy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weights = (capacity * discount) * multipliers
    return _revenue_weight(weights, capacity, label), multipliers


def _price_capacity(
    project: DCFProject,
    result: DCFResult,
    billed: pd.Series,
    weight: float,
    multipliers: np.ndarray | float,
    shared_ledger: pd.DataFrame | None,
) -> tuple[float, dict[int, float]]:
    capacity = billed.to_numpy()
    eligible = capacity > 0
    rate, receipts = _break_even_price(
        -result.npv,
        weight,
        capacity[eligible],
        multipliers[eligible] if isinstance(multipliers, np.ndarray) else multipliers,
        "capacity rate",
    )
    payment_years = billed.index[eligible]
    _check_break_even_repricing(
        project,
        _dated_values(project.revenue, "Revenue"),
        payment_years,
        receipts,
        result.npv,
        "capacity rate",
        shared_ledger,
    )
    payments = {
        year: float(receipt)
        for year, receipt in zip(payment_years, receipts, strict=True)
    }
    return rate, payments


def _check_break_even_repricing(
    project: DCFProject,
    revenue: dict[int, float],
    years: pd.Index,
    receipts: np.ndarray,
    baseline_npv: float,
    label: str,
    shared_ledger: pd.DataFrame | None = None,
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
        repriced = _calculate_dcf(
            replace(project, revenue=combined_revenue), shared_ledger
        )
    except ValueError as exc:
        raise ValueError(range_error) from exc
    _validate_repriced_npv(repriced.npv, baseline_npv, range_error)


def _validate_repriced_npv(npv: float, baseline_npv: float, range_error: str) -> None:
    if abs(npv) > _repricing_tolerance(baseline_npv):
        raise ValueError(range_error)


def _repricing_tolerance(baseline_npv: float) -> float:
    # Allow cancellation noise while bounding error relative to even a small PV.
    scale = abs(baseline_npv)
    return max(1e-12, min(1e-4, 1e-7 / scale)) * scale if scale else 0.0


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
