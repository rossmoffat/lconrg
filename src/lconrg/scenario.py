"""Calculate levelised costs from a single annual cashflow ledger."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .dated import (
    InflationAuditRow,
)

if TYPE_CHECKING:
    from ._pricing import ResolvedCostPrice, ResolvedPricing

Year = int | date | np.datetime64
# Mapping keys are invariant, so list each key type that callers use.
YearMapping = (
    Mapping[int, float]
    | Mapping[date, float]
    | Mapping[np.datetime64, float]
    | Mapping[Year, float]
)
Profile = float | YearMapping | pd.Series

COST_COLUMNS = (
    "capital_gbp",
    "fixed_opex_gbp",
    "variable_opex_gbp",
    "fuel_gbp",
    "carbon_emissions_gbp",
    "carbon_transport_storage_gbp",
)


MONETARY_INPUTS = dict(
    zip(
        COST_COLUMNS,
        (
            "capital_cost_gbp",
            "fixed_opex_gbp",
            "variable_opex_gbp_per_mwh",
            "fuel_price_gbp_per_mwh",
            "carbon_price_gbp_per_tonne",
            "co2_transport_storage_gbp_per_tonne",
        ),
        strict=True,
    )
)


LIFECYCLE_COSTS = ("major_maintenance_gbp", "decommissioning_gbp", "residual_value_gbp")
COST_LABELS = {
    "capital_gbp": "Capital",
    "development_cost_gbp": "Development",
    "fixed_opex_gbp": "Fixed O&M",
    "variable_opex_gbp": "Variable O&M",
    "fuel_gbp": "Fuel",
    "carbon_emissions_gbp": "Carbon emissions",
    "major_maintenance_gbp": "Major maintenance",
    "decommissioning_gbp": "Decommissioning",
    "residual_value_gbp": "Residual value",
    "carbon_transport_storage_gbp": "CO₂ transport and storage",
}
# Year range accepted by the CLI and app inputs. The calculation accepts any year.
MIN_YEAR = 1800
MAX_YEAR = 2400
_MAX_LEDGER_YEARS = 1000
MONETARY_INPUTS.update({name: name for name in LIFECYCLE_COSTS})
_LEDGER_MONETARY_INPUTS = {
    **MONETARY_INPUTS,
    "development_cost_gbp": "development_cost_gbp",
}


@dataclass(frozen=True)
class PlantSpec:
    """Rated plant characteristics and costs for the annual model.

    Parameters
    ----------
    capacity_mw : float
        Rated net electrical capacity in MW. Must be positive.
    efficiency : float
        Net electrical MWh per MWh of fuel on a higher heating value (HHV)
        basis, above zero and at most one. Enter 55% as 0.55.
    start_year : int
        First operating calendar year. In dated mode it labels the year
        in which the first financial period ends.
    lifetime_years : int
        Positive whole number of operating periods, including the first
        period even when it is a stub.
    availability : float, mapping or pandas.Series, optional
        Fraction of each year's hours when the plant is available, from zero
        to one. Defaults to 1. The scenario load factor applies only to those
        available hours.
    capital_cost_gbp : mapping, optional
        Capital spend by year in GBP, not thousands of GBP. For £1 million
        spent in 2029, enter ``capital_cost_gbp={2029: 1_000_000}``. In the
        legacy ``Plant`` API, a corresponding entry is
        ``capital_cost={date(2029, 1, 1): 1_000}`` (kGBP).
    fixed_opex_gbp : float, mapping or pandas.Series, optional
        Fixed O&M in GBP per operating year, even in an idle operating year.
        Defaults to zero.
    variable_opex_gbp_per_hour : float, mapping or pandas.Series, optional
        Legacy operating rate in GBP per generating hour, default zero.
        Divided by rated net MW to give GBP per net MWh. Ignored when
        ``variable_opex_gbp_per_mwh`` is supplied.
    fuel_carbon_intensity_t_per_mwh : float, optional
        Tonnes of CO2 per MWh of fuel input, on an HHV basis. Defaults to
        zero. This is not an intensity per net MWh of electricity.
    carbon_capture_rate : float, optional
        Fraction of fuel-related CO2 captured, from zero to one, default zero.
        Uncaptured tonnes incur the emissions cost; captured tonnes incur
        the transport and storage cost.
    variable_opex_gbp_per_mwh : float, mapping or pandas.Series, optional
        Variable O&M in GBP per net MWh generated. An explicit value,
        including zero, takes precedence over the hourly rate. Defaults to
        None, which uses the hourly rate instead.
    major_maintenance_gbp : mapping, optional
        Nonnegative major maintenance amounts in GBP by year.
    decommissioning_gbp : mapping, optional
        Nonnegative decommissioning amounts in GBP by year.
    residual_value_gbp : mapping, optional
        Nonnegative residual values in GBP by year. Enter a positive amount
        for a credit; the ledger records it with a negative cost sign.

    price_basis : {'real', 'nominal'} or None, optional
        Plant-wide price basis. Defaults to None, which inherits finance
        settings. Applies to plant costs only. Scenario fuel, carbon and
        storage prices retain their own settings.
    price_base_year : int or None, optional
        Plant-wide purchasing-power year for real plant costs. Defaults to
        None. In a dated case a year-only base means December of that year.
    price_basis_overrides, price_base_year_overrides : mapping, optional
        Plant cost input names mapped to their own basis or year. Defaults to
        empty mappings. Precedence is field override, plant-wide default,
        then the financial settings for that input.
    price_base_date : str or None, optional
        Default purchasing-power month (YYYY-MM) for real plant costs in
        dated mode. Defaults to None. A field-specific year takes precedence
        over this plant-wide month.
    price_base_date_overrides : mapping, optional
        Plant cost input names mapped to purchasing-power months (YYYY-MM)
        in dated mode. Defaults to empty. An explicit month for a field
        takes precedence over a year for the same field.
    discount_rate : float or None, optional
        Plant hurdle as an annual fraction greater than -1. Defaults to None.
    discount_rate_basis : {'real', 'nominal'} or None, optional
        Basis of the plant hurdle. Defaults to None. Supply the rate and
        basis together. Finance settings take precedence when
        ``use_common_discount_rate`` is true.

    Notes
    -----
    See :class:`Scenario` for operating profile rules, which also apply to
    availability and O&M profiles. Capital and lifecycle mappings can be
    sparse and include years before, during or after operations. Missing
    schedule entries mean zero for that year, not missing operating data.
    The ledger spans the operating periods and scheduled costs. Its maximum
    span is 1,000 annual rows, including gaps. For plant-specific price
    overrides use source-aware or dated :class:`FinancialAssumptions`.
    """

    capacity_mw: float
    efficiency: float
    start_year: int
    lifetime_years: int
    availability: Profile = 1.0
    capital_cost_gbp: YearMapping = field(default_factory=dict)
    fixed_opex_gbp: Profile = 0.0
    variable_opex_gbp_per_hour: Profile = 0.0
    fuel_carbon_intensity_t_per_mwh: float = 0.0
    carbon_capture_rate: float = 0.0
    variable_opex_gbp_per_mwh: Profile | None = None
    major_maintenance_gbp: YearMapping = field(default_factory=dict)
    decommissioning_gbp: YearMapping = field(default_factory=dict)
    residual_value_gbp: YearMapping = field(default_factory=dict)
    price_basis: str | None = None
    price_base_year: int | None = None
    price_basis_overrides: Mapping[str, str] = field(default_factory=dict)
    price_base_year_overrides: Mapping[str, int] = field(default_factory=dict)
    price_base_date: str | None = None
    price_base_date_overrides: Mapping[str, str] = field(default_factory=dict)
    discount_rate: float | None = None
    discount_rate_basis: str | None = None


@dataclass(frozen=True)
class _MarketYearPrecedence:
    """Legacy years displaced by the explicit market month."""

    ignored_years: tuple[int, ...] = ()
    ignored_invalid_year: bool = False


class _ImportedMarketPrice(dict[int, float]):
    """A market schedule whose provenance follows the imported values."""

    def __init__(
        self,
        prices: Mapping[int, float] | Iterable[tuple[int, float]],
        *,
        price_base_date: str | None = None,
        year_precedence: _MarketYearPrecedence = _MarketYearPrecedence(),
    ) -> None:
        # Dict serialization deliberately emits only the annual amounts.
        super().__init__(prices)
        self.price_base_date = price_base_date
        self.year_precedence = year_precedence


@dataclass(frozen=True)
class Scenario:
    """Assumptions for the plant's operating years.

    Parameters
    ----------
    load_factor : float, mapping or pandas.Series
        Fraction of *available* hours spent generating, from zero to one.
        The plant produces at rated net capacity whenever it runs. Net MWh
        equal rated net MW times hours, availability and load factor.
    fuel_price_gbp_per_mwh : float, mapping or pandas.Series, optional
        GBP per MWh of fuel input on a higher heating value (HHV) basis, not
        GBP per net MWh generated. Defaults to zero.
    carbon_price_gbp_per_tonne : float, mapping or pandas.Series, optional
        GBP per tonne of CO2 emitted (not captured). Defaults to zero.
    co2_transport_storage_gbp_per_tonne : float, mapping or pandas.Series, optional
        GBP per tonne of CO2 captured and sent to transport and storage.
        Defaults to zero.
    hours_in_year : float, mapping or pandas.Series, optional
        Positive hours in each operating year. The default is 8760 hours
        every year, including leap years. Supply an explicit annual profile
        when year lengths differ. Dated mode prorates a first stub from
        the supplied full-period hours.

    Notes
    -----
    A scalar repeats in every operating year. A dated profile is a mapping
    or a pandas Series indexed by integer years, Python dates or NumPy
    datetime64 dates. Dates are normalised to calendar years. A profile must
    contain exactly one value for each operating year: duplicate dates in
    the same calendar year are ambiguous, missing years lack an assumption
    and extra years are outside the plant's modelled operating span. A
    longer shared market forecast can be trimmed with
    :func:`lconrg.load_market_profile` instead.
    If a load factor is already expressed as a fraction of all hours and
    incorporates outages, use availability 1 to avoid counting outages
    twice. Zero availability or load gives zero generation for the period.

    Examples
    --------
    For a plant operating in 2030 and 2031, fuel price repeats while the
    load factor differs by year:

    >>> scenario = Scenario(load_factor={2030: 0.60, 2031: 0.50},
    ...                     fuel_price_gbp_per_mwh=24.0)
    >>> scenario.load_factor[2031]
    0.5
    """

    load_factor: Profile
    fuel_price_gbp_per_mwh: Profile = 0.0
    carbon_price_gbp_per_tonne: Profile = 0.0
    co2_transport_storage_gbp_per_tonne: Profile = 0.0
    hours_in_year: Profile = 8760.0


PRICE_FIELDS = (
    "fuel_price_gbp_per_mwh",
    "carbon_price_gbp_per_tonne",
    "co2_transport_storage_gbp_per_tonne",
)


def negative_prices(scenario: Scenario) -> list[str]:
    """Name the price inputs that are negative in any year.

    Negative fuel, carbon and CO₂ transport and storage prices are valid
    inputs: they occur in some markets and can give a negative LCOE.
    """
    names = []
    for name in PRICE_FIELDS:
        value = getattr(scenario, name)
        if isinstance(value, pd.Series):
            values = value.to_numpy(dtype=float)
        elif isinstance(value, Mapping):
            values = np.asarray(list(value.values()), dtype=float)
        else:
            values = np.asarray([value], dtype=float)
        if (values < 0).any():
            names.append(name)
    return names


@dataclass(frozen=True)
class FinancialAssumptions:
    """Set the discounting and monetary conventions.

    Parameters
    ----------
    base_year : int
        Valuation year for the annual model. Its factor is one and earlier
        costs and generation compound forward to that year. For dated
        inputs, the exact valuation date must fall in this calendar year.
    discount_rate : float
        Annual rate as a fraction (0.08 for 8%), greater than -1. The rate
        is interpreted as real or nominal when inflation handling is enabled.
    inflation_rate : float or None, optional
        Annual inflation as a fraction (0.02 for 2%), greater than -1.
        None (the default) disables the annual inflation conversion.
        In an undated case a numeric rate, including zero, enables it.
        Use the inflation settings in ``dated`` for dated calculations.
    price_base_year : int or None, optional
        Default purchasing-power year of real inputs. Defaults to None.
        Required for the legacy annual inflation path. In source-aware
        cases a real cost that contributes to the ledger needs a default
        or its own price year or month. The valuation year is independent.
    price_basis : {'real', 'nominal'}, optional
        Default basis for monetary inputs when using inflation or
        source-aware pricing. Defaults to 'real'. With inflation, real
        costs are escalated once from their price base to their payment
        period. Nominal inputs are already in payment-period money.
    price_basis_overrides : mapping, optional
        Input names mapped to 'real' or 'nominal' to override the default.
        Supported keys are ``capital_cost_gbp``, ``fixed_opex_gbp``,
        ``variable_opex_gbp_per_mwh``, ``fuel_price_gbp_per_mwh``,
        ``carbon_price_gbp_per_tonne``, ``co2_transport_storage_gbp_per_tonne``,
        ``major_maintenance_gbp``, ``decommissioning_gbp`` and
        ``residual_value_gbp``. The legacy key
        ``variable_opex_gbp_per_hour`` is accepted as an alias; the per-MWh
        key takes precedence if both are present. Defaults to no overrides.
    discount_rate_basis : {'nominal', 'real'}, optional
        Defaults to 'nominal'. With undated annual inflation, a real rate
        is converted using ``(1 + real_rate) * (1 + inflation_rate) - 1``.
        In dated indexed cases, a real discount factor uses actual days
        divided by 365.25, then is multiplied by valuation-month CPI
        divided by payment-month CPI. A nominal rate needs no CPI
        adjustment to its discount factor.

    reporting_price_base_year : int or None, optional
        Opt in to source-specific input prices. With inflation off this is
        the required common purchasing-power year of contributing costs.
        A flat nominal result has no single output price year.
    price_base_year_overrides : mapping, optional
        Per-input integer base years in source-aware mode. Defaults to
        empty. An explicit price month takes precedence in dated mode.
    dated : mapping or None, optional
        Defaults to None for annual valuation. To use dated valuation,
        supply ``valuation_date`` (YYYY-MM-DD) and ``reporting_price_date``
        (YYYY-MM). Optional keys are ``year_end`` (MM-DD, default 12-31),
        ``first_operating_date`` (YYYY-MM-DD within the first operating
        period), ``inflation_actuals`` and ``inflation_forecast``. See
        :ref:`analyst-plant-ledger` for timing and the dated workflow.
    price_base_date_overrides : mapping, optional
        Cost input names mapped to real purchasing-power months (YYYY-MM).
        Defaults to empty. Requires ``dated``. Plant price settings apply
        to their own cost lines.
    use_common_discount_rate : bool, optional
        Default False applies a plant hurdle and basis when both are
        supplied. Set True to apply this financial hurdle and basis.

    Notes
    -----
    With inflation enabled, lifetime LCOE is the constant nominal price in
    GBP per net MWh that recovers discounted lifecycle costs. For a
    source-aware case without inflation, use a real hurdle and express all
    contributing costs in the common real reporting year or month.
    """

    base_year: int
    discount_rate: float
    inflation_rate: float | None = None
    price_base_year: int | None = None
    price_basis: str = "real"
    price_basis_overrides: Mapping[str, str] = field(default_factory=dict)
    discount_rate_basis: str = "nominal"
    reporting_price_base_year: int | None = None
    price_base_year_overrides: Mapping[str, int] = field(default_factory=dict)
    dated: Mapping[str, Any] | None = None
    price_base_date_overrides: Mapping[str, str] = field(default_factory=dict)
    use_common_discount_rate: bool = False


@dataclass(frozen=True)
class MarketPriceBasis:
    """Explain the effective GBP price basis for one market input.

    Attributes
    ----------
    source : {'market_csv', 'inline'}
        Source of the input price, without a filesystem path.
    basis : {'real', 'nominal'}
        Monetary convention of the input.
    price_base_year : int or None
        Effective purchasing-power year for real prices.
    price_base_month : str or None
        Effective purchasing-power month (YYYY-MM) for dated real prices.
    reason : str
        One of ``explicit_month``, ``year_to_december``, ``explicit_year``,
        ``inherited_default``, ``nominal_no_uplift`` or ``as_entered``.
    ignored_legacy_years : tuple of int
        Distinct differing years supplied alongside the explicit month,
        considering the CSV rows selected for this case or the inline
        per-input year override.
    ignored_invalid_legacy_year : bool
        Whether a superseded CSV year was present in an unrecognised form.
        Its raw text is not published.
    base_cpi_source : str or None
        Origin of the CPI level for this price base in an indexed dated
        calculation. See ``InflationAuditRow.base_cpi_source``.
    """

    source: str
    basis: str
    price_base_year: int | None
    price_base_month: str | None
    reason: str
    ignored_legacy_years: tuple[int, ...] = ()
    ignored_invalid_legacy_year: bool = False
    base_cpi_source: str | None = None


@dataclass(frozen=True)
class PricingMetadata:
    """Resolved price and hurdle conventions for source-aware LCOE.

    Attributes
    ----------
    valuation_year : int
        Annual discount base year or the year containing the valuation date.
    reporting_price_base_year : int
        Common real reporting year, or the year of the reporting price
        month. A flat nominal tariff has no single purchasing-power year.
    tariff_basis : {'flat nominal', 'inflation-linked'}
        Convention of the headline LCOE. An inflation-linked heading in
        a case without an index describes a real result in one price base.
    applied_discount_rate : float
        Effective annual hurdle fraction. For undated inflated cases this
        is the nominal rate after conversion. Dated cases show the selected
        hurdle in its stated basis. The ledger gives each period's factor.
    discount_rate_basis : {'real', 'nominal'}
        Basis of the reported hurdle.
    discount_rate_source : {'plant', 'portfolio'}
        Whether the hurdle came from the plant or from the shared
        ``FinancialAssumptions``, including for a single-plant calculation.
    input_price_bases : mapping
        Resolved real or nominal basis by monetary input name.
    input_price_base_years : mapping
        Resolved purchasing-power year by input. Nominal prices and real
        inputs without a resolved year have None entries.
    valuation_date : str or None
        Exact dated valuation date (YYYY-MM-DD).
    reporting_price_date : str or None
        Dated reporting price month (YYYY-MM).
    year_end : str or None
        Dated financial year-end rule (MM-DD).
    input_price_base_dates : mapping or None
        Dated purchasing-power months by input. Entries without a resolved
        month are None.
    inflation_actuals_vintage : str or None
        Vintage label of the supplied monthly CPI snapshot, if recorded.
    last_actual_month : str or None
        Last month (YYYY-MM) in that snapshot, if supplied.
    inflation_forecast : object or None
        Supplied annual inflation fraction or year-to-fraction mapping for
        a dated case, if supplied.
    """

    valuation_year: int
    reporting_price_base_year: int
    tariff_basis: str
    applied_discount_rate: float
    discount_rate_basis: str
    discount_rate_source: str
    input_price_bases: Mapping[str, str]
    input_price_base_years: Mapping[str, int | None]

    valuation_date: str | None = None
    reporting_price_date: str | None = None
    year_end: str | None = None
    input_price_base_dates: Mapping[str, str | None] | None = None
    inflation_actuals_vintage: str | None = None
    last_actual_month: str | None = None
    inflation_forecast: object = None


@dataclass(frozen=True)
class BreakEvenTariffs:
    """Two energy tariffs solved against the same nominal cost ledger.

    Attributes
    ----------
    flat_nominal_gbp_per_mwh : float
        Fixed payment in GBP per net MWh in every period. Equals the
        headline ``LCOEResult.lcoe_gbp_per_mwh`` in this case.
    inflation_linked_gbp_per_mwh : float
        Starting payment in GBP per net MWh at the reporting price year
        or month. Each settlement applies its index ratio to this quote.
    reporting_price_date : str
        Quote reference year (YYYY) or dated reference month (YYYY-MM).
    discounted_cost_gbp : float
        Present value of signed lifecycle costs in GBP.
    flat_revenue_weight_mwh : float
        Sum of net MWh weighted by the ledger discount factor.
    indexed_revenue_weight_mwh : float
        Sum of net MWh weighted by the ledger discount factor and the
        reporting-to-payment index ratio. Multiplying either tariff by
        its own weight recovers the same discounted cost.
    """

    flat_nominal_gbp_per_mwh: float
    inflation_linked_gbp_per_mwh: float
    reporting_price_date: str
    discounted_cost_gbp: float
    flat_revenue_weight_mwh: float
    indexed_revenue_weight_mwh: float


@dataclass(frozen=True)
class LCOEResult:
    """Results calculated from one annual cashflow ledger.

    Attributes
    ----------
    lcoe_gbp_per_mwh : float
        Total discounted lifecycle cost divided by total discounted net
        generation, in GBP per net MWh. With inflation enabled this is a
        flat nominal tariff.
    cost_breakdown_gbp_per_mwh : pandas.Series
        Discounted cost by named ledger component divided by discounted
        net generation, in GBP per net MWh. The signed components sum to
        lifetime LCOE, subject to floating-point rounding.
    annual_cashflows : pandas.DataFrame
        Ledger indexed by integer year, including operating years and any
        earlier or later scheduled costs. Dated rows use the financial
        period end year. Cost columns use GBP, capacity uses net MW and
        generation uses net MWh. Use the discounted columns to reconcile
        lifetime LCOE. A residual credit reduces total cost.
    annual_lcoe_gbp_per_mwh : pandas.Series
        Annual cost in GBP per net MWh after allocation of capital and
        costs in zero-generation years. Has the same year index as the
        ledger. A no-generation year has NaN. A producing year with no
        allocated net cost can have a calculated zero.
    annualised_fixed_cost_gbp_per_kw_year : float
        Discounted capital and fixed O&M divided by discounted rated net
        capacity-years, in GBP per net kW-year. Excludes major maintenance,
        decommissioning, residual value, variable O&M, fuel, carbon and
        CO2 transport and storage.
    pricing_metadata : PricingMetadata or None
        Source-aware or dated pricing provenance. None means no explicit
        source-aware reporting convention was configured.
    tariffs : BreakEvenTariffs or None
        Flat nominal and indexed quotes for a source-aware case with an
        inflation path. None means a tariff pair was not calculated.
    inflation_audit : tuple of InflationAuditRow
        Opt-in dated audit records for nonzero costs. An empty tuple
        indicates no audit rows, including when the audit was not requested.
    market_price_bases : mapping of str to MarketPriceBasis
        Effective source price bases for imported market curves and inline
        market inputs contributing to the ledger. Reporting and valuation
        dates are separate in ``pricing_metadata`` when using dated pricing.
    """

    lcoe_gbp_per_mwh: float
    cost_breakdown_gbp_per_mwh: pd.Series
    annual_cashflows: pd.DataFrame
    annual_lcoe_gbp_per_mwh: pd.Series
    annualised_fixed_cost_gbp_per_kw_year: float
    pricing_metadata: PricingMetadata | None = None
    tariffs: BreakEvenTariffs | None = None
    inflation_audit: tuple[InflationAuditRow, ...] = ()
    market_price_bases: Mapping[str, MarketPriceBasis] = field(default_factory=dict)


def calendar_year(value: object) -> int:
    """Normalize an integer or date-like value to its calendar year.

    Accepts integer years (excluding booleans), dates and NumPy datetimes,
    excluding NaT. This does not check the application year bounds.
    """
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, date) and value is not pd.NaT:
        return value.year
    if isinstance(value, np.datetime64) and not np.isnat(value):
        return int(value.astype("datetime64[Y]").astype(int)) + 1970
    raise ValueError(f"Expected an integer year or date, got {value!r}.")


def calculate_annual_cashflows(
    plant: PlantSpec,
    scenario: Scenario,
    financial: FinancialAssumptions,
) -> pd.DataFrame:
    """Build the annual GBP cost and net generation ledger.

    Parameters
    ----------
    plant : PlantSpec
        Capacity, operating window and cost schedules.
    scenario : Scenario
        Operating assumptions for the plant's operating years.
    financial : FinancialAssumptions
        Price and valuation conventions.

    Returns
    -------
    pandas.DataFrame
        Year-indexed ledger with the same cost and generation columns as
        :attr:`LCOEResult.annual_cashflows`. Zero lifetime generation is valid.

    Raises
    ------
    ValueError
        If inputs or pricing conventions are invalid or the numeric
        ledger contains nonfinite values.
    """
    from ._ledger import _build_ledger
    from ._pricing import resolve_pricing

    pricing = resolve_pricing(plant, financial, scenario=scenario)
    ledger, _ = _build_ledger(plant, scenario, pricing)
    if not np.isfinite(ledger.select_dtypes(include="number").to_numpy()).all():
        raise ValueError(
            "The inputs produce ledger values outside the supported numeric range."
        )
    return ledger


def calculate_lcoe(
    plant: PlantSpec,
    scenario: Scenario,
    financial: FinancialAssumptions,
    *,
    include_inflation_audit: bool = False,
) -> LCOEResult:
    """Calculate levelised costs from annual costs and net generation.

    Parameters
    ----------
    plant : PlantSpec
        Rated capacity, efficiency, operating window and cost schedules.
    scenario : Scenario
        Operating assumptions and prices for the operating years.
    financial : FinancialAssumptions
        Discounting, inflation and price basis conventions.
    include_inflation_audit : bool, optional
        Record each dated CPI factor actually applied to nonzero costs.
        Requires a dated case; does not change results or the annual ledger.

    Returns
    -------
    LCOEResult
        Lifetime LCOE, signed cost breakdown, annual cashflows, annual LCOE
        and annualised capital plus fixed O&M, with optional pricing,
        tariff and audit details as applicable.

    Raises
    ------
    ValueError
        If an input is invalid (for example, an incomplete or duplicate
        operating profile), price or discount factors are invalid, or
        discounted lifetime generation is zero or not finite.

    Notes
    -----
    Annual mode discounts costs and production to the discount base year.
    Dated mode uses period ends and the exact valuation date. For annual
    LCOE, capital and net non-capital costs of zero-generation years are
    allocated to producing years in proportion to their discounted generation.
    Annual LCOE is undefined in years with no generation. Use
    :func:`calculate_annual_cashflows` for a ledger without LCOE metrics.

    Examples
    --------
    A one-year example with 50 net MWh generated, £2,000 in capital and
    £2,000 in fuel costs:

    >>> from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe
    >>> plant = PlantSpec(1.0, 0.5, 2030, 1, capital_cost_gbp={2030: 2000})
    >>> scenario = Scenario(0.5, fuel_price_gbp_per_mwh=20.0, hours_in_year=100.0)
    >>> finance = FinancialAssumptions(base_year=2030, discount_rate=0.08)
    >>> calculate_lcoe(plant, scenario, finance).lcoe_gbp_per_mwh
    80.0
    """
    from ._ledger import _resolve_annual_ledger
    from ._pricing import resolve_pricing

    pricing = resolve_pricing(plant, financial, scenario=scenario)
    annual = _resolve_annual_ledger(plant, scenario, pricing)
    return _value_lcoe(pricing, annual, include_inflation_audit=include_inflation_audit)


class _ZeroGenerationError(ValueError):
    """A valid annual ledger has no physical generation to levelise."""


def _value_lcoe(
    pricing: "ResolvedPricing",
    annual_ledger: pd.DataFrame,
    *,
    include_inflation_audit: bool,
) -> LCOEResult:
    """Value a resolved annual ledger owned by the caller."""
    from ._ledger import _value_annual_ledger

    if include_inflation_audit and pricing.timeline is None:
        raise ValueError("Inflation audit requires financial.dated.")
    audit: list[InflationAuditRow] = []
    ledger, costs = _value_annual_ledger(
        annual_ledger, pricing, audit=audit if include_inflation_audit else None
    )
    return _summarize_lcoe(pricing, ledger, costs, tuple(audit))


def _summarize_lcoe(
    pricing: "ResolvedPricing",
    ledger: pd.DataFrame,
    costs: dict[str, "ResolvedCostPrice"],
    audit: tuple[InflationAuditRow, ...],
) -> LCOEResult:
    from ._ledger import _cost_columns
    from ._pricing import _market_price_bases, _pricing_metadata
    from ._tariffs import _break_even_tariffs

    discount = ledger.discount_factor
    cost_columns = _cost_columns(ledger)
    discounted_costs = ledger[cost_columns].multiply(discount, axis=0).sum()
    discounted_generation = ledger.discounted_generation_mwh.sum()
    if not np.isfinite(discounted_generation) or discounted_generation <= 0:
        message = "Lifetime discounted generation must be positive and finite."
        if (
            ledger.generation_mwh.eq(0).all()
            and np.isfinite(ledger[cost_columns].to_numpy()).all()
            and np.isfinite(ledger.discounted_cost_gbp).all()
            and np.isfinite(discounted_costs).all()
            and np.isfinite(ledger.discounted_cost_gbp.sum())
        ):
            raise _ZeroGenerationError(message)
        raise ValueError(message)

    breakdown = discounted_costs / discounted_generation
    lcoe = float(ledger.discounted_cost_gbp.sum() / discounted_generation)
    if not np.isfinite(lcoe) or not np.isfinite(breakdown).all():
        raise ValueError(
            "The inputs produce costs outside the supported numeric range."
        )
    operating = ledger[cost_columns[1:]].sum(axis=1)
    producing = ledger.generation_mwh > 0
    idle_cost = (operating[~producing] * ledger.discount_factor[~producing]).sum()
    spread_cost = (discounted_costs["capital_gbp"] + idle_cost) / discounted_generation
    annual = operating.div(ledger.generation_mwh.where(producing)) + spread_cost
    annual = annual.rename("annual_lcoe_gbp_per_mwh")
    metadata = _pricing_metadata(pricing, ledger, costs)
    market_bases = _market_price_bases(pricing, ledger, costs)
    tariffs = _break_even_tariffs(ledger, pricing.financial, lcoe)
    return LCOEResult(
        lcoe,
        breakdown,
        ledger,
        annual,
        _annualised_fixed_cost(ledger),
        metadata,
        tariffs,
        audit,
        market_bases,
    )


def _annualised_fixed_cost(ledger: pd.DataFrame) -> float:
    """Return annualised capital and fixed O&M in GBP/kW-year.

    Other whole-life and operating costs are excluded.
    """
    from .reporting import _capacity_years

    capacity_years = _capacity_years(ledger)
    fixed_cost = (ledger.capital_gbp + ledger.fixed_opex_gbp) * ledger.discount_factor
    return float(fixed_cost.sum() / capacity_years)
