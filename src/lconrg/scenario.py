"""Calculate levelised costs from a single annual cashflow ledger."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from numbers import Integral, Real
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .dated import (
    InflationAuditRow,
    Period,
    Timeline,
    build_timeline,
    date_month,
    financial_period,
    inflation_levels,
    month,
    month_text,
    stub_fraction,
)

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
        First operating calendar year.
    lifetime_years : int
        Positive number of operating years, including the start year.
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

    price_basis, price_base_year : str or int, optional
        Defaults for monetary inputs entered on this plant. Use the shared
        reporting price year to opt in to source-specific pricing.
    price_basis_overrides, price_base_year_overrides : mapping, optional
        Plant cost input names mapped to their own basis or base year.
    discount_rate, discount_rate_basis : float or str, optional
        Plant hurdle and its real/nominal convention. Supply both together.

    Notes
    -----
    See :class:`Scenario` for operating profile rules, which also apply to
    availability and O&M profiles. Capital and lifecycle mappings can be
    sparse and include years before, during or after operations. Missing
    schedule entries mean zero for that year, not missing operating data.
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
        every year; supply a dated profile if year lengths differ.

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
        Calendar year to whose start costs and generation are discounted.
        Earlier years are compounded forward. This is independent of the
        price base year.
    discount_rate : float
        Annual rate as a fraction (0.08 for 8%), greater than -1. The rate
        is interpreted as real or nominal when inflation handling is enabled.
    inflation_rate : float or None, optional
        Annual inflation as a fraction (0.02 for 2%), greater than -1.
        None (the default) leaves monetary inputs as supplied and uses the
        supplied discount rate without conversion. A numeric rate, including
        zero, enables inflation handling and requires a price base year.
    price_base_year : int or None, optional
        Calendar year whose purchasing power is used for real inputs, not
        the discounting date. Required whenever inflation handling is
        enabled; otherwise unused.
    price_basis : {'real', 'nominal'}, optional
        Default basis for monetary inputs when inflation handling is enabled.
        Defaults to 'real'. Real inputs are escalated once from the price
        base year to the cashflow year, whether a scalar or annual profile.
        Nominal inputs already reflect the cashflow year's prices and are
        not escalated.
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
        Defaults to 'nominal'. With inflation enabled, a real rate is
        converted using ``(1 + real_rate) * (1 + inflation_rate) - 1``.
        A nominal rate is used as supplied.

    reporting_price_base_year : int or None, optional
        Opt in to source-specific input prices. With inflation off this is
        the required common purchasing-power year of contributing costs.
        A flat nominal result has no single output price year.
    price_base_year_overrides : mapping, optional
        Per-input base years, including real market price bases from CSV.
    use_common_discount_rate : bool, optional
        Use the shared hurdle and convention instead of a plant's hurdle.

    Notes
    -----
    With inflation enabled, lifetime LCOE is the constant nominal price in
    GBP per net MWh which, if paid on all generation, has a discounted
    revenue equal to discounted lifecycle cost. It is not a real tariff
    expressed in price-base-year pounds.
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
class PricingMetadata:
    """Effective annual valuation assumptions for a source-aware case.

    Input prices retain their own bases. The reporting year is separate
    from the valuation year and does not relabel a flat nominal result.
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
    """Two revenue conventions solved against one present value of costs."""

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
        Ledger indexed by integer calendar year, including operating years
        and any earlier or later scheduled costs. Cost columns use GBP,
        capacity uses net MW, and generation uses net MWh. Separate
        columns report discount factors, discounted costs and generation.
    annual_lcoe_gbp_per_mwh : pandas.Series
        Annual cost in GBP per net MWh after allocation of capital and
        costs in zero-generation years. Has the same integer year index
        as the ledger. NaN means no generation that year, not zero cost.
    annualised_fixed_cost_gbp_per_kw_year : float
        Discounted capital and fixed O&M divided by discounted rated net
        capacity-years, in GBP per net kW-year. Excludes major maintenance,
        decommissioning, residual value, variable O&M, fuel, carbon and
        CO2 transport and storage.
    """

    lcoe_gbp_per_mwh: float
    cost_breakdown_gbp_per_mwh: pd.Series
    annual_cashflows: pd.DataFrame
    annual_lcoe_gbp_per_mwh: pd.Series
    annualised_fixed_cost_gbp_per_kw_year: float
    pricing_metadata: PricingMetadata | None = None
    tariffs: BreakEvenTariffs | None = None
    inflation_audit: tuple[InflationAuditRow, ...] = ()


def calendar_year(value: object) -> int:
    """Normalize an integer or date-like value to its calendar year.

    Accepts integer years (excluding booleans), dates and non-NaT NumPy
    datetimes. This does not check the application year bounds.
    """
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, date):
        return value.year
    if isinstance(value, np.datetime64) and not np.isnat(value):
        return int(value.astype("datetime64[Y]").astype(int)) + 1970
    raise ValueError(f"Expected an integer year or date, got {value!r}.")


def _number(value: float, label: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    return float(value)


def _dated_values(profile: YearMapping | pd.Series, label: str) -> dict[int, float]:
    if not isinstance(profile, (Mapping, pd.Series)):
        raise ValueError(f"{label} must be a year-to-amount object.")
    values = {}
    for key, value in profile.items():
        year = calendar_year(key)
        if year in values:
            raise ValueError(f"{label} has more than one value for {year}.")
        values[year] = _number(value, f"{label} for {year}")
    return values


def _profile(profile: Profile, years: pd.Index, label: str) -> pd.Series:
    if isinstance(profile, (Mapping, pd.Series)):
        values = _dated_values(profile, label)
        missing = sorted(set(years) - values.keys())
        extra = sorted(values.keys() - set(years))
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing years: {', '.join(map(str, missing))}")
            if extra:
                details.append(f"outside operating years: {', '.join(map(str, extra))}")
            raise ValueError(f"{label} has {'; '.join(details)}.")
        return pd.Series(values, dtype=float).reindex(years)
    return pd.Series(_number(profile, label), index=years, dtype=float)


def _fraction(values: pd.Series, label: str) -> pd.Series:
    invalid = values[~values.between(0, 1)]
    if not invalid.empty:
        raise ValueError(f"{label} must be between 0 and 1 in {invalid.index[0]}.")
    return values


class _PlantInputs(NamedTuple):
    capacity: float
    efficiency: float
    intensity: float
    capture: float
    rate: float
    start_year: int
    base_year: int
    lifetime: int


def _validate_plant_and_finance(
    plant: PlantSpec, financial: FinancialAssumptions
) -> _PlantInputs:
    capacity = _number(plant.capacity_mw, "Capacity")
    efficiency = _number(plant.efficiency, "Efficiency")
    intensity = _number(plant.fuel_carbon_intensity_t_per_mwh, "Fuel carbon intensity")
    capture = _number(plant.carbon_capture_rate, "Carbon capture rate")
    rate = _number(financial.discount_rate, "Discount rate")
    start_year = calendar_year(plant.start_year)
    base_year = calendar_year(financial.base_year)
    lifetime = plant.lifetime_years
    if capacity <= 0 or not 0 < efficiency <= 1:
        raise ValueError(
            "Capacity must be positive and efficiency must be above 0 and at most 1."
        )
    if (
        not isinstance(lifetime, Integral)
        or isinstance(lifetime, bool)
        or lifetime <= 0
    ):
        raise ValueError("Lifetime must be a positive whole number of years.")
    if intensity < 0 or not 0 <= capture <= 1:
        raise ValueError(
            "Carbon intensity must be nonnegative and capture rate between 0 and 1."
        )
    if rate <= -1:
        raise ValueError("Discount rate must be greater than -100%.")
    return _PlantInputs(
        capacity,
        efficiency,
        intensity,
        capture,
        rate,
        start_year,
        base_year,
        int(lifetime),
    )


def _lifecycle_schedules(
    plant: PlantSpec,
) -> tuple[dict[int, float], dict[str, dict[int, float]]]:
    capital = _dated_values(plant.capital_cost_gbp, "Capital cost")
    lifecycle = {}
    for name in LIFECYCLE_COSTS:
        amounts = _dated_values(getattr(plant, name), name)
        if any(amount < 0 for amount in amounts.values()):
            raise ValueError(f"{name} amounts must be nonnegative.")
        if amounts:
            lifecycle[name] = amounts
    return capital, lifecycle


def _ledger_years(
    start_year: int,
    lifetime: int,
    capital: dict[int, float],
    lifecycle: dict[str, dict[int, float]],
) -> pd.RangeIndex:
    if lifetime > _MAX_LEDGER_YEARS:
        raise ValueError(
            f"Lifetime of {lifetime:,} years exceeds the maximum ledger span "
            f"of {_MAX_LEDGER_YEARS:,} years. Check lifetime_years."
        )
    first_year, last_year = start_year, start_year + lifetime - 1
    for schedule in (capital, *lifecycle.values()):
        if schedule:
            first_year = min(first_year, min(schedule))
            last_year = max(last_year, max(schedule))
    span = last_year - first_year + 1
    if span > _MAX_LEDGER_YEARS:
        raise ValueError(
            f"Ledger spans {first_year} to {last_year} ({span:,} years); "
            f"the maximum is {_MAX_LEDGER_YEARS:,} years. "
            "Check the spending years and plant lifetime."
        )
    return pd.RangeIndex(first_year, last_year + 1, name="year")


def _operating_costs(
    plant: PlantSpec,
    scenario: Scenario,
    inputs: _PlantInputs,
    operating_years: pd.RangeIndex,
) -> tuple[pd.Series, dict[str, pd.Series]]:
    loads = _fraction(
        _profile(scenario.load_factor, operating_years, "Load factor"), "Load factor"
    )
    availability = _fraction(
        _profile(plant.availability, operating_years, "Availability"), "Availability"
    )
    hours = _profile(scenario.hours_in_year, operating_years, "Hours in year")
    if (hours <= 0).any():
        raise ValueError("Hours in year must be positive.")
    production = inputs.capacity * (hours * availability * loads)
    if plant.variable_opex_gbp_per_mwh is None:
        variable_opex_rate = (
            _profile(
                plant.variable_opex_gbp_per_hour,
                operating_years,
                "Variable O&M (£/hour)",
            )
            / inputs.capacity
        )
    else:
        variable_opex_rate = _profile(
            plant.variable_opex_gbp_per_mwh, operating_years, "Variable O&M (£/MWh)"
        )
    fuel = production / inputs.efficiency
    emitted = fuel * inputs.intensity * (1 - inputs.capture)
    stored = fuel * inputs.intensity * inputs.capture
    costs = {
        "fixed_opex_gbp": _profile(plant.fixed_opex_gbp, operating_years, "Fixed opex"),
        "variable_opex_gbp": production * variable_opex_rate,
        "fuel_gbp": fuel
        * _profile(scenario.fuel_price_gbp_per_mwh, operating_years, "Fuel price"),
        "carbon_emissions_gbp": emitted
        * _profile(
            scenario.carbon_price_gbp_per_tonne, operating_years, "Carbon price"
        ),
        "carbon_transport_storage_gbp": stored
        * _profile(
            scenario.co2_transport_storage_gbp_per_tonne,
            operating_years,
            "CO₂ storage price",
        ),
    }
    return production, costs


def _price_basis_overrides(financial: FinancialAssumptions) -> dict[str, str]:
    bases = {"nominal", "real"}
    overrides = dict(financial.price_basis_overrides)
    legacy_basis = overrides.pop("variable_opex_gbp_per_hour", None)
    if legacy_basis is not None:
        overrides.setdefault("variable_opex_gbp_per_mwh", legacy_basis)
    if financial.price_basis not in bases or financial.discount_rate_basis not in bases:
        raise ValueError("Price and discount rate bases must be real or nominal.")
    if set(overrides) - set(MONETARY_INPUTS.values()) or any(
        basis not in bases for basis in overrides.values()
    ):
        raise ValueError(
            "Price basis overrides must map monetary input names to real or nominal."
        )
    return overrides


_PLANT_PRICES = set(MONETARY_INPUTS.values()) - set(PRICE_FIELDS)
_LEGACY_VARIABLE = "variable_opex_gbp_per_hour"


def _price_year(value: object, label: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer year.")
    year = int(value)
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ValueError(f"{label} must be between {MIN_YEAR} and {MAX_YEAR}.")
    return year


def _plant_override(name: str, values: Mapping) -> dict:
    allowed = _PLANT_PRICES | {_LEGACY_VARIABLE}
    if not isinstance(values, Mapping) or values.keys() - allowed:
        raise ValueError(f"plant.{name} must map plant cost inputs only.")
    resolved = dict(values)
    if _LEGACY_VARIABLE in resolved:
        resolved.setdefault("variable_opex_gbp_per_mwh", resolved.pop(_LEGACY_VARIABLE))
    return resolved


def _effective_rate(
    plant: PlantSpec, financial: FinancialAssumptions
) -> FinancialAssumptions:
    if type(financial.use_common_discount_rate) is not bool:
        raise ValueError("use_common_discount_rate must be true or false.")
    if plant.discount_rate is None and plant.discount_rate_basis is None:
        return financial
    if plant.discount_rate is None or plant.discount_rate_basis not in (
        "real",
        "nominal",
    ):
        raise ValueError("Supply plant.discount_rate and its real or nominal basis.")
    if financial.use_common_discount_rate:
        return financial
    return replace(
        financial,
        discount_rate=plant.discount_rate,
        discount_rate_basis=plant.discount_rate_basis,
    )


def _dated_finance(
    plant: PlantSpec, finance: FinancialAssumptions
) -> FinancialAssumptions:
    uses_dates = (
        plant.price_base_date
        or plant.price_base_date_overrides
        or finance.price_base_date_overrides
    )
    if finance.dated is None:
        if uses_dates:
            raise ValueError("Set financial.dated to use YYYY-MM price bases.")
        return finance
    if finance.inflation_rate is not None:
        raise ValueError("Use dated.inflation_forecast instead of inflation_rate.")
    timeline = build_timeline(finance.dated, finance.base_year)
    report_year = timeline.reporting_month // 12
    if finance.reporting_price_base_year not in (None, report_year):
        raise ValueError(
            "reporting_price_base_year conflicts with the reporting price date."
        )
    dates = dict(finance.price_base_date_overrides)
    if dates.keys() - set(MONETARY_INPUTS.values()):
        raise ValueError("financial.price_base_date_overrides has unknown cost inputs.")
    year_overrides = _plant_override(
        "price_base_year_overrides", plant.price_base_year_overrides
    )
    for name in _PLANT_PRICES:
        # A field-specific year wins over the plant's default month. Remove
        # the month so _base_months resolves December of the effective year.
        if name in year_overrides:
            dates.pop(name, None)
        elif plant.price_base_date is not None:
            dates[name] = plant.price_base_date
        elif plant.price_base_year is not None:
            dates.pop(name, None)
    dates.update(
        _plant_override("price_base_date_overrides", plant.price_base_date_overrides)
    )
    for value in dates.values():
        month(value)
    return replace(
        finance, reporting_price_base_year=report_year, price_base_date_overrides=dates
    )


def _source_finance(
    plant: PlantSpec, financial: FinancialAssumptions
) -> FinancialAssumptions:
    finance = _dated_finance(plant, _effective_rate(plant, financial))
    changes_prices = (
        plant.price_basis is not None
        or plant.price_base_year is not None
        or plant.price_basis_overrides
        or plant.price_base_year_overrides
        or finance.price_base_year_overrides
    )
    if finance.reporting_price_base_year is None:
        if changes_prices:
            raise ValueError("Set financial.reporting_price_base_year for input bases.")
        return finance
    _price_year(
        finance.reporting_price_base_year, "financial.reporting_price_base_year"
    )
    bases = _price_basis_overrides(finance)
    years = dict(finance.price_base_year_overrides)
    if years.keys() - set(MONETARY_INPUTS.values()):
        raise ValueError("financial.price_base_year_overrides has unknown cost inputs.")
    if plant.price_basis is not None:
        bases.update(dict.fromkeys(_PLANT_PRICES, plant.price_basis))
    if plant.price_base_year is not None:
        years.update(dict.fromkeys(_PLANT_PRICES, plant.price_base_year))
    bases.update(_plant_override("price_basis_overrides", plant.price_basis_overrides))
    years.update(
        _plant_override("price_base_year_overrides", plant.price_base_year_overrides)
    )
    for name, year in years.items():
        _price_year(year, f"{name} price base year")
    if finance.price_base_year is not None:
        _price_year(finance.price_base_year, "financial.price_base_year")
    updated = replace(
        finance, price_basis_overrides=bases, price_base_year_overrides=years
    )
    _price_basis_overrides(updated)
    return updated


def _source_input_bases(
    ledger: pd.DataFrame, financial: FinancialAssumptions
) -> tuple[dict[str, str], dict[str, int | None]]:
    overrides = financial.price_basis_overrides
    bases = {}
    years = {}
    for column, name in MONETARY_INPUTS.items():
        if column not in ledger:
            continue
        basis = overrides.get(name, financial.price_basis)
        base = financial.price_base_year_overrides.get(name, financial.price_base_year)
        date_base = financial.price_base_date_overrides.get(name)
        if date_base is not None:
            base = month(date_base) // 12
        if basis == "real" and base is None and ledger[column].ne(0).any():
            raise ValueError(f"Set a price base year for real input {name}.")
        bases[name] = basis
        years[name] = base if basis == "real" else None
    return bases, years


def _check_real_sources(ledger: pd.DataFrame, financial: FinancialAssumptions) -> None:
    bases, years = _source_input_bases(ledger, financial)
    if financial.discount_rate_basis != "real":
        raise ValueError("Source-aware real results require a real discount rate.")
    for column, name in MONETARY_INPUTS.items():
        if (
            name in bases
            and ledger[column].ne(0).any()
            and (
                bases[name] != "real"
                or years[name] != financial.reporting_price_base_year
            )
        ):
            raise ValueError(
                f"{name} does not match the real reporting price base year. "
                "Supply inflation or rebase the input."
            )


def _price_factors(
    ledger: pd.DataFrame, inflation: float, price_year: int
) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        escalation = np.power(1 + inflation, ledger.index.to_numpy() - price_year)
    if not (np.isfinite(escalation) & (escalation > 0)).all():
        raise ValueError("The inflation rate and years produce invalid price factors.")
    return escalation


def _apply_inflation(
    ledger: pd.DataFrame,
    financial: FinancialAssumptions,
    inflation_rate: float,
    rate: float,
) -> float:
    """Escalate real inputs to nominal in place; return the nominal discount rate."""
    inflation = _number(inflation_rate, "Inflation rate")
    if inflation <= -1:
        raise ValueError("Inflation rate must be greater than -100%.")
    if financial.reporting_price_base_year is None:
        if financial.price_base_year is None:
            raise ValueError("Set the price base year when enabling inflation.")
        price_year = calendar_year(financial.price_base_year)
        overrides = _price_basis_overrides(financial)
        factors = _price_factors(ledger, inflation, price_year)
        for column, name in MONETARY_INPUTS.items():
            if (
                column in ledger
                and overrides.get(name, financial.price_basis) == "real"
            ):
                ledger[column] *= factors
    else:
        price_year = financial.reporting_price_base_year
        bases, years = _source_input_bases(ledger, financial)
        for column, name in MONETARY_INPUTS.items():
            if bases.get(name) == "real" and (year := years[name]) is not None:
                ledger[column] *= _price_factors(ledger, inflation, year)
    if financial.discount_rate_basis == "real":
        rate = (1 + rate) * (1 + inflation) - 1
    ledger["price_basis"] = "nominal"
    ledger["price_base_year"] = price_year
    ledger["nominal_discount_rate"] = rate
    return rate


def _discount_factors(rate: float, base_year: int, years: pd.RangeIndex) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        discount = np.power(1 + rate, base_year - years.to_numpy())
    if not (np.isfinite(discount) & (discount > 0)).all():
        raise ValueError(
            "The discount rate and years produce invalid discount factors."
        )
    return discount


def _cost_columns(ledger: pd.DataFrame) -> list[str]:
    return [name for name in (*COST_COLUMNS, *LIFECYCLE_COSTS) if name in ledger]


def _base_months(
    ledger: pd.DataFrame, finance: FinancialAssumptions
) -> dict[str, int | None]:
    _, years = _source_input_bases(ledger, finance)
    return {
        name: (
            month(finance.price_base_date_overrides[name])
            if name in finance.price_base_date_overrides
            else 12 * year + 11
        )
        if year is not None
        else None
        for name, year in years.items()
    }


def _record_inflation_audit(
    audit: list[InflationAuditRow],
    ledger: pd.DataFrame,
    periods: list[Period],
    bases: Mapping[str, int | None],
    levels: Mapping[int, float],
    factors: Mapping[int, np.ndarray],
    timeline: Timeline,
) -> None:
    columns = [column for column in MONETARY_INPUTS if column in ledger]
    actuals = timeline.actuals if isinstance(timeline.actuals, Mapping) else {}
    cutoff = max((month(m) for m in actuals.get("months", {})), default=None)
    vintage = actuals.get("vintage")
    anchor = min(levels, default=None)

    def source(point: int) -> str:
        if cutoff is not None and point <= cutoff:
            return "actual"
        if cutoff is None and point == anchor:
            return "forecast_anchor"
        return "forecast"

    for i, (period, values) in enumerate(
        zip(periods, ledger[columns].itertuples(index=False, name=None), strict=True)
    ):
        groups: dict[int | None, list[str]] = {}
        for column, value in zip(columns, values, strict=True):
            if value != 0:
                groups.setdefault(bases[MONETARY_INPUTS[column]], []).append(column)
        end_month = date_month(period.end)
        for base, cost_lines in groups.items():
            indexed = base is not None and base in factors
            audit.append(
                InflationAuditRow(
                    period.start.isoformat(),
                    period.end.isoformat(),
                    "nominal" if base is None else "real",
                    month_text(base) if base is not None else None,
                    month_text(end_month),
                    levels.get(base) if base is not None and indexed else None,
                    levels.get(end_month) if indexed else None,
                    source(base) if base is not None and indexed else None,
                    source(end_month) if indexed else None,
                    float(factors[base][i]) if base is not None and indexed else 1.0,
                    "indexed"
                    if indexed
                    else ("nominal_no_uplift" if base is None else "no_cpi_required"),
                    tuple(cost_lines),
                    vintage if indexed else None,
                )
            )


def _apply_dated_prices(
    ledger: pd.DataFrame,
    finance: FinancialAssumptions,
    timeline: Timeline,
    rate: float,
    *,
    audit: list[InflationAuditRow] | None = None,
) -> np.ndarray:
    periods = [financial_period(year, timeline.year_end) for year in ledger.index]
    dates = [period.end for period in periods]
    months = [date_month(day) for day in dates]
    term = np.array([(day - timeline.valuation).days / 365.25 for day in dates])
    with np.errstate(over="ignore", under="ignore"):
        discount = np.power(1 + rate, -term)
    bases = _base_months(ledger, finance)
    valuation_month = date_month(timeline.valuation)
    levels: dict[int, float] = {}
    factors: dict[int, np.ndarray] = {}
    if timeline.indexed:
        requested = {valuation_month, timeline.reporting_month, *months}
        requested.update(base for base in bases.values() if base is not None)
        levels = inflation_levels(
            requested, actuals=timeline.actuals, forecast=timeline.forecast
        )
        price_index = np.array([levels[point] for point in months])
        factors = {
            base: price_index / levels[base]
            for base in set(bases.values())
            if base is not None
        }
        if finance.discount_rate_basis == "real":
            discount *= levels[valuation_month] / price_index
        ledger["index_multiplier"] = price_index / levels[timeline.reporting_month]
    else:
        if finance.discount_rate_basis != "real":
            raise ValueError(
                "A dated case without inflation needs a real discount rate."
            )
        for column, name in MONETARY_INPUTS.items():
            if (
                name in bases
                and ledger[column].ne(0).any()
                and bases[name] != timeline.reporting_month
            ):
                raise ValueError(
                    f"{name} is not in the reporting price month; supply inflation."
                )
    if not (np.isfinite(discount) & (discount > 0)).all():
        raise ValueError("The dated discount factors must be positive and finite.")
    if audit is not None:
        _record_inflation_audit(
            audit, ledger, periods, bases, levels, factors, timeline
        )
    for column, name in MONETARY_INPUTS.items():
        if (base := bases.get(name)) is not None and base in factors:
            ledger[column] *= factors[base]
    ledger["payment_date_ordinal"] = [day.toordinal() for day in dates]
    return discount


def _build_ledger(
    plant: PlantSpec,
    scenario: Scenario,
    financial: FinancialAssumptions,
    *,
    audit: list[InflationAuditRow] | None = None,
) -> pd.DataFrame:
    inputs = _validate_plant_and_finance(plant, financial)
    start_year, lifetime = inputs.start_year, inputs.lifetime
    capital, lifecycle = _lifecycle_schedules(plant)
    ledger_years = _ledger_years(start_year, lifetime, capital, lifecycle)
    operating_years = pd.RangeIndex(start_year, start_year + lifetime, name="year")
    production, operating_costs = _operating_costs(
        plant, scenario, inputs, operating_years
    )

    timeline = (
        build_timeline(financial.dated, inputs.base_year)
        if financial.dated is not None
        else None
    )
    fraction = 1.0
    if timeline is not None and timeline.first_operating_date is not None:
        first_period = financial_period(start_year, timeline.year_end)
        fraction = stub_fraction(first_period, timeline.first_operating_date)
        production.iloc[0] *= fraction
        for operating_amounts in operating_costs.values():
            operating_amounts.iloc[0] *= fraction

    ledger = pd.DataFrame(index=ledger_years)
    ledger["capacity_mw"] = pd.Series(inputs.capacity, index=operating_years).reindex(
        ledger_years, fill_value=0
    )
    ledger["generation_mwh"] = production.reindex(ledger_years, fill_value=0)
    if timeline is not None:
        ledger["period_fraction"] = 1.0
        ledger.loc[start_year, "period_fraction"] = fraction
    ledger["capital_gbp"] = pd.Series(capital, dtype=float).reindex(
        ledger_years, fill_value=0
    )
    for name, values in operating_costs.items():
        ledger[name] = values.reindex(ledger_years, fill_value=0)
    for name, amounts in lifecycle.items():
        sign = -1 if name == "residual_value_gbp" else 1
        ledger[name] = (
            pd.Series(amounts, dtype=float).reindex(ledger_years, fill_value=0) * sign
        )

    if timeline is not None:
        discount = _apply_dated_prices(
            ledger, financial, timeline, inputs.rate, audit=audit
        )
    else:
        rate = inputs.rate
        if financial.inflation_rate is not None:
            rate = _apply_inflation(ledger, financial, financial.inflation_rate, rate)
        elif financial.reporting_price_base_year is not None:
            _check_real_sources(ledger, financial)
        discount = _discount_factors(rate, inputs.base_year, ledger_years)
    ledger["discount_factor"] = discount
    ledger["total_cost_gbp"] = ledger[_cost_columns(ledger)].sum(axis=1)
    ledger["discounted_cost_gbp"] = ledger.total_cost_gbp * discount
    ledger["discounted_generation_mwh"] = ledger.generation_mwh * discount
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
        and annualised capital plus fixed O&M.

    Raises
    ------
    ValueError
        If an input is invalid (for example, an incomplete or duplicate
        operating profile), price or discount factors are invalid, or
        discounted lifetime generation is zero or not finite.

    Notes
    -----
    Discount costs and production to the start of the discount base year;
    earlier years are compounded forward. For annual LCOE, capital and the
    net non-capital costs of zero-generation years are allocated to
    producing years in proportion to their discounted generation. Annual
    LCOE is undefined in years with no generation.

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
    effective = _source_finance(plant, financial)
    if include_inflation_audit and effective.dated is None:
        raise ValueError("Inflation audit requires financial.dated.")
    audit: list[InflationAuditRow] = []
    ledger = _build_ledger(
        plant, scenario, effective, audit=audit if include_inflation_audit else None
    )
    discount = ledger.discount_factor
    cost_columns = _cost_columns(ledger)
    discounted_costs = ledger[cost_columns].multiply(discount, axis=0).sum()
    discounted_generation = ledger.discounted_generation_mwh.sum()
    if not np.isfinite(discounted_generation) or discounted_generation <= 0:
        raise ValueError("Lifetime discounted generation must be positive and finite.")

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
    metadata = _pricing_metadata(plant, effective, ledger)
    tariffs = _break_even_tariffs(ledger, effective, lcoe)
    return LCOEResult(
        lcoe,
        breakdown,
        ledger,
        annual,
        _annualised_fixed_cost(ledger),
        metadata,
        tariffs,
        tuple(audit),
    )


def _break_even_tariffs(
    ledger: pd.DataFrame, finance: FinancialAssumptions, flat_price: float
) -> BreakEvenTariffs | None:
    if finance.reporting_price_base_year is None:
        # Preserve the annual legacy result and its exact output schema.
        return None
    if "index_multiplier" in ledger:
        assert finance.dated is not None  # noqa: S101
        reporting_date = str(finance.dated["reporting_price_date"])
        multipliers = ledger.index_multiplier.to_numpy(dtype=float)
    elif finance.inflation_rate is not None:
        reporting_date = str(finance.reporting_price_base_year)
        multipliers = _price_factors(
            ledger, finance.inflation_rate, finance.reporting_price_base_year
        )
    else:
        return None
    flat_weight = float(ledger.discounted_generation_mwh.sum())
    indexed_weight = float((ledger.discounted_generation_mwh * multipliers).sum())
    if not np.isfinite(indexed_weight) or indexed_weight <= 0:
        raise ValueError("Discounted indexed generation must be positive and finite.")
    cost = float(ledger.discounted_cost_gbp.sum())
    price = cost / indexed_weight
    if not np.isfinite(price):
        raise ValueError("The indexed tariff is outside the supported numeric range.")
    return BreakEvenTariffs(
        flat_price, price, reporting_date, cost, flat_weight, indexed_weight
    )


def _pricing_metadata(
    plant: PlantSpec, finance: FinancialAssumptions, ledger: pd.DataFrame
) -> PricingMetadata | None:
    if finance.reporting_price_base_year is None:
        return None
    if finance.dated is not None:
        return _dated_metadata(
            plant, finance, ledger, finance.reporting_price_base_year
        )
    nominal = finance.inflation_rate is not None
    bases, years = _source_input_bases(ledger, finance)
    return PricingMetadata(
        valuation_year=finance.base_year,
        reporting_price_base_year=finance.reporting_price_base_year,
        tariff_basis="flat nominal" if nominal else "inflation-linked",
        applied_discount_rate=(
            float(ledger.nominal_discount_rate.iloc[0])
            if nominal
            else finance.discount_rate
        ),
        discount_rate_basis="nominal" if nominal else "real",
        discount_rate_source=(
            "plant"
            if plant.discount_rate is not None and not finance.use_common_discount_rate
            else "portfolio"
        ),
        input_price_bases=bases,
        input_price_base_years=years,
    )


def _dated_metadata(
    plant: PlantSpec,
    finance: FinancialAssumptions,
    ledger: pd.DataFrame,
    report_year: int,
) -> PricingMetadata:
    assert finance.dated is not None  # noqa: S101
    timeline = build_timeline(finance.dated, finance.base_year)
    bases, years = _source_input_bases(ledger, finance)
    dates = _base_months(ledger, finance)
    actuals = timeline.actuals if isinstance(timeline.actuals, Mapping) else {}
    return PricingMetadata(
        finance.base_year,
        report_year,
        "flat nominal" if timeline.indexed else "inflation-linked",
        finance.discount_rate,
        finance.discount_rate_basis,
        "plant"
        if plant.discount_rate is not None and not finance.use_common_discount_rate
        else "portfolio",
        bases,
        years,
        timeline.valuation.isoformat(),
        month_text(timeline.reporting_month),
        timeline.year_end,
        {
            name: month_text(value) if value is not None else None
            for name, value in dates.items()
        },
        actuals.get("vintage"),
        max(actuals.get("months", {}), default=None),
        timeline.forecast,
    )


def _annualised_fixed_cost(ledger: pd.DataFrame) -> float:
    """Return annualised capital and fixed O&M in GBP/kW-year.

    Other whole-life and operating costs are excluded.
    """
    capacity_years = (
        ledger.capacity_mw * ledger.discount_factor * ledger.get("period_fraction", 1.0)
    ).sum() * 1000
    fixed_cost = (ledger.capital_gbp + ledger.fixed_opex_gbp) * ledger.discount_factor
    return float(fixed_cost.sum() / capacity_years)
