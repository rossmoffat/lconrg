"""Construct the annual physical and discounted cashflow ledger."""

from collections.abc import Mapping
from datetime import date
from numbers import Integral
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._pricing import (
    ResolvedCostPrice,
    ResolvedPricing,
    _price_basis_overrides,
    _price_factors,
)
from .dated import (
    InflationAuditRow,
    Period,
    Timeline,
    _cpi_source,
    date_month,
    financial_period,
    inflation_levels,
    month,
    month_text,
    stub_fraction,
)
from .fx import _finite
from .scenario import (
    _LEDGER_MONETARY_INPUTS,
    _MAX_LEDGER_YEARS,
    LIFECYCLE_COSTS,
    FinancialAssumptions,
    PlantSpec,
    Profile,
    Scenario,
    YearMapping,
    calendar_year,
)


def _dated_values(profile: YearMapping | pd.Series, label: str) -> dict[int, float]:
    if not isinstance(profile, (Mapping, pd.Series)):
        raise ValueError(f"{label} must be a year-to-amount object.")
    values = {}
    for key, value in profile.items():
        year = calendar_year(key)
        if year in values:
            raise ValueError(f"{label} has more than one value for {year}.")
        values[year] = _finite(value, f"{label} for {year}")
    return values


def _profile(
    profile: Profile,
    years: pd.Index,
    label: str,
    *,
    year_scope: str = "operating years",
    field: str | None = None,
) -> pd.Series:
    if isinstance(profile, (Mapping, pd.Series)):
        values = _dated_values(profile, label)
        missing = sorted(set(years) - values.keys())
        extra = sorted(values.keys() - set(years))
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing years: {', '.join(map(str, missing))}")
            if extra:
                details.append(f"outside {year_scope}: {', '.join(map(str, extra))}")
            context = f" Field: {field}." if field else ""
            raise ValueError(f"{label} has {'; '.join(details)}.{context}")
        return pd.Series(values, dtype=float).reindex(years)
    return pd.Series(_finite(profile, label), index=years, dtype=float)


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
    start_year: int
    lifetime: int


def _validate_plant_and_finance(
    plant: PlantSpec, financial: FinancialAssumptions
) -> _PlantInputs:
    capacity = _finite(plant.capacity_mw, "Capacity")
    efficiency = _finite(plant.efficiency, "Efficiency")
    intensity = _finite(plant.fuel_carbon_intensity_t_per_mwh, "Fuel carbon intensity")
    capture = _finite(plant.carbon_capture_rate, "Carbon capture rate")
    rate = _finite(financial.discount_rate, "Discount rate")
    start_year = calendar_year(plant.start_year)
    calendar_year(financial.base_year)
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
        start_year,
        int(lifetime),
    )


def _lifecycle_schedules(
    plant: PlantSpec,
    development: YearMapping | pd.Series | None = None,
) -> tuple[dict[int, float], dict[str, dict[int, float]]]:
    capital = _dated_values(plant.capital_cost_gbp, "Capital cost")
    lifecycle = {}
    shared = development is not None
    if shared and any(amount < 0 for amount in capital.values()):
        raise ValueError("Capital cost amounts must be nonnegative with shared costs.")
    schedules = {name: getattr(plant, name) for name in LIFECYCLE_COSTS}
    if shared:
        schedules["development_cost_gbp"] = development
    for name, schedule in schedules.items():
        amounts = _dated_values(schedule, name)
        if (not shared or name != "residual_value_gbp") and any(
            amount < 0 for amount in amounts.values()
        ):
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


def _operating_quantities(
    plant: PlantSpec,
    scenario: Scenario,
    inputs: _PlantInputs,
    operating_years: pd.RangeIndex,
) -> tuple[pd.Series, dict[str, pd.Series], bool]:
    loads = _fraction(
        _profile(
            scenario.load_factor, operating_years, "Load factor", field="load_factor"
        ),
        "Load factor",
    )
    availability = _fraction(
        _profile(
            plant.availability, operating_years, "Availability", field="availability"
        ),
        "Availability",
    )
    hours = _profile(
        scenario.hours_in_year, operating_years, "Hours in year", field="hours_in_year"
    )
    if (hours <= 0).any():
        raise ValueError("Hours in year must be positive.")
    production = inputs.capacity * (hours * availability * loads)
    fuel = production / inputs.efficiency
    emitted = fuel * inputs.intensity * (1 - inputs.capture)
    stored = fuel * inputs.intensity * inputs.capture
    quantities = {
        "fuel_price_gbp_per_mwh": fuel,
        "carbon_price_gbp_per_tonne": emitted,
        "co2_transport_storage_gbp_per_tonne": stored,
    }
    return production, quantities, bool((loads.gt(0) & availability.gt(0)).any())


def _operating_costs(
    plant: PlantSpec,
    scenario: Scenario,
    inputs: _PlantInputs,
    operating_years: pd.RangeIndex,
) -> tuple[pd.Series, dict[str, pd.Series], bool]:
    production, quantities, generation_expected = _operating_quantities(
        plant, scenario, inputs, operating_years
    )
    if plant.variable_opex_gbp_per_mwh is None:
        variable_opex_rate = (
            _profile(
                plant.variable_opex_gbp_per_hour,
                operating_years,
                "Variable O&M (£/hour)",
                field="variable_opex_gbp_per_hour",
            )
            / inputs.capacity
        )
    else:
        variable_opex_rate = _profile(
            plant.variable_opex_gbp_per_mwh,
            operating_years,
            "Variable O&M (£/MWh)",
            field="variable_opex_gbp_per_mwh",
        )
    costs = {
        "fixed_opex_gbp": _profile(
            plant.fixed_opex_gbp, operating_years, "Fixed opex", field="fixed_opex_gbp"
        ),
        "variable_opex_gbp": production * variable_opex_rate,
        "fuel_gbp": quantities["fuel_price_gbp_per_mwh"]
        * _profile(
            scenario.fuel_price_gbp_per_mwh,
            operating_years,
            "Fuel price",
            field="fuel_price_gbp_per_mwh",
        ),
        "carbon_emissions_gbp": quantities["carbon_price_gbp_per_tonne"]
        * _profile(
            scenario.carbon_price_gbp_per_tonne,
            operating_years,
            "Carbon price",
            field="carbon_price_gbp_per_tonne",
        ),
        "carbon_transport_storage_gbp": quantities[
            "co2_transport_storage_gbp_per_tonne"
        ]
        * _profile(
            scenario.co2_transport_storage_gbp_per_tonne,
            operating_years,
            "CO₂ storage price",
            field="co2_transport_storage_gbp_per_tonne",
        ),
    }
    return production, costs, generation_expected


def _check_real_sources(
    ledger: pd.DataFrame,
    financial: FinancialAssumptions,
    costs: dict[str, ResolvedCostPrice],
) -> None:
    if financial.discount_rate_basis != "real":
        raise ValueError("Source-aware real results require a real discount rate.")
    for column, name in _LEDGER_MONETARY_INPUTS.items():
        if (
            name in costs
            and ledger[column].ne(0).any()
            and (
                costs[name].basis != "real"
                or costs[name].base_year != financial.reporting_price_base_year
            )
        ):
            raise ValueError(
                f"{name} does not match the real reporting price base year. "
                "Supply inflation or rebase the input."
            )


def _apply_inflation(
    ledger: pd.DataFrame,
    financial: FinancialAssumptions,
    costs: dict[str, ResolvedCostPrice],
    inflation_rate: float,
    rate: float,
) -> float:
    """Escalate real inputs to nominal in place; return the nominal discount rate."""
    inflation = _finite(inflation_rate, "Inflation rate")
    if inflation <= -1:
        raise ValueError("Inflation rate must be greater than -100%.")
    if financial.reporting_price_base_year is None:
        if financial.price_base_year is None:
            raise ValueError("Set the price base year when enabling inflation.")
        price_year = calendar_year(financial.price_base_year)
        overrides = _price_basis_overrides(financial)
        factors = _price_factors(ledger, inflation, price_year)
        for column, name in _LEDGER_MONETARY_INPUTS.items():
            if (
                column in ledger
                and overrides.get(name, financial.price_basis) == "real"
            ):
                ledger[column] *= factors
    else:
        price_year = financial.reporting_price_base_year
        for column, name in _LEDGER_MONETARY_INPUTS.items():
            if name in costs and (year := costs[name].base_year) is not None:
                ledger[column] *= _price_factors(ledger, inflation, year)
    if financial.discount_rate_basis == "real":
        rate = (1 + rate) * (1 + inflation) - 1
    ledger["price_basis"] = "nominal"
    ledger["price_base_year"] = price_year
    ledger["nominal_discount_rate"] = rate
    return rate


def _discount_factors(rate: float, base_year: int, years: pd.Index) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        discount = np.power(1 + rate, base_year - years.to_numpy())
    if not (np.isfinite(discount) & (discount > 0)).all():
        raise ValueError(
            "The discount rate and years produce invalid discount factors."
        )
    return discount


def _cost_columns(ledger: pd.DataFrame) -> list[str]:
    return [name for name in _LEDGER_MONETARY_INPUTS if name in ledger]


def _record_inflation_audit(
    audit: list[InflationAuditRow],
    ledger: pd.DataFrame,
    periods: list[Period],
    bases: Mapping[str, int | None],
    levels: Mapping[int, float],
    factors: Mapping[int, np.ndarray],
    timeline: Timeline,
) -> None:
    columns = [column for column in _LEDGER_MONETARY_INPUTS if column in ledger]
    actuals = timeline.actuals if isinstance(timeline.actuals, Mapping) else {}
    cutoff = max((month(m) for m in actuals.get("months", {})), default=None)
    vintage = actuals.get("vintage")
    anchor = min(levels, default=None)

    for i, (period, values) in enumerate(
        zip(periods, ledger[columns].itertuples(index=False, name=None), strict=True)
    ):
        groups: dict[int | None, list[str]] = {}
        for column, value in zip(columns, values, strict=True):
            if value != 0:
                base = bases[_LEDGER_MONETARY_INPUTS[column]]
                groups.setdefault(base, []).append(column)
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
                    _cpi_source(base, cutoff, anchor)
                    if base is not None and indexed
                    else None,
                    _cpi_source(end_month, cutoff, anchor) if indexed else None,
                    float(factors[base][i]) if base is not None and indexed else 1.0,
                    "indexed"
                    if indexed
                    else ("nominal_no_uplift" if base is None else "no_cpi_required"),
                    tuple(cost_lines),
                    vintage if indexed else None,
                )
            )


def _normalize_dated_costs(
    ledger: pd.DataFrame,
    costs: dict[str, ResolvedCostPrice],
    timeline: Timeline,
    *,
    audit: list[InflationAuditRow] | None = None,
) -> np.ndarray | None:
    """Normalize cash in place and return the deflator for real LCOE discounting."""
    periods = [financial_period(year, timeline.year_end) for year in ledger.index]
    dates = [period.end for period in periods]
    months = [date_month(day) for day in dates]
    deflator = None
    bases = {name: c.base_month for name, c in costs.items()}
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
        deflator = levels[valuation_month] / price_index
        ledger["index_multiplier"] = price_index / levels[timeline.reporting_month]
    else:
        for column, name in _LEDGER_MONETARY_INPUTS.items():
            if (
                name in bases
                and ledger[column].ne(0).any()
                and bases[name] != timeline.reporting_month
            ):
                raise ValueError(
                    f"{name} is not in the reporting price month; supply inflation."
                )
    if audit is not None:
        _record_inflation_audit(
            audit, ledger, periods, bases, levels, factors, timeline
        )
    for column, name in _LEDGER_MONETARY_INPUTS.items():
        if (base := bases.get(name)) is not None and base in factors:
            ledger[column] *= factors[base]
    ledger["payment_date_ordinal"] = [day.toordinal() for day in dates]
    return deflator


def _dated_year_fractions(
    valuation_date: date, payment_ordinals: np.ndarray
) -> np.ndarray:
    return (payment_ordinals - valuation_date.toordinal()) / 365.25


def _dated_discount_factors(
    rate: float,
    valuation_date: date,
    payment_ordinals: np.ndarray,
    deflator: np.ndarray | None = None,
) -> np.ndarray:
    term = _dated_year_fractions(valuation_date, payment_ordinals)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        discount = np.power(1 + rate, -term)
        if deflator is not None:
            discount *= deflator
    if not (np.isfinite(discount) & (discount > 0)).all():
        raise ValueError("The dated discount factors must be positive and finite.")
    return discount


def _value_dated_ledger(
    ledger: pd.DataFrame,
    pricing: ResolvedPricing,
    timeline: Timeline,
    deflator: np.ndarray | None,
) -> pd.DataFrame:
    financial = pricing.financial
    discount = _dated_discount_factors(
        _finite(financial.discount_rate, "Discount rate"),
        timeline.valuation,
        ledger.payment_date_ordinal.to_numpy(),
        deflator if financial.discount_rate_basis == "real" else None,
    )
    return _apply_discount(ledger, discount)


def _first_operating_fraction(start_year: int, timeline: Timeline | None) -> float:
    if timeline is None or timeline.first_operating_date is None:
        return 1.0
    period = financial_period(start_year, timeline.year_end)
    return stub_fraction(period, timeline.first_operating_date)


def _resolve_annual_ledger(
    plant: PlantSpec,
    scenario: Scenario,
    pricing: ResolvedPricing,
    *,
    development: YearMapping | pd.Series | None = None,
) -> pd.DataFrame:
    """Resolve physical output and signed costs in their input price bases."""
    inputs = _validate_plant_and_finance(plant, pricing.financial)
    start_year, lifetime = inputs.start_year, inputs.lifetime
    capital, lifecycle = _lifecycle_schedules(plant, development)
    ledger_years = _ledger_years(start_year, lifetime, capital, lifecycle)
    operating_years = pd.RangeIndex(start_year, start_year + lifetime, name="year")
    production, operating_costs, generation_expected = _operating_costs(
        plant, scenario, inputs, operating_years
    )

    timeline = pricing.timeline
    fraction = _first_operating_fraction(start_year, timeline)
    if fraction != 1:
        production.iloc[0] *= fraction
        for operating_amounts in operating_costs.values():
            operating_amounts.iloc[0] *= fraction
    if generation_expected and production.eq(0).all():
        raise ValueError("Lifetime discounted generation must be positive and finite.")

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

    return ledger


def _value_annual_ledger(
    ledger: pd.DataFrame,
    pricing: ResolvedPricing,
    *,
    audit: list[InflationAuditRow] | None = None,
) -> tuple[pd.DataFrame, dict[str, ResolvedCostPrice]]:
    """Apply LCOE prices and discount factors to a ledger owned by the caller."""
    financial = pricing.financial
    timeline = pricing.timeline
    rate = _finite(financial.discount_rate, "Discount rate")
    costs = (
        pricing.active(ledger)
        if financial.reporting_price_base_year is not None
        else {}
    )
    if timeline is not None:
        if not timeline.indexed and financial.discount_rate_basis != "real":
            raise ValueError(
                "A dated case without inflation needs a real discount rate."
            )
        deflator = _normalize_dated_costs(ledger, costs, timeline, audit=audit)
        return _value_dated_ledger(ledger, pricing, timeline, deflator), costs
    else:
        if financial.inflation_rate is not None:
            rate = _apply_inflation(
                ledger, financial, costs, financial.inflation_rate, rate
            )
        elif financial.reporting_price_base_year is not None:
            _check_real_sources(ledger, financial, costs)
        discount = _discount_factors(
            rate, calendar_year(financial.base_year), ledger.index
        )
    return _apply_discount(ledger, discount), costs


def _apply_discount(ledger: pd.DataFrame, discount: np.ndarray) -> pd.DataFrame:
    ledger["discount_factor"] = discount
    ledger["total_cost_gbp"] = ledger[_cost_columns(ledger)].sum(axis=1)
    ledger["discounted_cost_gbp"] = ledger.total_cost_gbp * discount
    ledger["discounted_generation_mwh"] = ledger.generation_mwh * discount
    return ledger


def _build_ledger(
    plant: PlantSpec, scenario: Scenario, pricing: ResolvedPricing
) -> tuple[pd.DataFrame, dict[str, ResolvedCostPrice]]:
    return _value_annual_ledger(
        _resolve_annual_ledger(plant, scenario, pricing), pricing
    )
