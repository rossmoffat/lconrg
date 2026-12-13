"""Calculate levelised costs from a single annual cashflow ledger."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
import pandas as pd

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
    """Plant characteristics and costs in GBP.

    Set variable_opex_gbp_per_mwh for new cases. If omitted, the legacy
    hourly rate is converted using nameplate capacity.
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


@dataclass(frozen=True)
class Scenario:
    """Operating assumptions, scalar or by operating year.

    Load factor is the fraction of available hours spent generating.
    The plant generates at rated net output whenever it is on.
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
    """Base year for discounting and annual discount rate as a fraction."""

    base_year: int
    discount_rate: float
    inflation_rate: float | None = None
    price_base_year: int | None = None
    price_basis: str = "real"
    price_basis_overrides: Mapping[str, str] = field(default_factory=dict)
    discount_rate_basis: str = "nominal"


@dataclass(frozen=True)
class LCOEResult:
    """All reported costs come from the same annual ledger.

    ``annualised_fixed_cost_gbp_per_kw_year`` is the annualised capital and
    fixed O&M cost: discounted capital and fixed O&M divided by discounted
    capacity-years. It excludes major maintenance, decommissioning, residual
    value, variable O&M, fuel, carbon and CO₂ transport and storage.
    """

    lcoe_gbp_per_mwh: float
    cost_breakdown_gbp_per_mwh: pd.Series
    annual_cashflows: pd.DataFrame
    annual_lcoe_gbp_per_mwh: pd.Series
    annualised_fixed_cost_gbp_per_kw_year: float


def _year(value: object) -> int:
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
        year = _year(key)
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
    start_year = _year(plant.start_year)
    base_year = _year(financial.base_year)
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
    if financial.price_base_year is None:
        raise ValueError("Set the price base year when enabling inflation.")
    price_year = _year(financial.price_base_year)
    overrides = _price_basis_overrides(financial)
    with np.errstate(over="ignore", under="ignore"):
        escalation = np.power(1 + inflation, ledger.index.to_numpy() - price_year)
    if not (np.isfinite(escalation) & (escalation > 0)).all():
        raise ValueError("The inflation rate and years produce invalid price factors.")
    for column, input_name in MONETARY_INPUTS.items():
        if (
            column in ledger
            and overrides.get(input_name, financial.price_basis) == "real"
        ):
            ledger[column] = ledger[column] * escalation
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


def _build_ledger(
    plant: PlantSpec, scenario: Scenario, financial: FinancialAssumptions
) -> pd.DataFrame:
    inputs = _validate_plant_and_finance(plant, financial)
    start_year, lifetime = inputs.start_year, inputs.lifetime
    capital, lifecycle = _lifecycle_schedules(plant)
    ledger_years = _ledger_years(start_year, lifetime, capital, lifecycle)
    operating_years = pd.RangeIndex(start_year, start_year + lifetime, name="year")
    production, operating_costs = _operating_costs(
        plant, scenario, inputs, operating_years
    )

    ledger = pd.DataFrame(index=ledger_years)
    ledger["capacity_mw"] = pd.Series(inputs.capacity, index=operating_years).reindex(
        ledger_years, fill_value=0
    )
    ledger["generation_mwh"] = production.reindex(ledger_years, fill_value=0)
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

    rate = inputs.rate
    if financial.inflation_rate is not None:
        rate = _apply_inflation(ledger, financial, financial.inflation_rate, rate)
    discount = _discount_factors(rate, inputs.base_year, ledger_years)
    ledger["discount_factor"] = discount
    ledger["total_cost_gbp"] = ledger[_cost_columns(ledger)].sum(axis=1)
    ledger["discounted_cost_gbp"] = ledger.total_cost_gbp * discount
    ledger["discounted_generation_mwh"] = ledger.generation_mwh * discount
    return ledger


def calculate_lcoe(
    plant: PlantSpec, scenario: Scenario, financial: FinancialAssumptions
) -> LCOEResult:
    """Use annual costs and production discounted to the start of the base year.

    Years before the base year are compounded forward. Capital is allocated
    across producing years in proportion to discounted generation, as are
    operating costs from idle years. Annual LCOE is undefined in idle years.
    The combined operating and spending window must not exceed 1,000 years.
    """
    ledger = _build_ledger(plant, scenario, financial)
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
    return LCOEResult(lcoe, breakdown, ledger, annual, _annualised_fixed_cost(ledger))


def _annualised_fixed_cost(ledger: pd.DataFrame) -> float:
    """Return annualised capital and fixed O&M in GBP/kW-year.

    Other whole-life and operating costs are excluded.
    """
    capacity_years = (ledger.capacity_mw * ledger.discount_factor).sum() * 1000
    fixed_cost = (ledger.capital_gbp + ledger.fixed_opex_gbp) * ledger.discount_factor
    return float(fixed_cost.sum() / capacity_years)
