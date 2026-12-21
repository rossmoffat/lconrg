"""Load complete LCOE cases from JSON and optional market forecasts."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .market import MarketProfile, load_market_profile
from .scenario import LIFECYCLE_COSTS, FinancialAssumptions, PlantSpec, Scenario


@dataclass(frozen=True)
class Case:
    """Inputs for one LCOE calculation.

    Attributes
    ----------
    plant : PlantSpec
        Plant characteristics, operating lifetime and spending schedules.
    scenario : Scenario
        Operating assumptions and market prices for this plant.
    financial : FinancialAssumptions
        Discounting and price assumptions, including imported price bases.
    """

    plant: PlantSpec
    scenario: Scenario
    financial: FinancialAssumptions


def _unique_json_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Repeated JSON key: {key!r}.")
        values[key] = value
    return values


_PLANT_YEAR_FIELDS = frozenset(
    {
        "capital_cost_gbp",
        "fixed_opex_gbp",
        "variable_opex_gbp_per_hour",
        "variable_opex_gbp_per_mwh",
        "major_maintenance_gbp",
        "decommissioning_gbp",
        "residual_value_gbp",
        "availability",
    }
)
_SCENARIO_YEAR_FIELDS = frozenset(
    {
        "load_factor",
        "fuel_price_gbp_per_mwh",
        "carbon_price_gbp_per_tonne",
        "co2_transport_storage_gbp_per_tonne",
        "hours_in_year",
    }
)


def _year_keys(section: dict[str, Any], fields: frozenset[str]) -> None:
    """Convert year keys in inline plant schedules or operating profiles."""
    for field, value in section.items():
        if field in fields and isinstance(value, dict):
            years = {}
            for key, item in value.items():
                try:
                    year = int(key)
                except ValueError as exc:
                    raise ValueError(
                        f"{field} must map integer years to amounts."
                    ) from exc
                if year in years:
                    raise ValueError(f"{field} has more than one value for {year}.")
                years[year] = item
            section[field] = years


def _plant_from_data(data: dict[str, Any]) -> PlantSpec:
    for field in LIFECYCLE_COSTS:
        if field in data and not isinstance(data[field], dict):
            raise ValueError(f"{field} must be a year-to-amount object.")
    _year_keys(data, _PLANT_YEAR_FIELDS)
    plant = PlantSpec(**data)
    if not isinstance(plant.capital_cost_gbp, dict):
        raise ValueError("capital_cost_gbp must map years to amounts.")
    return plant


def load_json_without_duplicates(text: str | bytes) -> object:
    """Decode a JSON document, rejecting duplicate keys in every object."""
    return json.loads(text, object_pairs_hook=_unique_json_keys)


def parse_case(
    text: str, read_market: Callable[[str, PlantSpec], MarketProfile] | None = None
) -> Case:
    """Parse JSON case text without reading the filesystem.

    Parameters
    ----------
    text : str
        JSON text containing plant, scenario and financial objects.
    read_market : callable, optional
        Resolve a declared market CSV reference. The callable receives the
        reference string exactly as supplied and the parsed plant specification,
        and returns a validated MarketProfile. It is not called for inline
        cases. Without this callback a case cannot reference a CSV.

    Returns
    -------
    Case
        Inputs for the scenario calculator.

    Raises
    ------
    ValueError
        If JSON is malformed, duplicate keys or normalized years are found,
        a market reference has no resolver, or forecast and inline data overlap.
    TypeError
        If a section contains unexpected fields or omits required fields.
    """
    return _parse_sections(load_json_without_duplicates(text), read_market)


def _parse_sections(
    data: object, read_market: Callable[[str, PlantSpec], MarketProfile] | None
) -> Case:
    """Consume a freshly decoded case, normalising its schedules in place."""
    if not isinstance(data, dict) or set(data) != {"plant", "scenario", "financial"}:
        raise ValueError("Expected plant, scenario and financial sections.")
    if not all(isinstance(section, dict) for section in data.values()):
        raise ValueError("Each section must be a JSON object.")

    inputs = data["scenario"]
    if "market_data_csv" in inputs:
        reference = inputs.pop("market_data_csv")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("market_data_csv must be a nonempty local path string.")
    else:
        reference = None

    plant = _plant_from_data(data["plant"])
    _year_keys(inputs, _SCENARIO_YEAR_FIELDS)
    scenario = Scenario(**inputs)
    financial_inputs = data["financial"]
    if (
        "discount_rate" not in financial_inputs
        and plant.discount_rate is not None
        and not financial_inputs.get("use_common_discount_rate", False)
    ):
        financial_inputs = {
            **financial_inputs,
            "discount_rate": plant.discount_rate,
        }
    financial = FinancialAssumptions(**financial_inputs)
    if reference is not None:
        if read_market is None:
            raise ValueError("market_data_csv requires an explicit market resolver.")
        profile = read_market(reference, plant)
        overlap = inputs.keys() & profile.prices.keys()
        if overlap:
            raise ValueError(
                f"{profile.source_name}: {', '.join(sorted(overlap))} "
                "appears in JSON and CSV."
            )
        scenario, financial = profile.apply(scenario, financial)
    return Case(plant, scenario, financial)


def _parse_case(path: Path) -> Case:
    def read_market(reference: str, plant: PlantSpec) -> MarketProfile:
        return load_market_profile(
            path.parent / reference,
            start_year=plant.start_year,
            lifetime_years=plant.lifetime_years,
        )

    from ._split_case import _is_split
    from .portfolio import _split_entry

    data = load_json_without_duplicates(path.read_text(encoding="utf-8"))
    if _is_split(data):
        case = _split_entry(path, data, Path.read_bytes).case
        if case is None:
            raise ValueError("A split case requires a plant.")
        return case
    return _parse_sections(data, read_market)


def load_case(path: str | Path) -> Case:
    """Read a saved JSON case and resolve its optional market forecast.

    Parameters
    ----------
    path : str or pathlib.Path
        UTF-8 JSON file with plant, scenario and financial objects.
        A relative ``scenario.market_data_csv`` path is resolved against
        this file's directory. A versioned split case can also compose plant,
        scenario and finance files. Explicit inline prices may supply fields
        omitted from the CSV. A field supplied by both sources is an error.

    Returns
    -------
    Case
        Inputs for ``calculate_lcoe(case.plant, case.scenario, case.financial)``.
        CSV-backed prices cover the plant's operating years. Their units
        and monetary basis follow :func:`lconrg.load_market_profile`.

    Raises
    ------
    ValueError
        If a referenced file cannot be read, JSON is malformed, required
        sections are missing, or an input or reference fails loader validation.
        Calculation-time checks, such as positive lifetime generation, run
        when the case is passed to :func:`lconrg.calculate_lcoe`.

    Examples
    --------
    With a saved case and its referenced forecast on disk::

        from lconrg import calculate_lcoe, load_case

        case = load_case("cases/base.json")
        result = calculate_lcoe(case.plant, case.scenario, case.financial)
        print(result.lcoe_gbp_per_mwh)
    """
    path = Path(path)
    try:
        return _parse_case(path)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
