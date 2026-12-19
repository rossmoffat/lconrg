"""Versioned project files and the adapter to the dated annual LCOE model."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from .case import Case, _parse_sections, load_json_without_duplicates
from .dated import exact_date, financial_period, month, stub_fraction

_UNITS = MappingProxyType(
    {
        "power": "MW_net",
        "generation": "MWh_net",
        "fuel": "MWh_HHV",
        "money": "major_currency_unit",
        "rates": "fraction",
    }
)
_CURRENCIES = ("GBP", "EUR", "USD")
_DATE_KEYS = (
    "valuation_date",
    "first_operating_date",
    "reporting_price_date",
    "year_end",
)


@dataclass(frozen=True, slots=True)
class ProjectCase:
    """Immutable version 1 inputs for a project with a single entity.

    Load a project with :func:`lconrg.load_project`. The optional annual LCOE
    inputs are stored as an immutable JSON snapshot. :meth:`to_case` decodes
    a fresh copy, so changing its schedules cannot change this project.
    """

    schema_version: ClassVar[int] = 1
    units: ClassVar[Mapping[str, str]] = _UNITS

    entity_id: str
    jurisdiction: str
    functional_currency: str
    reporting_currency: str
    financing_currencies: tuple[str, ...]
    valuation_date: date
    first_operating_date: date
    reporting_price_date: str
    year_end: str
    _annual_lcoe_json: str | None = field(default=None, repr=False)

    def _dates(self) -> dict[str, str]:
        return {
            "valuation_date": self.valuation_date.isoformat(),
            "first_operating_date": self.first_operating_date.isoformat(),
            "reporting_price_date": self.reporting_price_date,
            "year_end": self.year_end,
        }

    def to_json(self) -> str:
        """Serialize the project, preserving values and explicit conventions."""
        data = {
            "schema_version": self.schema_version,
            "entity": {
                "id": self.entity_id,
                "jurisdiction": self.jurisdiction,
                "functional_currency": self.functional_currency,
            },
            "reporting_currency": self.reporting_currency,
            "financing_currencies": self.financing_currencies,
            "units": dict(self.units),
            "dates": self._dates(),
        }
        if self._annual_lcoe_json is not None:
            data["annual_lcoe"] = json.loads(self._annual_lcoe_json)
        return json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n"

    def to_case(self) -> Case:
        """Adapt an inline annual LCOE block to an independent dated GBP case.

        The project must describe a GB entity with GBP functional and reporting
        currencies and no financing currencies. This adapter supplies explicit
        dates and uses the existing case parser. Calculation-time validation
        still runs in :func:`lconrg.calculate_lcoe`.
        """
        if self._annual_lcoe_json is None:
            raise ValueError("A Case adapter requires an annual_lcoe block.")
        if (self.jurisdiction, self.functional_currency, self.reporting_currency) != (
            "GB",
            "GBP",
            "GBP",
        ) or self.financing_currencies:
            raise ValueError(
                "Annual LCOE requires a GB entity using GBP without financing."
            )

        data = json.loads(self._annual_lcoe_json)
        finance = data["financial"]
        cpi = finance.pop("dated", {})
        finance.update(
            base_year=self.valuation_date.year, dated={**cpi, **self._dates()}
        )
        case = _parse_sections(data, None)
        stub_fraction(
            financial_period(case.plant.start_year, self.year_end),
            self.first_operating_date,
        )
        return case


def _fields(
    data: object, label: str, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object.")
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(
            f"Invalid {label} fields "
            f"(missing: {sorted(missing)}, extra: {sorted(extra)})."
        )
    return data


def _choice(value: object, label: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{label} must be one of {', '.join(choices)}.")
    return value


def _financing(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError("financing_currencies must be an array.")
    currencies = tuple(
        _choice(item, "financing currency", _CURRENCIES) for item in value
    )
    if len(set(currencies)) != len(currencies):
        raise ValueError("financing_currencies must be unique.")
    return currencies


def _annual_snapshot(value: object) -> str:
    data = _fields(value, "annual_lcoe", ("plant", "scenario", "financial"))
    finance = data["financial"]
    if not isinstance(finance, dict):
        raise ValueError("annual_lcoe.financial must be an object.")
    conflicting = {
        "base_year",
        "reporting_price_base_year",
        "inflation_rate",
    } & finance.keys()
    if conflicting:
        raise ValueError(
            f"Unsupported annual_lcoe.financial fields: {sorted(conflicting)}."
        )
    if "dated" in finance:
        _fields(
            finance["dated"],
            "annual_lcoe.financial.dated",
            (),
            ("inflation_actuals", "inflation_forecast"),
        )
    return json.dumps(data, allow_nan=False, sort_keys=True)


def _version_one(data: object) -> ProjectCase:
    root = _fields(
        data,
        "project",
        (
            "schema_version",
            "entity",
            "reporting_currency",
            "financing_currencies",
            "units",
            "dates",
        ),
        ("annual_lcoe",),
    )
    entity = _fields(
        root["entity"], "entity", ("id", "jurisdiction", "functional_currency")
    )
    entity_id = entity["id"]
    if not isinstance(entity_id, str) or not entity_id.strip():
        raise ValueError("entity.id must be a nonempty string.")
    if root["units"] != _UNITS:
        raise ValueError("units must declare the exact version 1 unit conventions.")
    dates = _fields(root["dates"], "dates", _DATE_KEYS)
    valuation = exact_date(dates["valuation_date"], "valuation_date")
    first_operation = exact_date(dates["first_operating_date"], "first_operating_date")
    month(dates["reporting_price_date"])
    financial_period(valuation.year, dates["year_end"])

    project = ProjectCase(
        entity_id=entity_id,
        jurisdiction=_choice(
            entity["jurisdiction"], "entity.jurisdiction", ("GB", "IE")
        ),
        functional_currency=_choice(
            entity["functional_currency"], "functional currency", _CURRENCIES
        ),
        reporting_currency=_choice(
            root["reporting_currency"], "reporting currency", _CURRENCIES
        ),
        financing_currencies=_financing(root["financing_currencies"]),
        valuation_date=valuation,
        first_operating_date=first_operation,
        reporting_price_date=dates["reporting_price_date"],
        year_end=dates["year_end"],
        _annual_lcoe_json=_annual_snapshot(root["annual_lcoe"])
        if "annual_lcoe" in root
        else None,
    )
    if "annual_lcoe" in root:
        project.to_case()
    return project


def load_project(path: str | Path) -> ProjectCase:
    """Load a UTF-8 versioned project file, rejecting duplicate keys.

    A missing or unsupported schema version, unknown fields, malformed input,
    or an invalid annual LCOE block raises :class:`ValueError` with the path.
    Legacy JSON uses :func:`lconrg.load_case` and :func:`lconrg.parse_case`.
    """
    path = Path(path)
    try:
        data = load_json_without_duplicates(path.read_text(encoding="utf-8"))
        version = data.get("schema_version") if isinstance(data, dict) else None
        if type(version) is not int or version != ProjectCase.schema_version:
            raise ValueError("Expected a supported integer schema_version (1).")
        return _version_one(data)
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
