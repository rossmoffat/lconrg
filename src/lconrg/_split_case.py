"""Compose versioned single-case declarations before portfolio resolution."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import partial
from os.path import normpath
from pathlib import Path

from .case import load_json_without_duplicates
from .dated import exact_date
from .scenario import PRICE_FIELDS, FinancialAssumptions, PlantSpec, Scenario
from .shared_costs import SharedAnnualCosts

_FORMAT = "lconrg.split-case"
_BASIS_MAPS = {
    "price_basis_overrides",
    "price_base_year_overrides",
    "price_base_date_overrides",
}
_DATED_FIELDS = {
    "valuation_date",
    "reporting_price_date",
    "year_end",
    "inflation_actuals",
    "inflation_forecast",
}
_RECEIPT_TERMS = {
    "kind",
    "contracted_mw",
    "eligibility_factor",
    "paid_year_fraction",
    "billed_kw",
    "indexation",
    "settlement_dates",
}
_CALCULATED_CAPACITY = {"contracted_mw", "eligibility_factor", "paid_year_fraction"}
_DCF_FIELDS = {
    "currency",
    "base_year",
    "discount_rate",
    "cash_flow_basis",
    "discount_rate_basis",
}


@dataclass(frozen=True)
class _SplitCase:
    path: Path
    name: str
    member: dict
    markets: dict[str, str]
    origins: dict[str, str]
    revenue_bindings: dict[str, str]


def _is_split(data: object) -> bool:
    return isinstance(data, dict) and data.get("format") == _FORMAT


def _section(raw: object, field: str, required: set[str], optional: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{field}: expected an object.")
    if unknown := raw.keys() - required - optional:
        raise ValueError(f"{field}: unexpected fields {', '.join(sorted(unknown))}.")
    if missing := required - raw.keys():
        raise ValueError(f"{field}: missing fields {', '.join(sorted(missing))}.")
    return raw


def _document(
    raw: object,
    path: Path,
    kind: str,
    required: set[str],
    optional: set[str],
    *,
    version: int = 1,
) -> dict:
    data = _section(raw, str(path), required | {"format", "schema_version"}, optional)
    if data["format"] != kind:
        raise ValueError(f"{path}: format must be {kind!r}.")
    if type(data["schema_version"]) is not int or data["schema_version"] != version:
        raise ValueError(
            f"{path}: unsupported schema_version {data['schema_version']!r}."
        )
    return data


def _identifier(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or value != value.strip()
        or value.startswith(("=", "+", "-", "@"))
    ):
        raise ValueError(f"{field}: invalid identifier {value!r}.")
    return value


def _reference(value: object, owner: Path, field: str) -> Path:
    if (
        not isinstance(value, str)
        or not value.strip()
        or "\x00" in value
        or "://" in value
    ):
        raise ValueError(f"{owner}: {field} must be a nonempty local path.")
    return owner.parent / value


def _source_ref(source: Path, root: Path) -> str:
    return str(source) if source.is_absolute() else str(source.relative_to(root))


def _data_fields(
    cls: type[PlantSpec | Scenario | FinancialAssumptions | SharedAnnualCosts],
) -> set[str]:
    return {field.name for field in fields(cls)}


def _compose_split(
    path: Path,
    raw: object,
    read: Callable[[Path], str],
    *,
    review_dates: tuple[Path, dict] | None = None,
    include_receipts: bool = True,
    review_markets: bool = False,
) -> _SplitCase:
    manifest = _document(
        raw,
        path,
        _FORMAT,
        {"case", "plant_file", "scenario_file", "finance_file"},
        {"receipt_files"},
    )
    name = _identifier(manifest["case"], f"{path}: case")
    origins: dict[str, str] = {}
    document = partial(_component, path, read)
    plant, plant_path = document(
        manifest["plant_file"], "plant_file", "plant", {"plant"}, set()
    )
    physical = _plant_fields(plant, plant_path)
    origins["plant"] = str(plant_path)
    _origin(origins, "plant", physical, plant_path)
    operating, scenario_path = document(
        manifest["scenario_file"],
        "scenario_file",
        "scenario",
        {"scenario"},
        {"market", "markets", "revenue_sources", "first_operating_date"},
    )
    if review_markets:
        scenario_fields = operating["scenario"]
        if isinstance(scenario_fields, dict) and "market_data_csv" in scenario_fields:
            raise ValueError(
                f"{scenario_path}: scenario.market_data_csv conflicts with review "
                "market bindings. Move the CSV into markets.<name>.files."
            )
    scenario, markets, revenue = _scenario_fields(
        operating,
        scenario_path,
        path.parent,
        origins,
        include_receipts=include_receipts,
    )
    finance, finance_path = document(
        manifest["finance_file"],
        "finance_file",
        "finance",
        {"financial"},
        {"dcf", "shared_annual_costs", "receipt_price_base_year"},
    )
    financial = _finance_fields(finance, finance_path, origins)
    dated_source = finance_path
    if review_dates is not None:
        dated_source, dated = review_dates
        financial["dated"] = dated
        financial["base_year"] = exact_date(
            dated["valuation_date"], "valuation_date"
        ).year
        for key in ("inflation_rate", "reporting_price_base_year"):
            financial.pop(key, None)
            origins.pop(f"financial.{key}", None)
        origins["financial.dated"] = origins["financial.base_year"] = str(dated_source)
    _apply_operating_date(financial, dated_source, operating, scenario_path, origins)
    member: dict = {"plant": physical, "scenario": scenario, "financial": financial}
    if markets:
        member["market"] = operating["market"]
    definitions = {}
    if include_receipts:
        definitions = _receipt_definitions(
            manifest.get("receipt_files", {}), path, read, origins
        )
        _validate_revenue_bindings(revenue, definitions, path, scenario_path)
    else:
        finance = {k: v for k, v in finance.items() if k != "receipt_price_base_year"}
    _attach_dcf(finance, finance_path, member, definitions, revenue, origins)
    return _SplitCase(path, name, member, markets, origins, revenue)


def _origin(origins: dict[str, str], prefix: str, data: Mapping, source: Path) -> None:
    for field in data:
        origins[f"{prefix}.{field}"] = str(source)


def _component(
    owner: Path,
    read: Callable[[Path], str],
    value: object,
    reference_field: str,
    kind: str,
    required: set[str],
    optional: set[str],
) -> tuple[dict, Path]:
    source = _reference(value, owner, reference_field)
    if normpath(source) == normpath(owner):
        raise ValueError(f"{owner}: {reference_field} forms a reference cycle.")
    try:
        data = _document(
            load_json_without_duplicates(read(source)),
            source,
            f"lconrg.{kind}",
            required,
            optional,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"{owner}: {reference_field} -> {source}: {exc}") from exc
    return data, source


def _plant_fields(plant: dict, plant_path: Path) -> dict:
    plant_required = {
        "capacity_mw",
        "efficiency",
        "start_year",
        "lifetime_years",
        "price_basis",
        "discount_rate",
        "discount_rate_basis",
    }
    physical = _section(
        plant["plant"], f"{plant_path}: plant", plant_required, _data_fields(PlantSpec)
    )
    if physical["discount_rate"] is None:
        raise ValueError(f"{plant_path}: plant.discount_rate must declare a value.")
    for field in ("discount_rate_basis", "price_basis"):
        if physical[field] not in ("real", "nominal"):
            raise ValueError(f"{plant_path}: plant.{field} must be real or nominal.")

    return physical


def _scenario_fields(
    operating: dict,
    scenario_path: Path,
    root: Path,
    origins: dict[str, str],
    *,
    include_receipts: bool,
) -> tuple[dict, dict[str, str], dict[str, str]]:
    scenario = _section(
        operating["scenario"],
        f"{scenario_path}: scenario",
        {"load_factor"},
        _data_fields(Scenario),
    )
    origins["scenario"] = str(scenario_path)
    _origin(origins, "scenario", scenario, scenario_path)
    market_refs = _bindings(operating, "markets", scenario_path, root)
    markets = {}
    if "market" in operating:
        market = _identifier(operating["market"], f"{scenario_path}: market")
        if market not in market_refs:
            raise ValueError(
                f"{scenario_path}: market references unknown ID {market!r}."
            )
        # Keep named alternatives available to the existing sparse overlay.
        markets = market_refs
        _origin(origins, "markets", markets, scenario_path)
        origins["market"] = str(scenario_path)
    elif market_refs:
        raise ValueError(f"{scenario_path}: market must select one of markets.")
    revenue = (
        _bindings(operating, "revenue_sources", scenario_path, root)
        if include_receipts
        else {}
    )
    _origin(origins, "revenue_sources", revenue, scenario_path)

    return scenario, markets, revenue


def _finance_fields(finance: dict, finance_path: Path, origins: dict[str, str]) -> dict:
    financial = _section(
        finance["financial"],
        f"{finance_path}: financial",
        {"base_year"},
        _data_fields(FinancialAssumptions),
    ).copy()
    origins["financial"] = str(finance_path)
    _origin(origins, "financial", financial, finance_path)
    if (
        financial.get("dated") is None
        and financial.get("reporting_price_base_year") is None
    ):
        raise ValueError(
            f"{finance_path}: financial requires dated or reporting_price_base_year."
        )
    return financial


def _check_split_financial_ownership(financial: dict, finance_source: str) -> None:
    if "price_base_year" in financial:
        raise ValueError(
            f"{finance_source}: financial.price_base_year is ambiguous "
            "in a split case. "
            "Declare original plant bases with the plant and use per-field "
            "price_base_year_overrides for operating prices."
        )
    common_hurdle = financial.get("use_common_discount_rate", False)
    if type(common_hurdle) is not bool:
        raise ValueError(
            f"{finance_source}: financial.use_common_discount_rate must be boolean."
        )
    rate_fields = {"discount_rate", "discount_rate_basis"}
    if financial.keys() & rate_fields != (rate_fields if common_hurdle else set()):
        raise ValueError(
            f"{finance_source}: financial.discount_rate and discount_rate_basis "
            "must be supplied together with use_common_discount_rate enabled."
        )
    for field in sorted(_BASIS_MAPS & financial.keys()):
        _section(
            financial[field],
            f"{finance_source}: financial.{field}",
            set(),
            set(PRICE_FIELDS),
        )


def _apply_operating_date(
    financial: dict,
    finance_path: Path,
    operating: dict,
    scenario_path: Path,
    origins: dict[str, str],
) -> None:
    if "dated" in financial:
        dated = _section(
            financial["dated"], f"{finance_path}: financial.dated", _DATED_FIELDS, set()
        ).copy()
        actuals = _section(
            dated["inflation_actuals"],
            f"{finance_path}: financial.dated.inflation_actuals",
            {"source", "vintage", "months"},
            set(),
        )
        if not isinstance(actuals["months"], dict) or not actuals["months"]:
            raise ValueError(
                f"{finance_path}: financial.dated.inflation_actuals.months "
                "must contain pinned monthly values."
            )
        if dated["inflation_forecast"] is None or dated["inflation_forecast"] == {}:
            raise ValueError(
                f"{finance_path}: financial.dated.inflation_forecast must be pinned."
            )
        _origin(origins, "financial.dated", dated, finance_path)
        if "first_operating_date" in operating:
            dated["first_operating_date"] = operating["first_operating_date"]
            origins["financial.dated.first_operating_date"] = str(scenario_path)
        financial["dated"] = dated
    elif "first_operating_date" in operating:
        raise ValueError(
            f"{scenario_path}: first_operating_date requires "
            f"{finance_path}: financial.dated."
        )


def _receipt_definitions(
    receipt_files: object,
    path: Path,
    read: Callable[[Path], str],
    origins: dict[str, str],
) -> dict:
    if not isinstance(receipt_files, dict):
        raise ValueError(f"{path}: receipt_files must be an object.")
    definitions = {}
    for key, reference in receipt_files.items():
        label = f"receipt_files.{key}"
        _identifier(key, f"{path}: {label}")
        receipt, receipt_path = _component(
            path, read, reference, label, "receipt", {"id", "terms"}, set()
        )
        if receipt["id"] != key:
            raise ValueError(
                f"{receipt_path}: id {receipt['id']!r} does not match {path}: {label}."
            )
        terms = _section(
            receipt["terms"], f"{receipt_path}: terms", {"kind"}, _RECEIPT_TERMS
        )
        _validate_receipt_terms(terms, receipt_path)
        definitions[key] = terms
        _origin(origins, f"annual_receipts.streams.{key}", terms, receipt_path)
    return definitions


def _validate_receipt_terms(terms: dict, receipt_path: Path) -> None:
    if terms["kind"] not in (
        "energy",
        "capacity",
        "ancillary",
        "other",
        "market_profit",
    ):
        raise ValueError(f"{receipt_path}: terms.kind is unknown: {terms['kind']!r}.")
    if terms["kind"] != "capacity" and terms.keys() - {"kind"}:
        raise ValueError(
            f"{receipt_path}: capacity terms require terms.kind 'capacity'."
        )
    calculated = terms.keys() & _CALCULATED_CAPACITY
    if calculated and "billed_kw" in terms:
        raise ValueError(
            f"{receipt_path}: terms.billed_kw conflicts with "
            f"{', '.join(sorted(calculated))}."
        )
    if calculated and (missing := _CALCULATED_CAPACITY - calculated):
        raise ValueError(
            f"{receipt_path}: terms requires all calculated capacity fields "
            f"(missing {', '.join(sorted(missing))})."
        )


def _validate_revenue_bindings(
    revenue: dict[str, str], definitions: dict, path: Path, scenario_path: Path
) -> None:
    if extra := revenue.keys() - definitions.keys():
        raise ValueError(
            f"{scenario_path}: revenue_sources has unknown receipt IDs "
            f"{', '.join(sorted(extra))}."
        )
    if missing := definitions.keys() - revenue.keys():
        raise ValueError(
            f"{scenario_path}: revenue_sources must bind "
            f"{', '.join(sorted(missing))} from {path}: receipt_files."
        )


def _attach_dcf(
    finance: dict,
    finance_path: Path,
    member: dict,
    definitions: dict,
    revenue: dict[str, str],
    origins: dict[str, str],
) -> None:
    if "dcf" in finance:
        dcf = _section(
            finance["dcf"],
            f"{finance_path}: dcf",
            {"currency", "cash_flow_basis"},
            _DCF_FIELDS,
        )
        member["dcf"] = dcf
        shared = _section(
            finance.get("shared_annual_costs", {}),
            f"{finance_path}: shared_annual_costs",
            set(),
            _data_fields(SharedAnnualCosts) - {"development_cost_gbp"},
        )
        member["shared_annual_costs"] = shared
        _origin(origins, "dcf", dcf, finance_path)
        _origin(origins, "shared_annual_costs", shared, finance_path)
        if definitions:
            receipt_block = {
                "schema_version": 1,
                "currency": dcf["currency"],
                "cash_flow_basis": dcf["cash_flow_basis"],
                "streams": definitions,
            }
            if "receipt_price_base_year" in finance:
                receipt_block["price_base_year"] = finance["receipt_price_base_year"]
                origins["annual_receipts.price_base_year"] = str(finance_path)
            member["annual_receipts"] = receipt_block
            member["revenue_data_csv"] = list(dict.fromkeys(revenue.values()))
    elif (
        definitions
        or {"shared_annual_costs", "receipt_price_base_year"} & finance.keys()
    ):
        raise ValueError(
            f"{finance_path}: dcf is required with shared costs or named receipts."
        )
    if not definitions and "receipt_price_base_year" in finance:
        raise ValueError(
            f"{finance_path}: receipt_price_base_year requires "
            "receipt_files on the split manifest."
        )


def _bindings(data: dict, field: str, owner: Path, root: Path) -> dict[str, str]:
    values = data.get(field, {})
    if not isinstance(values, dict):
        raise ValueError(f"{owner}: {field} must be an object.")
    return {
        _identifier(key, f"{owner}: {field}"): _source_ref(
            _reference(value, owner, f"{field}.{key}"), root
        )
        for key, value in values.items()
    }
