"""Resolve named portfolio inputs and run each through the single-case engine."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import Literal

import pandas as pd

from ._ledger import _cost_columns, _value_dated_ledger
from ._pricing import ResolvedPricing, _effective_rate, resolve_pricing
from ._receipts import (
    _bind_revenue_schedules,
    _describe_receipts,
    _net_market_costs,
    _ReceiptStream,
    _settled_receipts,
    _streams,
    _total_receipts,
)
from ._split_case import (
    _check_split_financial_ownership,
    _compose_split,
    _is_split,
    _SplitCase,
)
from .case import Case, _parse_sections, _year_keys, load_json_without_duplicates
from .dated import InflationAuditRow, Timeline
from .dcf import _DCF_COSTS, DCFProject, DCFResult, _calculate_dcf
from .market import MarketProfile, _market_from_bytes
from .reporting import FinanceDescription, describe_finance
from .revenue_inputs import RevenueSchedule, _revenue_from_bytes
from .scenario import (
    FinancialAssumptions,
    LCOEResult,
    PlantSpec,
    _summarize_lcoe,
    _value_lcoe,
    _ZeroGenerationError,
    calculate_lcoe,
)
from .shared_costs import (
    SharedAnnualCosts,
    _DatedSharedCosts,
    _dcf_cost_ledger,
    _resolve_dated_shared_costs,
    _resolve_shared_costs,
)


@dataclass(frozen=True)
class PortfolioEntry:
    """Resolved inputs for one named portfolio case.

    Use a plant ``case`` for LCOE, a ``dcf_project`` for annual project value,
    or both. A DCF-only entry omits the plant case and needs
    ``calculate_portfolio(..., include_dcf=True)``.

    Parameters
    ----------
    case : Case or None, optional
        Plant, operating scenario and finance settings used to calculate LCOE.
    case_file : str or None, optional
        Source label for a loaded case file. For Python construction, pass
        the resolved ``case``; this attribute is not a file-loading instruction.
    market : str or None, optional
        Name of a selected market input, for provenance.
    market_profile : MarketProfile or None, optional
        Market profile retained from loading, for provenance. For Python
        construction, pass market prices through the resolved case.
    financial_sources, scenario_sources : mapping or None, optional
        Source labels for applied financial and scenario settings.
    dcf_project : DCFProject or None, optional
        Annual project assumptions and receipts. If sharing costs, leave
        its independent cost schedules empty.
    dcf_discount_rate_source : str or None, optional
        Label identifying where the explicit DCF hurdle came from.
    shared_annual_costs : SharedAnnualCosts or None, optional
        Opt in to resolve one annual cost schedule for LCOE and DCF. This
        requires both a plant case and a DCF project.
    annual_receipts : mapping or None, optional
        Receipt definitions on the DCF basis. Supply stream kinds and
        capacity terms here. Leave value fields out for names supplied in
        revenue_schedules.
    revenue_schedules : tuple of RevenueSchedule, optional
        Source-basis inputs keyed to named receipt definitions. Use one
        schedule per stream. Empty by default. The GBP market_profit stream
        requires shared plant costs and covers every operating period.

    field_origins : mapping or None, optional
        Declaring files for fields resolved from a versioned split case.

    Notes
    -----
    Revenue schedules convert at valuation time and only affect project DCF.
    Supply either inline values or a revenue schedule for each named stream.
    Market profit replaces gross energy receipts and the covered fuel and
    carbon emissions cost lines in DCF. LCOE still uses both cost lines.
    """

    case: Case | None = None
    case_file: str | None = None
    market: str | None = None
    market_profile: MarketProfile | None = None
    financial_sources: Mapping[str, str] | None = None
    scenario_sources: Mapping[str, str] | None = None
    dcf_project: DCFProject | None = None
    dcf_discount_rate_source: str | None = None
    shared_annual_costs: SharedAnnualCosts | None = None
    annual_receipts: Mapping | None = None
    revenue_schedules: tuple[RevenueSchedule, ...] = ()
    field_origins: Mapping[str, str] | None = None


@dataclass(frozen=True)
class PortfolioResult:
    """The results and input provenance for one named case.

    Attributes
    ----------
    entry : PortfolioEntry
        Resolved input settings and source labels. In shared-cost mode,
        ``entry.dcf_project`` keeps the original DCF inputs; its cost
        schedules do not contain the calculated plant costs.
    result : LCOEResult or None
        LCOE and its annual ledger. None means LCOE was not requested or was
        unavailable. An actual calculated zero remains a numeric result.
    finance : FinanceDescription or None
        Effective LCOE discount rate and price-basis details, if LCOE was
        calculated.
    dcf : DCFResult or None
        Annual project cash flows and NPV, if DCF was calculated. In
        shared-cost mode, its ledger includes the resolved costs used to
        value the project.
    annual_project_costs : pandas.DataFrame or None
        Undiscounted GBP costs and net MWh by year for a shared-cost case.
        This is an input-cost breakdown; do not add it to the DCF totals.
    normalized_project_costs : pandas.DataFrame or None
        Undiscounted nominal GBP costs and net MWh in a dated shared-cost
        case, with the exact payment date recorded as a date ordinal.
    shared_cost_inflation_audit : tuple of InflationAuditRow
        Requested CPI provenance for dated shared costs, including when
        there is no LCOE because generation is zero.
    receipts : dict or None
        When source-basis revenue schedules were valued, the named receipt
        audit with cash amounts, source conventions and applied multipliers.
    lcoe_status : {"calculated", "not_requested", "unavailable"}
        Distinguishes numeric LCOE, absence of a plant request, and a
        plant case with no LCOE result in the combined DCF workflow.
    """

    entry: PortfolioEntry
    result: LCOEResult | None
    finance: FinanceDescription | None
    dcf: DCFResult | None = None
    annual_project_costs: pd.DataFrame | None = None
    normalized_project_costs: pd.DataFrame | None = None
    shared_cost_inflation_audit: tuple[InflationAuditRow, ...] = ()
    receipts: dict[str, dict] | None = None

    @property
    def lcoe_status(self) -> Literal["calculated", "not_requested", "unavailable"]:
        """Describe whether the member has a numeric LCOE result."""
        if self.result is not None:
            return "calculated"
        return "not_requested" if self.entry.case is None else "unavailable"

    @property
    def hurdle_source(self) -> str | None:
        """Identify the layer that supplied the applied discount rate."""
        if self.finance is None:
            return None
        if self.finance.rate_source == "plant":
            return "plant"
        return (self.entry.financial_sources or {}).get("discount_rate", "financial")

    @property
    def dcf_discount_rate_source(self) -> str | None:
        """Identify the discount-rate source for a basis-checked project."""
        return _dcf_hurdle_source(self.entry) if self.dcf is not None else None


def _dcf_hurdle_source(entry: PortfolioEntry) -> str | None:
    project = entry.dcf_project
    if project is None or project.cash_flow_basis is None:
        return None
    source = entry.dcf_discount_rate_source
    case = entry.case
    if source is not None and source != "dcf" and case is not None:
        finance = _effective_rate(case.plant, case.financial)
        if (
            project.discount_rate == finance.discount_rate
            and project.discount_rate_basis == finance.discount_rate_basis
        ):
            return source
    return "dcf"


def _object(value: object, name: str, allowed: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object.")
    if allowed is not None and (unknown := value.keys() - allowed):
        raise ValueError(f"Unknown {name} fields: {', '.join(sorted(unknown))}.")
    return value


def _name(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.isprintable()
        or not value.strip()
        or value != value.strip()
        or value.startswith(("=", "+", "-", "@"))
    ):
        raise ValueError(f"Invalid portfolio identifier: {value!r}.")
    return value


def _path(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty local file path.")
    return value


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read(path: Path, read_text: Callable[[Path], str]) -> dict:
    try:
        return _object(load_json_without_duplicates(read_text(path)), str(path))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _base_case(
    entry: dict,
    root: Path,
    read_text: Callable[[Path], str],
    plant_overrides: dict | None = None,
) -> tuple[dict, Path | None]:
    if "case_file" not in entry:
        return {}, None
    if "plant" in entry:
        raise ValueError("Choose either plant or case_file.")
    path = root / _path(entry["case_file"])
    base = _read(path, read_text)
    if set(base) != {"plant", "scenario", "financial"}:
        raise ValueError(f"{path}: expected plant, scenario and financial sections.")
    if plant_overrides is not None:
        base["plant"] = {**_object(base["plant"], "plant"), **plant_overrides}
    return base, path


def _resolve(
    raw: object,
    root: Path,
    shared: dict,
    markets: dict,
    curves: dict[Path, bytes],
    read: Callable[[Path], bytes],
    read_text: Callable[[Path], str],
    *,
    case_file_plant_overrides: dict | None = None,
    split: _SplitCase | None = None,
    edits: list[dict] | None = None,
) -> PortfolioEntry:
    if split is not None:
        _validate_split_member(raw, shared, split, edits or [])
        read = partial(_read_split_csv, read, split, root, markets)
    try:
        entry = _resolve_member(
            raw,
            root,
            shared,
            markets,
            curves,
            read,
            read_text,
            case_file_plant_overrides=case_file_plant_overrides,
            strict_market=split is not None,
        )
        if split is not None:
            return _split_provenance(entry, split, root, edits or [])
        return entry
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        if split is None:
            raise
        related = ", ".join(
            f"{section}: {split.origins[section]}"
            for section in ("plant", "scenario", "financial")
        )
        raise ValueError(f"{exc} (declared in {related})") from exc


def _validate_split_member(
    raw: object, shared: dict, split: _SplitCase, edits: list[dict]
) -> None:
    member = _object(raw, "split member")
    finance_sources = dict.fromkeys(
        edit["source"] for edit in edits or () if edit["field"].startswith("financial.")
    )
    finance_sources.setdefault(split.origins["financial"])
    _check_split_financial_ownership(
        {**shared, **_object(member.get("financial"), "financial")},
        ", ".join(finance_sources),
    )
    plant = _object(member["plant"], "plant")
    plant_source = next(
        (
            edit["source"]
            for edit in edits
            if edit["field"].startswith("plant.variable_opex")
        ),
        split.origins["plant"],
    )
    hourly = "variable_opex_gbp_per_hour"
    per_mwh = "variable_opex_gbp_per_mwh"
    if hourly in plant and plant.get(per_mwh) is not None:
        raise ValueError(
            f"{plant_source}: plant.{hourly} conflicts with plant.{per_mwh}."
        )
    for field in (
        "price_basis_overrides",
        "price_base_year_overrides",
        "price_base_date_overrides",
    ):
        mapping = _object(plant.get(field, {}), f"{plant_source}: plant.{field}")
        if {hourly, per_mwh} <= mapping.keys():
            raise ValueError(
                f"{plant_source}: plant.{field} must use one variable O&M unit."
            )


def _read_split_csv(
    read: Callable[[Path], bytes],
    split: _SplitCase,
    root: Path,
    markets: dict,
    path: Path,
) -> bytes:
    try:
        return read(path)
    except (OSError, ValueError) as exc:
        bindings = [
            f"revenue_sources.{name}"
            for name, reference in split.revenue_bindings.items()
            if root / reference == path
        ]
        bindings.extend(
            f"markets.{name}"
            for name, reference in markets.items()
            if root / reference == path
        )
        raise ValueError(
            f"{', '.join(bindings) or 'market CSV'} -> {path}: {exc}"
        ) from exc


def _resolve_member(
    raw: object,
    root: Path,
    shared: dict,
    markets: dict,
    curves: dict[Path, bytes],
    read: Callable[[Path], bytes],
    read_text: Callable[[Path], str],
    *,
    case_file_plant_overrides: dict | None = None,
    strict_market: bool = False,
) -> PortfolioEntry:
    entry = _object(
        raw,
        "case",
        {
            "plant",
            "case_file",
            "scenario",
            "financial",
            "market",
            "dcf",
            "shared_annual_costs",
            "annual_receipts",
            "revenue_data_csv",
        },
    )
    receipts = _receipt_block(entry)
    schedules = _load_revenue_inputs(entry, root, curves, read, receipts)
    if "plant" not in entry and "case_file" not in entry:
        return _resolve_dcf_only(entry, receipts, schedules)

    base, path = _base_case(entry, root, read_text, case_file_plant_overrides)
    source = str(path) if path else None
    scenario, scenario_sources, market, market_root = _market_inputs(
        entry, base, path, root, markets
    )

    financial = {}
    financial_sources = {}
    for label, assumptions in (
        ("case_file", base.get("financial", {})),
        ("shared", shared),
        ("case", entry.get("financial", {})),
    ):
        financial.update(deepcopy(_object(assumptions, "financial")))
        financial_sources.update(dict.fromkeys(assumptions, label))

    profile = None
    plant_inputs = entry.get("plant", base.get("plant"))
    cost_inputs = (
        _resolve_shared_inputs(entry, _object(plant_inputs, "plant"), financial)
        if "shared_annual_costs" in entry
        else None
    )

    def read_market(reference: str, plant: PlantSpec) -> MarketProfile:
        nonlocal profile
        csv_path = market_root / reference
        if csv_path not in curves:
            curves[csv_path] = read(csv_path)
        profile = _market_from_bytes(curves[csv_path], csv_path, plant)
        if cost_inputs is not None or strict_market:
            _validate_shared_market(profile, financial)
        scenario_sources.pop("market_data_csv", None)
        scenario_sources.update(dict.fromkeys(profile.prices, "market"))
        return profile

    case = _parse_sections(
        {
            "plant": plant_inputs,
            "scenario": scenario,
            "financial": financial,
        },
        read_market,
    )
    project, rate_source = (
        _resolve_dcf(
            entry["dcf"],
            case,
            financial_sources,
            dated_shared=cost_inputs is not None
            and cost_inputs.dcf_valuation_date is not None,
        )
        if "dcf" in entry
        else (None, None)
    )
    return PortfolioEntry(
        case,
        source,
        market,
        profile,
        financial_sources,
        scenario_sources,
        project,
        rate_source,
        cost_inputs,
        receipts,
        schedules,
    )


def _market_inputs(
    entry: dict,
    base: dict,
    path: Path | None,
    root: Path,
    markets: dict,
) -> tuple[dict, dict, str | None, Path]:
    market_root = path.parent if path else root
    original = _object(base.get("scenario", {}), "scenario")
    overrides = _object(entry.get("scenario", {}), "scenario")
    scenario = {**original, **overrides}
    scenario_sources = {
        **dict.fromkeys(original, "case_file"),
        **dict.fromkeys(overrides, "case"),
    }
    if "market_data_csv" in overrides:
        market_root = root
    market = None
    if "market" in entry:
        market = _name(entry["market"])
        if market not in markets:
            raise ValueError(f"Unknown market {market!r}.")
        if "market_data_csv" in scenario:
            raise ValueError("Choose either market or scenario.market_data_csv.")
        scenario["market_data_csv"] = markets[market]
        market_root = root

    return scenario, scenario_sources, market, market_root


def _split_provenance(
    entry: PortfolioEntry, split: _SplitCase, root: Path, edits: list[dict]
) -> PortfolioEntry:
    _check_split_revenue_sources(entry.revenue_schedules, split, root)
    origins = split.origins.copy()
    for edit in edits:
        field = edit["field"].removeprefix("case.")
        origins = {
            key: value
            for key, value in origins.items()
            if key != field and not key.startswith(field + ".")
        }
        origins[field] = edit["source"]
    if entry.market_profile is not None:
        for name in entry.market_profile.prices:
            origins[f"scenario.{name}"] = entry.market_profile.source_name
            origins[f"financial.price_basis_overrides.{name}"] = (
                entry.market_profile.source_name
            )
    for schedule in entry.revenue_schedules:
        origins[f"receipts.{schedule.stream}.values"] = schedule.source
    origins.setdefault("financial.discount_rate", origins["plant.discount_rate"])
    if entry.case is not None and entry.case.financial.use_common_discount_rate:
        origins["financial.effective_hurdle"] = origins["financial.discount_rate"]
    else:
        origins["financial.effective_hurdle"] = origins["plant.discount_rate"]
    return replace(entry, case_file=str(split.path), field_origins=origins)


def _check_split_revenue_sources(
    schedules: tuple[RevenueSchedule, ...], split: _SplitCase, root: Path
) -> None:
    supplied = {schedule.stream: schedule.source for schedule in schedules}
    for name, reference in split.revenue_bindings.items():
        expected = str(root / reference)
        if supplied.get(name) != expected:
            declarer = split.origins[f"revenue_sources.{name}"]
            raise ValueError(
                f"{declarer}: revenue_sources.{name} binds {expected}, "
                f"but the CSV source for {name!r} is {supplied.get(name)!r}."
            )


def _load_revenue_inputs(
    entry: dict,
    root: Path,
    files: dict[Path, bytes],
    read: Callable[[Path], bytes],
    receipts: dict | None,
) -> tuple[RevenueSchedule, ...]:
    if "revenue_data_csv" not in entry:
        return ()
    if receipts is None:
        raise ValueError(
            "revenue_data_csv requires annual_receipts stream definitions."
        )
    raw = entry["revenue_data_csv"]
    references = raw if isinstance(raw, list) else [raw]
    if not references:
        raise ValueError("revenue_data_csv must declare at least one path.")
    schedules: list[RevenueSchedule] = []
    for reference in references:
        path = root / _path(reference)
        if path not in files:
            files[path] = read(path)
        schedules.extend(_revenue_from_bytes(files[path], str(path)))
    resolved = tuple(schedules)
    _bind_revenue_schedules(receipts.get("streams"), resolved)
    return resolved


def _resolve_dcf_only(
    entry: dict, receipts: dict | None, schedules: tuple[RevenueSchedule, ...]
) -> PortfolioEntry:
    if "dcf" not in entry:
        raise ValueError("Expected plant or case_file, or a DCF-only member.")
    if entry.keys() - {"dcf", "annual_receipts", "revenue_data_csv"}:
        raise ValueError(
            "A DCF-only member accepts only the dcf section and named receipts."
        )
    project, rate_source = _resolve_dcf(entry["dcf"], None, {})
    return PortfolioEntry(
        dcf_project=project,
        dcf_discount_rate_source=rate_source,
        annual_receipts=receipts,
        revenue_schedules=schedules,
    )


def _receipt_block(entry: dict) -> dict | None:
    if "annual_receipts" not in entry:
        return None
    if "dcf" not in entry:
        raise ValueError("annual_receipts requires a dcf section.")
    if "revenue" in entry["dcf"]:
        raise ValueError("annual_receipts conflicts with aggregate dcf.revenue.")
    return _object(entry["annual_receipts"], "annual_receipts")


def _resolve_shared_inputs(
    entry: dict, plant: dict, financial: dict
) -> SharedAnnualCosts:
    if "dcf" not in entry:
        raise ValueError("Shared annual costs require a dcf section.")
    dcf = _object(entry["dcf"], "dcf")
    if overlap := dcf.keys() & _DCF_COSTS.keys():
        fields_in_conflict = ", ".join(sorted(overlap))
        raise ValueError(
            f"DCF inputs conflict with shared annual costs: {fields_in_conflict}."
        )
    if (
        plant.get("variable_opex_gbp_per_mwh") is not None
        and "variable_opex_gbp_per_hour" in plant
    ):
        raise ValueError("Choose one variable O&M unit with shared annual costs.")
    basis = _object(financial.get("price_basis_overrides", {}), "price_basis_overrides")
    if {"variable_opex_gbp_per_hour", "variable_opex_gbp_per_mwh"} <= basis.keys():
        raise ValueError(
            "Choose one set of variable O&M price overrides with shared costs."
        )
    data = _object(
        entry["shared_annual_costs"],
        "shared_annual_costs",
        {field.name for field in fields(SharedAnnualCosts)},
    ).copy()
    _year_keys(data, frozenset({"development_cost_gbp", "dcf_currency_per_gbp"}))
    return SharedAnnualCosts(**data)


def _validate_shared_market(profile: MarketProfile, financial: dict) -> None:
    """Reject conflicting case overrides before applying a market's metadata."""
    for key, expected in (
        ("price_basis_overrides", profile.price_basis),
        ("price_base_year_overrides", profile.price_base_year),
        ("price_base_date_overrides", profile.price_base_date),
    ):
        overrides = _object(financial.get(key, {}), key)
        for name in profile.prices.keys() & overrides.keys():
            if overrides[name] != expected:
                raise ValueError(
                    f"{profile.source_name}: {key} for {name} conflicts with "
                    "the market."
                )


def _resolve_dcf(
    raw: object,
    case: Case | None,
    financial_sources: Mapping[str, str],
    *,
    dated_shared: bool = False,
) -> tuple[DCFProject, str | None]:
    allowed = {field.name for field in fields(DCFProject)}
    project = _object(raw, "dcf", allowed).copy()
    if "currency" not in project:
        raise ValueError("The dcf section requires a currency.")
    scalar_fields = {
        "currency",
        "base_year",
        "discount_rate",
        "cash_flow_basis",
        "discount_rate_basis",
    }
    _year_keys(project, frozenset(allowed - scalar_fields))
    defaults = {}
    plant = None
    finance = None
    if case is None:
        if not {"base_year", "discount_rate"} <= project.keys():
            raise ValueError(
                "A DCF-only member requires dcf.base_year and discount_rate."
            )
    else:
        plant = case.plant
        finance = _effective_rate(plant, case.financial)
        if finance.dated is not None and "base_year" not in project:
            raise ValueError("The dcf section requires a base_year for a dated case.")
        defaults = {
            "base_year": finance.base_year,
            "discount_rate": finance.discount_rate,
        }

    rate_source = None
    if "cash_flow_basis" in project or "discount_rate_basis" in project:
        rate_source = _resolve_dcf_basis(project, plant, finance, financial_sources)
    resolved = DCFProject(**{**defaults, **project})
    resolved._validate_basis(dated_shared=dated_shared)
    return resolved, rate_source


def _resolve_dcf_basis(
    project: dict,
    plant: PlantSpec | None,
    finance: FinancialAssumptions | None,
    financial_sources: Mapping[str, str],
) -> str:
    if project.get("cash_flow_basis") is None:
        raise ValueError("dcf.cash_flow_basis must be 'real' or 'nominal'.")
    if "discount_rate" in project:
        if project.get("discount_rate_basis") is None:
            raise ValueError(
                "A dcf.discount_rate override requires discount_rate_basis."
            )
        return "dcf"
    if "discount_rate_basis" in project:
        raise ValueError("Supply dcf.discount_rate with dcf.discount_rate_basis.")
    if plant is None or finance is None:
        raise ValueError("An inherited DCF hurdle requires a plant-backed case.")
    rate_source: str | None
    if plant.discount_rate is not None and not finance.use_common_discount_rate:
        rate_source = "plant"
    else:
        rate_source = financial_sources.get("discount_rate")
        if (
            rate_source is None
            or financial_sources.get("discount_rate_basis") != rate_source
        ):
            raise ValueError(
                "The inherited DCF hurdle requires discount_rate and "
                "discount_rate_basis from the same financial layer."
            )
    project["discount_rate_basis"] = finance.discount_rate_basis
    return rate_source


def load_portfolio(path: str | Path) -> dict[str, PortfolioEntry]:
    """Load a portfolio JSON manifest without calculating results.

    Parameters
    ----------
    path : str or pathlib.Path
        Portfolio manifest or versioned split single-asset case. A legacy
        member's revenue_data_csv accepts one path or a nonempty list of
        paths relative to this manifest. One file may
        supply several distinct named streams, each in that file's basis.
        A market_profit schedule declares a full-scope GBP margin
        for a plant-backed DCF with shared annual costs.

    Returns
    -------
    dict of str to PortfolioEntry
        Members in declaration order with resolved files and conventions.

    Raises
    ------
    ValueError
        If a manifest or referenced input is unreadable or invalid.

    Notes
    -----
    Shared financial fields replace case-file fields. Per-member fields win
    over both. Revenue CSV terms bind to annual_receipts.streams by name.
    Billing, year coverage and basis conversion are checked at valuation.

    Examples
    --------
    Load a manifest that declares revenue_data_csv and calculate combined
    results with calculate_portfolio(load_portfolio("cases.json"), include_dcf=True).
    See load_revenue_schedules for a runnable CSV example.
    """
    return _load_portfolio(Path(path), Path.read_bytes, _read_text)


def _manifest_inputs(
    path: Path, read_text: Callable[[Path], str]
) -> tuple[dict, dict, dict, _SplitCase | None]:
    raw = _read(path, read_text)
    if _is_split(raw):
        split = _compose_split(path, raw, read_text)
        return {}, split.markets, {split.name: split.member}, split
    data = _object(raw, "manifest", {"financial", "markets", "cases"})
    shared = _object(data.get("financial", {}), "financial")
    markets = {
        _name(k): _path(v)
        for k, v in _object(data.get("markets", {}), "markets").items()
    }
    cases = _object(data.get("cases"), "cases")
    if not cases:
        raise ValueError("Portfolio requires at least one case.")
    return shared, markets, cases, None


def _load_portfolio(
    path: Path, read: Callable[[Path], bytes], read_text: Callable[[Path], str]
) -> dict[str, PortfolioEntry]:
    shared, markets, cases, split = _manifest_inputs(path, read_text)
    entries = {}
    curves: dict[Path, bytes] = {}
    for name, raw in cases.items():
        try:
            _name(name)
            entries[name] = _resolve(
                raw, path.parent, shared, markets, curves, read, read_text, split=split
            )
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}, case {name!r}: {exc}") from exc
    return entries


def _split_entry(
    path: Path, raw: object, read: Callable[[Path], bytes]
) -> PortfolioEntry:
    """Resolve a single split document using the same reader as its components."""

    def read_text(source: Path) -> str:
        return read(source).decode("utf-8")

    split = _compose_split(path, raw, read_text)
    return _resolve(
        split.member, path.parent, {}, split.markets, {}, read, read_text, split=split
    )


def calculate_portfolio(
    portfolio: str | Path | Mapping[str, Case | PortfolioEntry],
    *,
    include_inflation_audit: bool = False,
    include_dcf: bool = False,
) -> dict[str, PortfolioResult]:
    """Calculate named cases with optional DCF and shared costs.

    Parameters
    ----------
    portfolio : str, pathlib.Path or mapping
        Path to a portfolio manifest or a mapping of case names to ``Case``
        or ``PortfolioEntry`` objects. If a manifest references a market file,
        preserve its relative path. The name is the key used to get a result.
    include_inflation_audit : bool, default False
        Ask dated LCOE cases to expose their inflation audit. Plant cases
        must use dated settings when this is requested.
    include_dcf : bool, default False
        Calculate each supplied project DCF beside LCOE. At least one entry
        must supply a project when True. DCF-only entries require True.

    Returns
    -------
    dict of str to PortfolioResult
        Results in input order. A DCF-only entry has no LCOE; a plant with
        zero generation can still have a DCF without an LCOE. Inspect
        ``lcoe_status`` rather than treating a missing LCOE as zero.

    Raises
    ------
    ValueError
        If an entry or its required inputs are invalid. Invalid members
        identify the case that failed.

    See Also
    --------
    load_portfolio : Load and resolve a portfolio JSON file.
    SharedAnnualCosts : Share one undiscounted cost schedule between measures.

    Examples
    --------
    Use one set of costs for both calculations. The synthetic case has
    60 net MWh, GBP 120 of capex in 2030 and GBP 12 of fixed operating
    costs in 2031. Revenue is GBP 165 in 2031. All inputs are real 2030
    GBP, discounted to 2030 at 10% real:

    >>> from lconrg import (
    ...     Case, DCFProject, FinancialAssumptions, PlantSpec, PortfolioEntry,
    ...     Scenario, SharedAnnualCosts, calculate_portfolio,
    ... )
    >>> plant = PlantSpec(
    ...     capacity_mw=1, efficiency=1, start_year=2031, lifetime_years=1,
    ...     capital_cost_gbp={2030: 120}, fixed_opex_gbp=12,
    ... )
    >>> scenario = Scenario(load_factor=1, hours_in_year=60)
    >>> finance = FinancialAssumptions(
    ...     base_year=2030, discount_rate=0.10, discount_rate_basis="real",
    ...     price_base_year=2030, reporting_price_base_year=2030,
    ... )
    >>> project = DCFProject(
    ...     currency="GBP", base_year=2030, discount_rate=0.10,
    ...     cash_flow_basis="real", discount_rate_basis="real",
    ...     revenue={2031: 165},
    ... )
    >>> entry = PortfolioEntry(
    ...     case=Case(plant, scenario, finance), dcf_project=project,
    ...     shared_annual_costs=SharedAnnualCosts(dcf_real_price_base_year=2030),
    ... )
    >>> result = calculate_portfolio({"example": entry}, include_dcf=True)["example"]
    >>> round(result.result.lcoe_gbp_per_mwh, 2)
    2.4
    >>> round(result.dcf.npv, 2)
    19.09
    """
    entries = (
        load_portfolio(portfolio) if isinstance(portfolio, str | Path) else portfolio
    )
    if not isinstance(entries, Mapping):
        raise TypeError("Expected a manifest path or mapping of named cases.")
    if not entries:
        raise ValueError("Portfolio requires at least one case.")
    results = {}
    for name, item in entries.items():
        _name(name)
        entry = PortfolioEntry(item) if isinstance(item, Case) else item
        if not isinstance(entry, PortfolioEntry):
            raise ValueError(f"Case {name!r}: expected Case or PortfolioEntry.")
        try:
            results[name] = _calculate_member(
                entry, include_dcf, include_inflation_audit
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Case {name!r}: {exc}") from exc
    if include_dcf and all(member.dcf is None for member in results.values()):
        raise ValueError("DCF requires at least one portfolio member with a project.")
    return results


def _calculate_member(
    entry: PortfolioEntry, include_dcf: bool, include_inflation_audit: bool
) -> PortfolioResult:
    case = entry.case
    shared = entry.shared_annual_costs
    project = entry.dcf_project if include_dcf or shared is not None else None
    if project is not None and not isinstance(project, DCFProject):
        raise ValueError("Expected a DCFProject.")
    if case is None:
        if project is None or shared is not None:
            raise ValueError("A DCF-only member requires a DCFProject and DCF enabled.")
        value, audit = _value_project(entry, project, None)
        return PortfolioResult(entry, None, None, value, receipts=audit)
    if not isinstance(case, Case):
        raise ValueError("Expected a Case for LCOE.")

    annual = None
    dcf_ledger = None
    result = None
    try:
        if shared is None:
            result = calculate_lcoe(
                case.plant,
                case.scenario,
                case.financial,
                include_inflation_audit=include_inflation_audit,
            )
        else:
            if not isinstance(shared, SharedAnnualCosts) or project is None:
                raise ValueError(
                    "Provide SharedAnnualCosts and a DCFProject to share costs."
                )
            pricing = resolve_pricing(
                case.plant, case.financial, scenario=case.scenario
            )
            if shared.dcf_valuation_date is not None:
                return _calculate_dated_member(
                    entry,
                    case,
                    project,
                    shared,
                    pricing,
                    include_dcf=include_dcf,
                    include_inflation_audit=include_inflation_audit,
                )
            annual, dcf_ledger = _resolve_shared_costs(case, project, shared, pricing)
            result = _value_lcoe(
                pricing, annual.copy(), include_inflation_audit=include_inflation_audit
            )
    except _ZeroGenerationError:
        if not include_dcf or project is None:
            raise

    dcf, receipts = (
        _value_project(entry, project, dcf_ledger)
        if include_dcf and project is not None
        else (None, None)
    )
    return PortfolioResult(
        entry,
        result,
        describe_finance(case, result) if result is not None else None,
        dcf,
        annual,
        receipts=receipts,
    )


def _dated_member_costs(
    entry: PortfolioEntry,
    case: Case,
    project: DCFProject,
    shared: SharedAnnualCosts,
    pricing: ResolvedPricing,
    *,
    include_inflation_audit: bool = False,
) -> _DatedSharedCosts:
    if entry.annual_receipts is not None and not entry.revenue_schedules:
        raise ValueError(
            "Dated shared costs require aggregate receipts in dcf.revenue "
            "or source-basis revenue schedules."
        )
    return _resolve_dated_shared_costs(
        case, project, shared, pricing, include_inflation_audit=include_inflation_audit
    )


def _calculate_dated_member(
    entry: PortfolioEntry,
    case: Case,
    project: DCFProject,
    shared: SharedAnnualCosts,
    pricing: ResolvedPricing,
    *,
    include_dcf: bool,
    include_inflation_audit: bool,
) -> PortfolioResult:
    schedule = _dated_member_costs(
        entry,
        case,
        project,
        shared,
        pricing,
        include_inflation_audit=include_inflation_audit,
    )
    timeline = pricing.timeline
    assert timeline is not None  # noqa: S101
    valued = _value_dated_ledger(
        schedule.nominal.copy(), pricing, timeline, schedule.real_discount_deflator
    )
    try:
        result = _summarize_lcoe(pricing, valued, schedule.prices, schedule.audit)
    except _ZeroGenerationError:
        if not include_dcf:
            raise
        result = None
    dcf, receipts = (
        _value_project(
            entry,
            project,
            _dcf_cost_ledger(schedule.nominal),
            timeline=schedule.dcf_timeline,
        )
        if include_dcf
        else (None, None)
    )
    columns = [
        *_cost_columns(schedule.nominal),
        "generation_mwh",
        "payment_date_ordinal",
    ]
    return PortfolioResult(
        entry,
        result,
        describe_finance(case, result) if result is not None else None,
        dcf,
        schedule.source,
        schedule.nominal[columns],
        schedule.audit,
        receipts,
    )


def _project_receipts(
    entry: PortfolioEntry,
    project: DCFProject,
    ledger: pd.DataFrame | None,
    *,
    timeline: Timeline | None = None,
) -> tuple[dict[str, _ReceiptStream], pd.DataFrame | None]:
    if entry.annual_receipts is None:
        if entry.revenue_schedules:
            raise ValueError(
                "Revenue schedules require annual_receipts stream definitions."
            )
        return {}, ledger
    if (isinstance(project.revenue, pd.Series) and not project.revenue.empty) or (
        not isinstance(project.revenue, pd.Series) and project.revenue
    ):
        raise ValueError("Named receipts conflict with aggregate dcf.revenue.")
    shared = entry.shared_annual_costs
    case = entry.case
    plant = case.plant if isinstance(case, Case) else None
    operating_years = None
    generation = None
    if plant is not None:
        start = plant.start_year
        end = start + plant.lifetime_years - 1
        if entry.revenue_schedules:
            operating_years = set(range(start, end + 1))
        if ledger is not None:
            generation = ledger["generation_mwh"].loc[start:end]
    streams = _streams(
        entry.annual_receipts,
        project,
        shared.dcf_real_price_base_year if shared else None,
        generation,
        plant_mw=plant.capacity_mw if plant is not None else None,
        operating_years=operating_years,
        schedules=entry.revenue_schedules,
        inflation_rate=case.financial.inflation_rate
        if isinstance(case, Case)
        else None,
        timeline=timeline,
    )
    return streams, _net_market_costs(streams, ledger)


def _value_project(
    entry: PortfolioEntry,
    project: DCFProject,
    ledger: pd.DataFrame | None,
    *,
    timeline: Timeline | None = None,
) -> tuple[DCFResult, dict[str, dict] | None]:
    streams, ledger = _project_receipts(entry, project, ledger, timeline=timeline)
    value = _value_receipt_streams(entry, project, ledger, streams, timeline)
    return value, (_describe_receipts(streams) if entry.revenue_schedules else None)


def _value_receipt_streams(
    entry: PortfolioEntry,
    project: DCFProject,
    ledger: pd.DataFrame | None,
    streams: dict[str, _ReceiptStream],
    timeline: Timeline | None,
) -> DCFResult:
    settlements = None
    if streams:
        if timeline is None:
            revenue = _total_receipts(streams)
        else:
            revenue, settlements = _settled_receipts(streams, timeline)
        project = replace(project, revenue=revenue)
    return _calculate_dcf(
        project,
        ledger,
        timeline=timeline,
        hurdle_source=_dcf_hurdle_source(entry),
        settled_revenue=settlements,
    )
