"""Resolve named portfolio inputs and run each through the single-case engine."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path

from ._pricing import _effective_rate
from .case import Case, _parse_sections, _year_keys, load_json_without_duplicates
from .dcf import DCFProject, DCFResult, calculate_dcf
from .market import MarketProfile, _market_from_bytes
from .reporting import FinanceDescription, describe_finance
from .scenario import LCOEResult, PlantSpec, calculate_lcoe


@dataclass(frozen=True)
class PortfolioEntry:
    """Resolved case and the sources of its explicitly supplied inputs."""

    case: Case
    case_file: str | None = None
    market: str | None = None
    market_profile: MarketProfile | None = None
    financial_sources: Mapping[str, str] | None = None
    scenario_sources: Mapping[str, str] | None = None
    dcf_project: DCFProject | None = None


@dataclass(frozen=True)
class PortfolioResult:
    """One portfolio member with its inputs, full result and effective finance."""

    entry: PortfolioEntry
    result: LCOEResult
    finance: FinanceDescription
    dcf: DCFResult | None = None

    @property
    def hurdle_source(self) -> str:
        """Identify the layer that supplied the applied discount rate."""
        if self.finance.rate_source == "plant":
            return "plant"
        return (self.entry.financial_sources or {}).get("discount_rate", "financial")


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
    entry: dict, root: Path, read_text: Callable[[Path], str]
) -> tuple[dict, Path | None]:
    if "case_file" not in entry:
        if "plant" not in entry:
            raise ValueError("Expected plant or case_file.")
        return {}, None
    if "plant" in entry:
        raise ValueError("Choose either plant or case_file.")
    path = root / _path(entry["case_file"])
    base = _read(path, read_text)
    if set(base) != {"plant", "scenario", "financial"}:
        raise ValueError(f"{path}: expected plant, scenario and financial sections.")
    return base, path


def _resolve(
    raw: object,
    root: Path,
    shared: dict,
    markets: dict,
    curves: dict[Path, bytes],
    read: Callable[[Path], bytes],
    read_text: Callable[[Path], str],
) -> PortfolioEntry:
    entry = _object(
        raw, "case", {"plant", "case_file", "scenario", "financial", "market", "dcf"}
    )
    base, path = _base_case(entry, root, read_text)
    source = str(path) if path else None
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

    def read_market(reference: str, plant: PlantSpec) -> MarketProfile:
        nonlocal profile
        csv_path = market_root / reference
        if csv_path not in curves:
            curves[csv_path] = read(csv_path)
        profile = _market_from_bytes(curves[csv_path], csv_path, plant)
        scenario_sources.pop("market_data_csv", None)
        scenario_sources.update(dict.fromkeys(profile.prices, "market"))
        return profile

    case = _parse_sections(
        {
            "plant": entry.get("plant", base.get("plant")),
            "scenario": scenario,
            "financial": financial,
        },
        read_market,
    )
    project = _resolve_dcf(entry["dcf"], case) if "dcf" in entry else None
    return PortfolioEntry(
        case, source, market, profile, financial_sources, scenario_sources, project
    )


def _resolve_dcf(raw: object, case: Case) -> DCFProject:
    allowed = {field.name for field in fields(DCFProject)}
    project = _object(raw, "dcf", allowed)
    if "currency" not in project:
        raise ValueError("The dcf section requires a currency.")
    _year_keys(project, frozenset(allowed - {"currency", "base_year", "discount_rate"}))
    finance = _effective_rate(case.plant, case.financial)
    if finance.dated is not None and "base_year" not in project:
        raise ValueError("The dcf section requires a base_year for a dated case.")
    return DCFProject(
        **{
            "base_year": finance.base_year,
            "discount_rate": finance.discount_rate,
            **project,
        }
    )


def load_portfolio(path: str | Path) -> dict[str, PortfolioEntry]:
    """Load a JSON manifest in declaration order, without calculating results.

    Shared financial fields replace case-file fields. Per-member fields win
    over both. Each named CSV is read once and sliced to each plant's years.
    """
    return _load_portfolio(Path(path), Path.read_bytes, _read_text)


def _load_portfolio(
    path: Path, read: Callable[[Path], bytes], read_text: Callable[[Path], str]
) -> dict[str, PortfolioEntry]:
    data = _object(
        _read(path, read_text), "manifest", {"financial", "markets", "cases"}
    )
    shared = _object(data.get("financial", {}), "financial")
    markets = {
        _name(k): _path(v)
        for k, v in _object(data.get("markets", {}), "markets").items()
    }
    cases = _object(data.get("cases"), "cases")
    if not cases:
        raise ValueError("Portfolio requires at least one case.")
    entries = {}
    curves: dict[Path, bytes] = {}
    for name, raw in cases.items():
        try:
            _name(name)
            entries[name] = _resolve(
                raw, path.parent, shared, markets, curves, read, read_text
            )
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}, case {name!r}: {exc}") from exc
    return entries


def calculate_portfolio(
    portfolio: str | Path | Mapping[str, Case | PortfolioEntry],
    *,
    include_inflation_audit: bool = False,
    include_dcf: bool = False,
) -> dict[str, PortfolioResult]:
    """Calculate named cases from a manifest path, resolved entries or Python cases.

    Return results in input order. A failing member raises ValueError with
    its identifier. Requesting the inflation audit requires all cases to be dated.
    Set ``include_dcf`` to calculate each supplied DCF project alongside LCOE.
    At least one member must supply a project when DCF is requested.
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
        if not isinstance(entry, PortfolioEntry) or not isinstance(entry.case, Case):
            raise ValueError(f"Case {name!r}: expected Case or PortfolioEntry.")
        case = entry.case
        project = entry.dcf_project if include_dcf else None
        if project is not None and not isinstance(project, DCFProject):
            raise ValueError(f"Case {name!r}: expected a DCFProject.")
        try:
            result = calculate_lcoe(
                case.plant,
                case.scenario,
                case.financial,
                include_inflation_audit=include_inflation_audit,
            )
            project_result = calculate_dcf(project) if project is not None else None
            results[name] = PortfolioResult(
                entry, result, describe_finance(case, result), project_result
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Case {name!r}: {exc}") from exc
    if include_dcf and all(member.dcf is None for member in results.values()):
        raise ValueError("DCF requires at least one portfolio member with a project.")
    return results
