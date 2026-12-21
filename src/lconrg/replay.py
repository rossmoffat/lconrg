"""Capture and verify the input files and resolved assumptions of a calculation."""

import json
import os
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import NotRequired, TypedDict, Unpack, cast

from . import __version__
from ._pricing import resolve_pricing
from ._split_case import _is_split
from .case import _parse_sections, load_json_without_duplicates
from .market import MarketProfile, _market_from_bytes
from .measures import ProjectMeasure, calculate_measure
from .portfolio import PortfolioEntry, _load_portfolio, _split_entry
from .refresh import (
    ComparisonOptions,
    ComparisonResult,
    _compare_from_source,
    _ComparisonSource,
)
from .scenario import PlantSpec

_SCHEMA_VERSION = 1
_MEASURE_SCHEMA_VERSION = 2
_COMPARISON_SCHEMA_VERSION = 3
_PAYLOAD_FIELDS = {"schema_version", "runtime", "request", "sources", "resolved"}


class MeasureRequest(TypedDict):
    """Arguments for capturing a single annual project measure."""

    measure: str
    case: NotRequired[str | None]
    target: NotRequired[str | None]
    start_year: NotRequired[int | None]
    term_years: NotRequired[int | None]
    quote_basis: NotRequired[str | None]


@dataclass(frozen=True)
class ReplayInputs:
    """Resolved cases in calculation order and the recorded calculation options.

    Pass ``entries`` to :func:`lconrg.calculate_portfolio` or pass a single
    entry's ``case`` inputs to :func:`lconrg.calculate_lcoe`. Measure snapshots
    expose the recalculated ``measure`` alongside the resolved entries.
    For a comparison snapshot, ``entries`` is empty and ``comparison`` holds
    the recalculated report and annual audit.
    """

    entries: dict[str, PortfolioEntry]
    portfolio: bool
    include_inflation_audit: bool
    include_dcf: bool = False
    measure: ProjectMeasure | None = None
    comparison: ComparisonResult | None = None


def _json(data: object) -> str:
    return json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=True)


def _checksum(data: bytes) -> str:
    return sha256(data).hexdigest()


def _runtime() -> dict:
    # Development checkouts and the release wheel can share a package version.
    modules = {
        path.name: _checksum(path.read_bytes())
        for path in files("lconrg").iterdir()
        if path.name.endswith(".py") and path.is_file()
    }
    return {
        "version": __version__,
        "code_sha256": _checksum(_json(modules).encode("ascii")),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "path_flavour": os.name,
        "dependencies": {name: version(name) for name in ("numpy", "pandas")},
    }


def _request(value: object) -> tuple[list[Path], bool, bool, bool]:
    required = {"paths", "kind", "audit"}
    if not isinstance(value, dict) or value.keys() not in (
        required,
        required | {"dcf"},
    ):
        raise ValueError("Invalid replay request fields.")
    paths, kind, audit = value["paths"], value["kind"], value["audit"]
    dcf = value.get("dcf", False)
    if (
        kind not in ("run", "portfolio")
        or type(audit) is not bool
        or type(dcf) is not bool
        or (dcf and kind != "portfolio")
        or not isinstance(paths, list)
        or len(paths) not in ((1,) if kind == "portfolio" else (1, 2))
        or not all(isinstance(path, str) and path for path in paths)
    ):
        raise ValueError("Invalid replay request values.")
    return [Path(path) for path in paths], kind == "portfolio", audit, dcf


def _measure_options(value: object) -> MeasureRequest:
    text_fields = {"case", "target", "quote_basis"}
    year_fields = {"start_year", "term_years"}
    if (
        not isinstance(value, dict)
        or value.keys() - (text_fields | year_fields | {"measure"})
        or not isinstance(value.get("measure"), str)
        or any(
            value.get(key) is not None and not isinstance(value[key], str)
            for key in text_fields
        )
        or any(
            value.get(key) is not None and type(value[key]) is not int
            for key in year_fields
        )
    ):
        raise ValueError("Invalid replay measure request.")
    return cast(MeasureRequest, value)


def _resolve(request: object, read: Callable[[Path], bytes]) -> ReplayInputs:
    options = None
    if isinstance(request, dict) and "measure" in request:
        options = _measure_options(request["measure"])
        request = {key: value for key, value in request.items() if key != "measure"}
    paths, portfolio, audit, dcf = _request(request)
    if options is not None and (not portfolio or audit or dcf):
        raise ValueError(
            "Measure replay requires a portfolio without audit or DCF options."
        )
    if portfolio:
        entries = _load_portfolio(
            paths[0], read, lambda path: read(path).decode("utf-8")
        )
    else:
        entries = {}
        for label, path in zip(("Base", "Comparison"), paths, strict=False):
            try:
                entries[label] = _case_from_snapshot(path, read)
            except (OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
    measure = calculate_measure(entries, **options) if options is not None else None
    return ReplayInputs(entries, portfolio, audit, dcf, measure)


def _case_from_snapshot(path: Path, read: Callable[[Path], bytes]) -> PortfolioEntry:
    def read_market(reference: str, plant: PlantSpec) -> MarketProfile:
        source = path.parent / reference
        return _market_from_bytes(read(source), source, plant)

    data = load_json_without_duplicates(read(path).decode("utf-8"))
    if _is_split(data):
        return _split_entry(path, data, read)
    return PortfolioEntry(_parse_sections(data, read_market))


def capture_replay(
    path: str | Path,
    *,
    compare: str | Path | None = None,
    portfolio: bool = False,
    include_inflation_audit: bool = False,
    include_dcf: bool = False,
    measure_request: MeasureRequest | None = None,
) -> tuple[ReplayInputs, str]:
    """Resolve saved inputs and return them with a versioned replay manifest.

    Use a legacy case path with an optional comparison, or pass a portfolio
    manifest path with ``portfolio=True``. Capture each referenced file once
    per path and resolve from those same bytes. The returned JSON includes
    file contents and paths, resolved assumptions and runtime identifiers.
    Keep it wherever the source inputs can be stored. Capture validates input
    structure. With ``measure_request``, capture also evaluates one measure
    and records its resolved case, quote terms and result for verification.
    """
    paths = [str(Path(path))]
    if compare is not None:
        paths.append(str(Path(compare)))
    request: dict[str, object] = {
        "paths": paths,
        "kind": "portfolio" if portfolio else "run",
        "audit": include_inflation_audit,
        **({"dcf": include_dcf} if include_dcf else {}),
    }
    if measure_request is not None:
        request["measure"] = measure_request
    sources, read = _record_sources()
    inputs = _resolve(request, read)
    if inputs.measure is not None:
        request["measure"] = _resolved_measure_request(inputs.measure)
    schema = _MEASURE_SCHEMA_VERSION if inputs.measure is not None else _SCHEMA_VERSION
    return inputs, _snapshot(schema, request, sources, inputs)


def capture_comparison_replay(
    base: str | Path, **options: Unpack[ComparisonOptions]
) -> tuple[ReplayInputs, str]:
    """Capture a comparison and all source files needed for offline replay.

    Pass the same selection and valuation options as to
    :func:`lconrg.compare_measures`. The result is available through
    ``inputs.comparison``. The snapshot includes original source paths and file
    contents. Store it where the original inputs can be stored.
    """
    request_options = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in options.items()
        if value is not None
    }
    request_options.setdefault("measures", ("project-npv",))
    if "capacity-break-even" in options.get("measures", ()):
        request_options.setdefault("quote_basis", "flat")
    selected = _comparison_options(json.loads(_json(request_options)))
    base = Path(base)
    working_directory = Path.cwd()
    sources, read = _record_sources()
    references: dict[str, str] = {}

    def record_reference(path: Path) -> Path:
        key = str(path)
        if key not in references:
            references[key] = str(path.resolve())
        return Path(references[key])

    result = _compare_from_source(
        base, _ComparisonSource(read, working_directory, record_reference), **selected
    )
    request = {
        "kind": "comparison",
        "base": str(base),
        "working_directory": str(working_directory),
        "options": request_options,
        "references": references,
    }
    inputs = ReplayInputs({}, True, False, comparison=result)
    return inputs, _snapshot(_COMPARISON_SCHEMA_VERSION, request, sources, inputs)


def _record_sources() -> tuple[dict[str, dict[str, str]], Callable[[Path], bytes]]:
    sources: dict[str, dict[str, str]] = {}

    def read(source: Path) -> bytes:
        name = str(source)
        if name in sources:
            return sources[name]["text"].encode("utf-8")
        data = source.read_bytes()
        sources[name] = {"text": data.decode("utf-8"), "sha256": _checksum(data)}
        return data

    return sources, read


def _snapshot(schema: int, request: dict, sources: dict, inputs: ReplayInputs) -> str:
    payload = {
        "schema_version": schema,
        "runtime": _runtime(),
        "request": request,
        "sources": sources,
        "resolved": _resolved_record(inputs),
    }
    document = {**payload, "sha256": _checksum(_json(payload).encode("ascii"))}
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _comparison_options(value: object) -> ComparisonOptions:
    text_fields = {"overrides", "compare", "case", "target", "quote_basis"}
    year_fields = {"start_year", "term_years"}
    if (
        not isinstance(value, dict)
        or value.keys() - (text_fields | year_fields | {"measures"})
        or any(
            value.get(key) is not None and not isinstance(value[key], str)
            for key in text_fields
        )
        or any(
            value.get(key) is not None and type(value[key]) is not int
            for key in year_fields
        )
    ):
        raise ValueError("Invalid replay comparison options.")
    measures = value.get("measures", ["project-npv"])
    if not isinstance(measures, list) or not all(isinstance(x, str) for x in measures):
        raise ValueError("Invalid replay comparison measures.")
    return cast(ComparisonOptions, value)


def _resolve_comparison(request: object, read: Callable[[Path], bytes]) -> ReplayInputs:
    if (
        not isinstance(request, dict)
        or request.keys()
        != {"kind", "base", "working_directory", "options", "references"}
        or request["kind"] != "comparison"
        or not isinstance(request["base"], str)
        or not request["base"]
        or not isinstance(request["working_directory"], str)
        or not Path(request["working_directory"]).is_absolute()
        or not isinstance(request["references"], dict)
    ):
        raise ValueError("Invalid replay comparison request.")
    options = _comparison_options(request["options"])
    remaining = request["references"].copy()
    resolved: dict[str, str] = {}

    def read_reference(path: Path) -> Path:
        key = str(path)
        if key not in resolved:
            value = remaining.pop(key, None)
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError(f"Missing or invalid recorded reference for {key!r}.")
            resolved[key] = value
        return Path(resolved[key])

    source = _ComparisonSource(read, Path(request["working_directory"]), read_reference)
    result = _compare_from_source(Path(request["base"]), source, **options)
    if remaining:
        raise ValueError("Replay contains unused comparison references.")
    return ReplayInputs({}, True, False, comparison=result)


def _resolved_measure_request(result: ProjectMeasure) -> MeasureRequest:
    options: MeasureRequest = {"measure": result.measure, "case": result.case}
    if result.quote is not None:
        quote = result.quote
        options["target"] = quote.target
        options["start_year"] = quote.start_year
        options["term_years"] = quote.term_years
        options["quote_basis"] = quote.quote_basis
    return options


def _resolved_record(inputs: ReplayInputs) -> dict:
    if inputs.comparison is not None:
        return {"comparison": inputs.comparison.to_dict()}
    entries = _resolved_entries(inputs)
    if inputs.measure is None:
        return entries
    return {"entries": entries, "measure": inputs.measure.to_dict()}


def _resolved_entries(inputs: ReplayInputs) -> dict:
    entries = {}
    for label, resolved in inputs.entries.items():
        entry = asdict(resolved)
        entries[label] = entry
        _record_split_pricing(entry, resolved)
        # Provenance is derived from the checksummed original market bytes.
        # Keep the resolved v1 record compatible with existing snapshots.
        if entry["market_profile"] is not None and resolved.field_origins is None:
            del entry["market_profile"]["_year_precedence"]
        if not entry["revenue_schedules"]:
            del entry["revenue_schedules"]
        if entry["annual_receipts"] is None:
            del entry["annual_receipts"]
        shared = entry["shared_annual_costs"]
        if shared is None:
            del entry["shared_annual_costs"]
        elif shared["dcf_valuation_date"] is None:
            del shared["dcf_valuation_date"]
        if entry["dcf_discount_rate_source"] is None:
            del entry["dcf_discount_rate_source"]
        project = entry["dcf_project"]
        if project is None:
            del entry["dcf_project"]
        elif project["cash_flow_basis"] is None:
            del project["cash_flow_basis"], project["discount_rate_basis"]
    # JSON year keys must be strings before canonical sorting and checksumming.
    return json.loads(json.dumps(entries, allow_nan=False))


def _record_split_pricing(entry: dict, resolved: PortfolioEntry) -> None:
    if resolved.field_origins is None:
        del entry["field_origins"]
    elif resolved.case is not None:
        case = resolved.case
        pricing = resolve_pricing(case.plant, case.financial, scenario=case.scenario)
        entry["effective_pricing"] = {
            "financial": asdict(pricing.financial),
            "hurdle_source": pricing.rate_source,
            "cost_bases": {
                name: asdict(basis) for name, basis in pricing.costs.items()
            },
        }


def _verified_sources(sources: object) -> dict[str, bytes]:
    if not isinstance(sources, dict):
        raise ValueError("Replay sources must be a JSON object.")
    verified = {}
    for name, record in sources.items():
        if (
            not isinstance(record, dict)
            or record.keys() != {"text", "sha256"}
            or not isinstance(record["text"], str)
        ):
            raise ValueError(f"Invalid snapshot for {name!r}.")
        data = record["text"].encode("utf-8")
        if _checksum(data) != record["sha256"]:
            raise ValueError(f"Source checksum mismatch for {name!r}.")
        verified[name] = data
    return verified


def _load(document: object) -> ReplayInputs:
    if not isinstance(document, dict) or document.keys() != _PAYLOAD_FIELDS | {
        "sha256"
    }:
        raise ValueError("Invalid replay manifest fields.")
    schema = document["schema_version"]
    if type(schema) is not int or schema not in (
        _SCHEMA_VERSION,
        _MEASURE_SCHEMA_VERSION,
        _COMPARISON_SCHEMA_VERSION,
    ):
        raise ValueError(f"Unsupported replay schema version: {schema!r}.")
    sources = _verified_sources(document["sources"])
    checksum = document.pop("sha256")
    if _checksum(_json(document).encode("ascii")) != checksum:
        raise ValueError("Replay manifest checksum mismatch.")
    if document["runtime"] != _runtime():
        raise ValueError(
            "Replay requires the recorded LCONRG code and runtime versions."
        )

    used = set()

    def read(source: Path) -> bytes:
        name = str(source)
        if name not in sources:
            raise ValueError(f"Missing source snapshot for {name!r}.")
        used.add(name)
        return sources[name]

    inputs = _resolve_recorded_request(document["request"], schema, read)
    if used != sources.keys():
        raise ValueError("Replay contains unused source snapshots.")
    if _json(_resolved_record(inputs)) != _json(document["resolved"]):
        raise ValueError("Resolved inputs differ from the recorded assumptions.")
    return inputs


def _resolve_recorded_request(
    request: object, schema: int, read: Callable[[Path], bytes]
) -> ReplayInputs:
    if schema == _COMPARISON_SCHEMA_VERSION:
        return _resolve_comparison(request, read)
    has_measure = isinstance(request, dict) and "measure" in request
    if has_measure != (schema == _MEASURE_SCHEMA_VERSION):
        raise ValueError("Replay schema does not match its calculation request.")
    inputs = _resolve(request, read)
    if (
        isinstance(request, dict)
        and inputs.measure is not None
        and request["measure"] != _resolved_measure_request(inputs.measure)
    ):
        raise ValueError("Resolved measure options differ from the recorded request.")
    return inputs


def load_replay(path: str | Path) -> ReplayInputs:
    """Verify a manifest and resolve its cases entirely from embedded inputs.

    Reject changed source bytes, changed manifest fields, unsupported schemas
    and different code or runtime versions. The original paths are identifiers
    during replay. They are never opened. Checksums detect changes when
    compared with the original record and do not authenticate its author.
    """
    try:
        return _load(
            load_json_without_duplicates(Path(path).read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
