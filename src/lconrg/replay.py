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
from typing import NotRequired, TypedDict, cast

from . import __version__
from .case import Case, load_json_without_duplicates, parse_case
from .market import MarketProfile, _market_from_bytes
from .measures import ProjectMeasure, calculate_measure
from .portfolio import PortfolioEntry, _load_portfolio
from .scenario import PlantSpec

_SCHEMA_VERSION = 1
_MEASURE_SCHEMA_VERSION = 2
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
    """

    entries: dict[str, PortfolioEntry]
    portfolio: bool
    include_inflation_audit: bool
    include_dcf: bool = False
    measure: ProjectMeasure | None = None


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
                entries[label] = PortfolioEntry(_case_from_snapshot(path, read))
            except (OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
    measure = calculate_measure(entries, **options) if options is not None else None
    return ReplayInputs(entries, portfolio, audit, dcf, measure)


def _case_from_snapshot(path: Path, read: Callable[[Path], bytes]) -> Case:
    def read_market(reference: str, plant: PlantSpec) -> MarketProfile:
        source = path.parent / reference
        return _market_from_bytes(read(source), source, plant)

    return parse_case(read(path).decode("utf-8"), read_market)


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
    sources: dict[str, dict[str, str]] = {}

    def read(source: Path) -> bytes:
        name = str(source)
        if name in sources:
            return sources[name]["text"].encode("utf-8")
        data = source.read_bytes()
        sources[name] = {"text": data.decode("utf-8"), "sha256": _checksum(data)}
        return data

    inputs = _resolve(request, read)
    if inputs.measure is not None:
        request["measure"] = _resolved_measure_request(inputs.measure)
    payload = {
        "schema_version": _MEASURE_SCHEMA_VERSION
        if inputs.measure
        else _SCHEMA_VERSION,
        "runtime": _runtime(),
        "request": request,
        "sources": sources,
        "resolved": _resolved_record(inputs),
    }
    document = {**payload, "sha256": _checksum(_json(payload).encode("ascii"))}
    return inputs, json.dumps(
        document, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"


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
    entries = _resolved_entries(inputs)
    if inputs.measure is None:
        return entries
    return {"entries": entries, "measure": inputs.measure.to_dict()}


def _resolved_entries(inputs: ReplayInputs) -> dict:
    entries = {label: asdict(entry) for label, entry in inputs.entries.items()}
    for entry in entries.values():
        if entry["annual_receipts"] is None:
            del entry["annual_receipts"]
        if entry["shared_annual_costs"] is None:
            del entry["shared_annual_costs"]
        if entry["dcf_discount_rate_source"] is None:
            del entry["dcf_discount_rate_source"]
        project = entry["dcf_project"]
        if project is None:
            del entry["dcf_project"]
        elif project["cash_flow_basis"] is None:
            del project["cash_flow_basis"], project["discount_rate_basis"]
    # JSON year keys must be strings before canonical sorting and checksumming.
    return json.loads(json.dumps(entries, allow_nan=False))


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
