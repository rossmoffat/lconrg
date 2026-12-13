"""Portable JSON files for saving Studio inputs and preferences locally."""

import json
from collections.abc import Mapping, Set
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from lconrg import Case
from lconrg.case import _unique_json_keys

from .focus_import import CaseSource
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from .snapshot import _canonical, _case, _engine, _inputs

MAX_DRAFT_BYTES = 2 * 1024**2
_SOURCE_KINDS = frozenset({"built-in", "desnz", "uploaded", "brief", "draft", "mixed"})


@dataclass(frozen=True)
class FocusDraft:
    """The three input books required for a recovered pricing workspace."""

    opening: Portfolio
    pricing: Portfolio
    working: Portfolio
    fuelled: Set[TechnologyId]
    active: CaseKey
    delivery_year: int | None = None
    driver: str | None = None
    peer: tuple[CaseKey, Case, int] | None = None
    theme: dict[str, str] | None = None
    source_kind: str | None = None
    sources: Mapping[CaseKey, CaseSource] | None = None
    example: bool = False


def _rows(portfolio: Portfolio) -> list[dict[str, Any]]:
    rows = []
    for key in portfolio.keys():
        case = portfolio.case_for(key)
        if case is not None:
            rows.append(
                {
                    "technology": key.technology_id,
                    "scenario": key.scenario_id,
                    "inputs": _inputs(case),
                }
            )
    if not 1 <= len(rows) <= 512:
        raise ValueError("Drafts must contain 1–512 loaded case pairs.")
    return rows


def _key(technology: object, scenario: object) -> CaseKey:
    if not all(
        isinstance(part, str)
        and part.strip()
        and len(part) <= 160
        and all(ord(c) >= 32 and ord(c) != 127 for c in part)
        for part in (technology, scenario)
    ):
        raise ValueError("Invalid case identifier in draft.")
    return CaseKey(TechnologyId(str(technology)), ScenarioId(str(scenario)))


def _read_rows(rows: object) -> Portfolio:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 512:
        raise ValueError("Drafts must contain 1–512 loaded case pairs.")
    cases = {}
    for item in rows:
        if not isinstance(item, dict) or item.keys() != {
            "technology",
            "scenario",
            "inputs",
        }:
            raise ValueError("Invalid draft case fields.")
        key = _key(item["technology"], item["scenario"])
        if key in cases:
            raise ValueError("Duplicate case in draft.")
        cases[key] = _case(item["inputs"])
    return Portfolio(cases)


def _peer_record(peer: tuple[CaseKey, Case, int] | None) -> dict[str, Any] | None:
    if peer is None:
        return None
    key, case, revision = peer
    return {
        "technology": key.technology_id,
        "scenario": key.scenario_id,
        "revision": revision,
        "inputs": _inputs(case),
    }


def _read_peer(record: object, opening: Portfolio) -> tuple[CaseKey, Case, int] | None:
    if record is None:
        return None
    if not isinstance(record, dict) or record.keys() != {
        "technology",
        "scenario",
        "revision",
        "inputs",
    }:
        raise ValueError("Invalid draft peer comparator.")
    key = _key(record["technology"], record["scenario"])
    revision = record["revision"]
    if (
        key not in opening.keys()
        or type(revision) is not int
        or not 0 <= revision <= 2**31 - 1
    ):
        raise ValueError("Invalid draft peer selection or revision.")
    return key, _case(record["inputs"]), revision


def _read_context(payload: dict[str, Any]) -> tuple[int | None, str | None]:
    year, driver = payload["delivery_year"], payload["driver"]
    if year is not None and (type(year) is not int or not 1800 <= year <= 2400):
        raise ValueError("Invalid draft delivery year.")
    if driver is not None and driver not in ("gas", "carbon", "load"):
        raise ValueError("Invalid draft assumption selection.")
    return year, driver


def _theme_record(record: object) -> dict[str, str] | None:
    if record is None:
        return None
    if not isinstance(record, dict) or (
        record.keys() - {"preset", "brand_primary", "chart_secondary"}
    ):
        raise ValueError("Invalid draft theme.")
    if not all(
        isinstance(value, str) and len(value) <= 64 for value in record.values()
    ):
        raise ValueError("Invalid draft theme value.")
    return dict(record)


def _safe_source_name(name: object, suffix: str) -> bool:
    return (
        isinstance(name, str)
        and len(name) <= 255
        and name.casefold().endswith(suffix)
        and not any(c in name for c in "/\\:")
        and all(ord(c) >= 32 and ord(c) != 127 for c in name)
    )


def _read_source(row: object) -> tuple[CaseKey, CaseSource]:
    if not isinstance(row, list) or len(row) not in (5, 6):
        raise ValueError("Invalid draft case provenance.")
    tech, scenario, case, market, gas, *extra = row
    origin = extra[0] if extra else None
    if (
        not _safe_source_name(case, ".json")
        or (market is not None and not _safe_source_name(market, ".csv"))
        or type(gas) is not bool
        or (gas and market is None)
        or (
            origin is not None
            and (not isinstance(origin, str) or origin not in _SOURCE_KINDS)
        )
    ):
        raise ValueError("Invalid draft case provenance or filename.")
    source = (
        CaseSource(case, market, gas)
        if origin is None
        else CaseSource(case, market, gas, origin=origin)
    )
    return _key(tech, scenario), source


def _source_row(key: CaseKey, source: CaseSource) -> list[object]:
    return [
        key.technology_id,
        key.scenario_id,
        source.case_name,
        source.market_name,
        source.gas_from_market,
        source.origin,
    ]


def _provenance(
    record: object, opening: Portfolio
) -> tuple[str | None, dict[CaseKey, CaseSource] | None, bool]:
    if record is None:
        return None, None, False
    if not isinstance(record, dict) or record.keys() != {"kind", "example", "cases"}:
        raise ValueError("Invalid draft provenance fields.")
    kind, example, rows = record["kind"], record["example"], record["cases"]
    if (
        not isinstance(kind, str)
        or kind not in _SOURCE_KINDS
        or type(example) is not bool
        or example != (kind == "built-in")
        or not isinstance(rows, list)
        or len(rows) > len(opening.keys())
    ):
        raise ValueError("Invalid draft provenance.")
    opening_keys = set(opening.keys())
    sources = {}
    for row in rows:
        key, source = _read_source(row)
        if key not in opening_keys or key in sources:
            raise ValueError("Invalid draft case provenance or filename.")
        sources[key] = source
    return kind, sources, example


def _draft_provenance(draft: FocusDraft) -> dict[str, Any]:
    record = {
        "kind": draft.source_kind or "draft",
        "example": draft.example,
        "cases": [
            _source_row(key, source)
            for key, source in sorted(
                (draft.sources or {}).items(),
                key=lambda item: (item[0].technology_id, item[0].scenario_id),
            )
        ],
    }
    _provenance(record, draft.opening)
    return record


def dump_draft(draft: FocusDraft) -> bytes:
    """Export opening, pricing anchor and current effective inputs locally."""
    payload = {
        "schema": "lconrg-focus-draft-2",
        "engine": _engine(),
        "opening": _rows(draft.opening),
        "pricing": _rows(draft.pricing),
        "working": _rows(draft.working),
        "fuelled": sorted(draft.fuelled),
        "delivery_year": draft.delivery_year,
        "driver": draft.driver,
        "peer": _peer_record(draft.peer),
        "theme": _theme_record(draft.theme),
        "active": [draft.active.technology_id, draft.active.scenario_id],
    }
    if draft.source_kind is not None or draft.sources is not None or draft.example:
        payload["schema"] = "lconrg-focus-draft-3"
        payload["provenance"] = _draft_provenance(draft)
    data = _canonical(
        {"payload": payload, "sha256": sha256(_canonical(payload)).hexdigest()}
    )
    if len(data) > MAX_DRAFT_BYTES:
        raise ValueError("Draft is larger than the portable-file limit.")
    return data


def _payload(data: bytes) -> dict[str, Any]:
    if len(data) > MAX_DRAFT_BYTES:
        raise ValueError("Draft is larger than the portable-file limit.")
    envelope = json.loads(data, object_pairs_hook=_unique_json_keys)
    if not isinstance(envelope, dict) or envelope.keys() != {"payload", "sha256"}:
        raise ValueError("Unrecognised draft format.")
    payload = envelope["payload"]
    if not isinstance(payload, dict):
        raise ValueError("Unrecognised draft fields.")
    fields = {
        "schema",
        "engine",
        "opening",
        "pricing",
        "working",
        "fuelled",
        "active",
        "delivery_year",
        "driver",
        "peer",
    }
    schema = payload.get("schema")
    if schema in ("lconrg-focus-draft-2", "lconrg-focus-draft-3"):
        fields.add("theme")
    if schema == "lconrg-focus-draft-3":
        fields.add("provenance")
    if payload.keys() != fields:
        raise ValueError("Unrecognised draft fields.")
    if envelope["sha256"] != sha256(_canonical(payload)).hexdigest():
        raise ValueError("Draft integrity check failed.")
    if (
        schema
        not in ("lconrg-focus-draft-1", "lconrg-focus-draft-2", "lconrg-focus-draft-3")
        or payload["engine"] != _engine()
    ):
        raise ValueError("Draft schema or engine version is not supported.")
    return payload


def load_draft(data: bytes) -> FocusDraft:
    """Validate an explicit portable upload without following file references."""
    try:
        payload = _payload(data)
        opening, pricing, working = (
            _read_rows(payload[name]) for name in ("opening", "pricing", "working")
        )
        if opening.keys() != pricing.keys() or opening.keys() != working.keys():
            raise ValueError(
                "Draft case pairs and their order must match across revisions."
            )
        fuels = payload["fuelled"]
        if not isinstance(fuels, list) or not all(isinstance(x, str) for x in fuels):
            raise ValueError("Invalid fuelled technology list.")
        valid_ids = {key.technology_id for key in opening.keys()}
        if len(fuels) != len(set(fuels)) or not set(fuels) <= valid_ids:
            raise ValueError("Unknown or duplicate fuelled technology in draft.")
        active = payload["active"]
        if not isinstance(active, list) or len(active) != 2:
            raise ValueError("Invalid active draft selection.")
        selected = _key(*active)
        # A sparse portfolio can deliberately select a missing cross-pair.
        if selected.technology_id not in valid_ids or selected.scenario_id not in {
            key.scenario_id for key in opening.keys()
        }:
            raise ValueError("Unknown active selection in draft.")
        year, driver = _read_context(payload)
        kind, sources, example = _provenance(payload.get("provenance"), opening)
        return FocusDraft(
            opening,
            pricing,
            working,
            frozenset(TechnologyId(x) for x in fuels),
            selected,
            year,
            driver,
            _read_peer(payload["peer"], opening),
            _theme_record(payload.get("theme")),
            kind,
            sources,
            example,
        )
    except (TypeError, OverflowError, RecursionError, AttributeError) as exc:
        raise ValueError(f"Invalid portable draft: {exc}") from exc
