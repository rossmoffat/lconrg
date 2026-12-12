"""Freeze, verify and reopen Studio decisions without using storage or UI state."""

import csv
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from hashlib import sha256
from hmac import compare_digest
from importlib.metadata import version
from io import StringIO
from math import isfinite
from numbers import Integral, Real
from typing import Any

import pandas as pd

from lconrg import Case, LCOEResult, calculate_lcoe
from lconrg.case import _parse_case_text, _unique_json_keys
from lconrg.market import MarketProfile
from lconrg.scenario import _year

from .evaluation import ValidCase
from .intake import _validate_years
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId

SCHEMA_VERSION = 1
MAX_SNAPSHOT_BYTES = 2 * 1024**2
UNITS = {
    "lcoe": "GBP/net MWh",
    "ledger_cost": "GBP",
    "ledger_generation": "net MWh",
    "fuel": "GBP/MWh fuel (HHV)",
    "carbon": "GBP/tCO₂",
    "discount": "fraction",
}
_META_KEYS = {
    "schema",
    "engine",
    "units",
    "revision",
    "created_utc",
    "context",
    "source_digests",
    "active",
    "comparator",
    "comparison",
}
_CASE_KEYS = {"technology_id", "scenario_id", "label", "role", "inputs", "result"}
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Snapshot:
    """Keep the canonical artifact and its integrity identifier as immutable values."""

    data: bytes
    content_hash: str

    def details(self) -> dict[str, Any]:
        """Return a detached view of the frozen payload."""
        return json.loads(self.data)["payload"]


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _engine() -> dict[str, str]:
    return {"name": "lconrg-uk", "version": version("lconrg-uk")}


def _number(value: object) -> int | float | None:
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        val = float(value)
        return val if isfinite(val) else None
    raise ValueError("Snapshot contains a value that is not a finite number.")


def _field_value(value: object, *, financial: bool) -> object:
    if isinstance(value, (Mapping, pd.Series)):
        if financial:
            return dict(value.items())
        annual = {}
        for key, amount in value.items():
            year = str(_year(key))
            if year in annual:
                raise ValueError(f"Snapshot has two values for year {year}.")
            annual[year] = _number(amount)
        return annual
    if isinstance(value, Real):
        return _number(value)
    return value


def _inputs(case: Case) -> dict[str, Any]:
    return {
        name: {
            item.name: _field_value(
                getattr(section, item.name), financial=(name == "financial")
            )
            for item in fields(section)
        }
        for name, section in (
            ("plant", case.plant),
            ("scenario", case.scenario),
            ("financial", case.financial),
        )
    }


def _ledger_value(value: object) -> str | int | float | None:
    if isinstance(value, str) and value == "nominal":
        return value
    return _number(value)


def _result(result: LCOEResult) -> dict[str, Any]:
    ledger = result.annual_cashflows.assign(
        annual_lcoe_gbp_per_mwh=result.annual_lcoe_gbp_per_mwh
    )
    return {
        "lcoe": _number(result.lcoe_gbp_per_mwh),
        "annualised_fixed_cost": _number(result.annualised_fixed_cost_gbp_per_kw_year),
        "components": {
            k: _number(v) for k, v in result.cost_breakdown_gbp_per_mwh.items()
        },
        "ledger": {
            "columns": ["year", *ledger.columns],
            "rows": [
                [_ledger_value(v) for v in row] for row in ledger.itertuples(name=None)
            ],
        },
    }


def _reject_market(reference: str, plant: object) -> MarketProfile:
    raise ValueError("Snapshot inputs must be portable and cannot reference any file.")


def _case(data: object) -> Case:
    case = _parse_case_text(_canonical(data).decode("ascii"), _reject_market)
    _validate_years(case)
    return case


def _evaluate(case: Case) -> dict[str, Any]:
    return _result(calculate_lcoe(case.plant, case.scenario, case.financial))


def _text(value: object, name: str, limit: int, *, empty: bool = False) -> str:
    if (
        not isinstance(value, str)
        or len(value) > limit
        or (not empty and not value.strip())
        or any((ord(c) < 32 and c != "\n") or ord(c) == 127 for c in value)
    ):
        raise ValueError(
            f"Invalid snapshot {name}; expected at most {limit} characters."
        )
    return value


def _freeze_case(
    cell: ValidCase, label: str | None, role: str | None
) -> dict[str, Any]:
    case = cell.effective_inputs
    _validate_years(case)
    inputs = _inputs(case)
    result = _result(cell.result)
    if _canonical(result) != _canonical(_evaluate(_case(inputs))):
        raise ValueError(
            "The working result does not reconcile with its effective inputs."
        )
    tech = _text(cell.key.technology_id, "technology ID", 160)
    scenario = _text(cell.key.scenario_id, "scenario ID", 160)
    return {
        "technology_id": tech,
        "scenario_id": scenario,
        "label": _text(label or f"{tech} / {scenario}", "label", 320),
        "role": _text(role or "Operating role not specified", "operating role", 180),
        "inputs": inputs,
        "result": result,
    }


def _compatible(active: dict[str, Any], comparator: dict[str, Any]) -> bool:
    a, b = active["inputs"]["financial"], comparator["inputs"]["financial"]
    return (
        a["inflation_rate"] is not None
        and b["inflation_rate"] is not None
        and a["base_year"] == b["base_year"]
        and a["price_base_year"] == b["price_base_year"]
    )


def _digest_sources(digests: Sequence[str]) -> list[str]:
    if len(digests) > 128 or any(not _DIGEST.fullmatch(item) for item in digests):
        raise ValueError("Source digests must be bounded SHA-256 hex strings.")
    return sorted(set(digests))


def _valid_revision(revision: object) -> int:
    if type(revision) is not int or not 0 <= revision <= 2**31 - 1:
        raise ValueError("Invalid snapshot revision number.")
    return revision


def _created_utc(created: datetime | None) -> str:
    value = created or datetime.now(UTC)
    if value.utcoffset() is None:
        raise ValueError("Snapshot timestamp must include a time zone.")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def freeze_snapshot(
    active: ValidCase,
    *,
    revision_number: int,
    comparator: ValidCase | None = None,
    comparability: bool | None = None,
    active_label: str | None = None,
    comparator_label: str | None = None,
    active_role: str | None = None,
    comparator_role: str | None = None,
    context: str = "",
    source_digests: Sequence[str] = (),
    created: datetime | None = None,
) -> Snapshot:
    """Freeze the effective case, optional pin, full engine outputs and provenance."""
    primary = _freeze_case(active, active_label, active_role)
    pin = (
        None
        if comparator is None
        else _freeze_case(comparator, comparator_label, comparator_role)
    )
    comparable = (
        pin is not None and comparability is not False and _compatible(primary, pin)
    )
    payload = {
        "schema": SCHEMA_VERSION,
        "engine": _engine(),
        "units": UNITS,
        "revision": _valid_revision(revision_number),
        "created_utc": _created_utc(created),
        "context": _text(context, "decision context", 1500, empty=True),
        "source_digests": _digest_sources(source_digests),
        "active": primary,
        "comparator": pin,
        "comparison": "comparable" if comparable else "withheld",
    }
    digest = sha256(_canonical(payload)).hexdigest()
    data = _canonical({"sha256": digest, "payload": payload})
    if len(data) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Snapshot is larger than the supported limit.")
    return Snapshot(data, digest)


def _check_case(loaded: object) -> dict[str, Any]:
    if not isinstance(loaded, dict) or loaded.keys() != _CASE_KEYS:
        raise ValueError("Unknown snapshot case fields.")
    for name, limit in (
        ("technology_id", 160),
        ("scenario_id", 160),
        ("label", 320),
        ("role", 180),
    ):
        _text(loaded[name], name, limit)
    case = _case(loaded["inputs"])
    if _canonical(loaded["inputs"]) != _canonical(_inputs(case)):
        raise ValueError("Snapshot inputs are not canonical.")
    if _canonical(loaded["result"]) != _canonical(_evaluate(case)):
        raise ValueError(
            "Snapshot result does not reconcile with unrounded engine outputs."
        )
    return loaded


def _check_metadata(payload: dict[str, Any]) -> None:
    if (
        payload.keys() != _META_KEYS
        or type(payload["schema"]) is not int
        or payload["schema"] != SCHEMA_VERSION
    ):
        raise ValueError("Unsupported snapshot schema.")
    if payload["engine"] != _engine():
        raise ValueError("Snapshot engine version differs from the installed engine.")
    if payload["units"] != UNITS:
        raise ValueError("Snapshot units are not supported.")
    _valid_revision(payload["revision"])
    _text(payload["context"], "decision context", 1500, empty=True)
    created = _text(payload["created_utc"], "frozen time", 40)
    if (
        not created.endswith("Z")
        or _created_utc(datetime.fromisoformat(created)) != created
    ):
        raise ValueError("Snapshot timestamp must use canonical UTC.")
    digests = payload["source_digests"]
    if not isinstance(digests, list) or digests != _digest_sources(digests):
        raise ValueError("Snapshot source digests are not canonical.")


def load_snapshot(data: bytes) -> Snapshot:
    """Reject unsupported or inconsistent replay files; never reinterpret them."""
    if not isinstance(data, bytes) or len(data) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Invalid or oversized Studio snapshot.")
    try:
        envelope = json.loads(data, object_pairs_hook=_unique_json_keys)
        if not isinstance(envelope, dict) or envelope.keys() != {"sha256", "payload"}:
            raise ValueError("Unexpected snapshot envelope.")
        payload, digest = envelope["payload"], envelope["sha256"]
        if not isinstance(payload, dict) or not isinstance(digest, str):
            raise ValueError("Invalid snapshot hash or payload.")
        if not compare_digest(digest, sha256(_canonical(payload)).hexdigest()):
            raise ValueError("Snapshot hash does not match its content.")
        _check_metadata(payload)
        active = _check_case(payload["active"])
        pin = (
            None
            if payload["comparator"] is None
            else _check_case(payload["comparator"])
        )
        modes = (
            {"withheld", "comparable"}
            if pin is not None and _compatible(active, pin)
            else {"withheld"}
        )
        if payload["comparison"] not in modes:
            raise ValueError("Snapshot contains an incompatible comparison.")
        return Snapshot(_canonical(envelope), digest)
    except (
        TypeError,
        OverflowError,
        RecursionError,
        UnicodeError,
        RuntimeWarning,
        AttributeError,
    ) as exc:
        raise ValueError(f"Invalid Studio snapshot: {exc}") from exc


def reopen_snapshot(snapshot: Snapshot) -> Portfolio:
    """Return the saved selected case as a new draft, not the frozen comparator."""
    selected = snapshot.details()["active"]
    key = CaseKey(
        TechnologyId(selected["technology_id"]), ScenarioId(selected["scenario_id"])
    )
    return Portfolio({key: _case(selected["inputs"])})


def export_cli_case(snapshot: Snapshot) -> bytes:
    """Export effective assumptions as a self-contained CLI case JSON."""
    return _canonical(snapshot.details()["active"]["inputs"]) + b"\n"


def export_ledger(snapshot: Snapshot) -> bytes:
    """Export the same unrounded ledger recorded in the frozen snapshot."""
    ledger = snapshot.details()["active"]["result"]["ledger"]
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(ledger["columns"])
    writer.writerows(ledger["rows"])
    return output.getvalue().encode("utf-8")
