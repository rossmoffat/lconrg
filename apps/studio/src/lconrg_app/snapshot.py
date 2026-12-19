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

from lconrg import (
    Case,
    FinancialAssumptions,
    LCOEResult,
    MarketProfile,
    PlantSpec,
    Scenario,
    calculate_lcoe,
    calendar_year,
    compare_results,
    load_json_without_duplicates,
    parse_case,
)

from .evaluation import ValidCase
from .intake import _validate_years
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId

SCHEMA_VERSION = 1
FOCUS_SCHEMA_VERSION = 2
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
_FOCUS_KEYS = {"delivery_year", "pricing_baseline", "pricing_revision"}
_CASE_KEYS = {"technology_id", "scenario_id", "label", "role", "inputs", "result"}
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class BriefRecord:
    """Preserve the original artifact and its integrity identifier."""

    data: bytes
    content_hash: str

    def details(self) -> dict[str, Any]:
        """Return a detached view of the frozen payload."""
        return json.loads(self.data)["payload"]


@dataclass(frozen=True)
class Snapshot(BriefRecord):
    """A current-engine Brief verified against its evaluated results."""


@dataclass(frozen=True)
class HistoricalSnapshot(BriefRecord):
    """Read-only historical evidence without current-engine replay."""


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
            year = str(calendar_year(key))
            if year in annual:
                raise ValueError(f"Snapshot has two values for year {year}.")
            annual[year] = _number(amount)
        return annual
    if isinstance(value, Real):
        return _number(value)
    return value


_NEW_PRICE_INPUTS = {
    "plant": {
        "price_basis",
        "price_base_year",
        "price_basis_overrides",
        "price_base_year_overrides",
        "price_base_date",
        "price_base_date_overrides",
        "discount_rate",
        "discount_rate_basis",
    },
    "financial": {
        "reporting_price_base_year",
        "dated",
        "price_base_date_overrides",
        "price_base_year_overrides",
        "use_common_discount_rate",
    },
}


def _input_section(
    name: str, section: PlantSpec | Scenario | FinancialAssumptions
) -> dict[str, Any]:
    result = {}
    for item in fields(section):
        value = getattr(section, item.name)
        if item.name in _NEW_PRICE_INPUTS.get(name, ()):
            if not value and (value is None or isinstance(value, (bool, Mapping))):
                # Preserve the canonical form of older portable snapshots.
                continue
            result[item.name] = dict(value) if isinstance(value, Mapping) else value
        else:
            result[item.name] = _field_value(value, financial=name == "financial")
    return result


def _inputs(case: Case) -> dict[str, Any]:
    return {
        name: _input_section(name, section)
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
        **(
            {
                "tariffs": {
                    "flat_nominal": _number(result.tariffs.flat_nominal_gbp_per_mwh),
                    "inflation_linked": _number(
                        result.tariffs.inflation_linked_gbp_per_mwh
                    ),
                    "reporting_price_date": result.tariffs.reporting_price_date,
                }
            }
            if result.tariffs is not None
            else {}
        ),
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


def _stored_result(stored: dict[str, Any]) -> LCOEResult:
    ledger = pd.DataFrame(
        stored["ledger"]["rows"], columns=stored["ledger"]["columns"]
    ).set_index("year")
    annual = ledger.pop("annual_lcoe_gbp_per_mwh").astype(float)
    return LCOEResult(
        stored["lcoe"],
        pd.Series(stored["components"], dtype=float),
        ledger,
        annual,
        stored["annualised_fixed_cost"],
    )


def recorded_evaluation(line: dict[str, Any]) -> tuple[Case, LCOEResult]:
    """Adapt frozen inputs and results for comparison without calculating a case."""
    case = _case(line["inputs"])
    return case, _stored_result(line["result"])


def _reject_market(reference: str, plant: object) -> MarketProfile:
    raise ValueError("Snapshot inputs must be portable and cannot reference any file.")


def _case(data: object) -> Case:
    case = parse_case(_canonical(data).decode("ascii"), _reject_market)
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
    delivery_year: int | None = None,
    pricing_baseline: ValidCase | None = None,
    pricing_revision: int | None = None,
) -> Snapshot:
    """Freeze the effective case, optional pin, full engine outputs and provenance."""
    primary = _freeze_case(active, active_label, active_role)
    pin = (
        None
        if comparator is None
        else _freeze_case(comparator, comparator_label, comparator_role)
    )
    comparable = (
        comparator is not None
        and comparability is not False
        and compare_results(
            active.effective_inputs,
            active.result,
            comparator.effective_inputs,
            comparator.result,
        ).comparable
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
    if pricing_baseline is not None:
        anchor = _freeze_case(pricing_baseline, active_label, active_role)
        payload.update(
            {
                "schema": FOCUS_SCHEMA_VERSION,
                "pricing_baseline": anchor,
                "pricing_revision": _valid_revision(pricing_revision),
                "delivery_year": delivery_year,
            }
        )
        _check_focus_context(payload, primary, anchor)
    elif delivery_year is not None or pricing_revision is not None:
        raise ValueError("A frozen Focus period needs a locked pricing baseline.")
    digest = sha256(_canonical(payload)).hexdigest()
    data = _canonical({"sha256": digest, "payload": payload})
    if len(data) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Snapshot is larger than the supported limit.")
    return Snapshot(data, digest)


def _portable_case(loaded: object) -> Case:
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
    return case


def _check_case(loaded: dict[str, Any]) -> tuple[Case, LCOEResult]:
    case = _portable_case(loaded)
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    expected = _result(result)
    stored = loaded["result"]
    if isinstance(stored, dict) and "tariffs" not in stored:
        # Older snapshots did not record the additive pair.
        expected.pop("tariffs", None)
    if _canonical(stored) != _canonical(expected):
        raise ValueError(
            "Snapshot result does not reconcile with unrounded engine outputs."
        )
    return case, result


def _check_metadata(payload: dict[str, Any], *, installed_engine: bool = True) -> None:
    schema = payload.get("schema")
    if type(schema) is not int or schema not in (SCHEMA_VERSION, FOCUS_SCHEMA_VERSION):
        raise ValueError("Unsupported snapshot schema.")
    keys = _META_KEYS | _FOCUS_KEYS if schema == FOCUS_SCHEMA_VERSION else _META_KEYS
    if payload.keys() != keys:
        raise ValueError("Unexpected fields for this snapshot schema.")
    engine = payload["engine"]
    if (
        not isinstance(engine, dict)
        or engine.keys() != {"name", "version"}
        or engine["name"] != "lconrg-uk"
    ):
        raise ValueError("Unsupported snapshot engine.")
    _text(engine["version"], "engine version", 80)
    if installed_engine and engine != _engine():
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


def _check_focus_context(
    payload: dict[str, Any], active: dict[str, Any], anchor: dict[str, Any]
) -> None:
    if any(active[key] != anchor[key] for key in ("technology_id", "scenario_id")):
        raise ValueError("The pricing baseline must match the selected case.")
    number = _valid_revision(payload["pricing_revision"])
    if number > _valid_revision(payload["revision"]):
        raise ValueError(
            "The pricing revision cannot be later than the working revision."
        )
    year = payload["delivery_year"]
    if year is not None:
        plant = active["inputs"]["plant"]
        start = plant["start_year"]
        if type(year) is not int or not start <= year < start + plant["lifetime_years"]:
            raise ValueError("The delivery year must be an operating year.")


def _read_envelope(data: bytes) -> tuple[dict[str, Any], str]:
    if not isinstance(data, bytes) or len(data) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Invalid or oversized Studio snapshot.")
    envelope = load_json_without_duplicates(data)
    if not isinstance(envelope, dict) or envelope.keys() != {"sha256", "payload"}:
        raise ValueError("Unexpected snapshot envelope.")
    payload, digest = envelope["payload"], envelope["sha256"]
    if (
        not isinstance(payload, dict)
        or not isinstance(digest, str)
        or not _DIGEST.fullmatch(digest)
    ):
        raise ValueError("Invalid snapshot hash or payload.")
    if not compare_digest(digest, sha256(_canonical(payload)).hexdigest()):
        raise ValueError("Snapshot hash does not match its content.")
    return envelope, digest


def load_snapshot(data: bytes) -> Snapshot:
    """Reject unsupported or inconsistent replay files; never reinterpret them."""
    try:
        envelope, digest = _read_envelope(data)
        payload = envelope["payload"]
        _check_metadata(payload)
        active, pin = payload["active"], payload["comparator"]
        primary = _check_case(active)
        if payload["schema"] == FOCUS_SCHEMA_VERSION:
            anchor = payload["pricing_baseline"]
            _check_case(anchor)
            _check_focus_context(payload, active, anchor)
        modes = {"withheld"}
        if pin is not None:
            peer = _check_case(pin)
            if compare_results(*primary, *peer).comparable:
                modes.add("comparable")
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


def reopen_snapshot(snapshot: BriefRecord) -> Portfolio:
    """Return the saved selected case as a new draft, not the frozen comparator."""
    selected = snapshot.details()["active"]
    key = CaseKey(
        TechnologyId(selected["technology_id"]), ScenarioId(selected["scenario_id"])
    )
    return Portfolio({key: _case(selected["inputs"])})


def export_cli_case(snapshot: Snapshot) -> bytes:
    """Export effective assumptions as a self-contained CLI case JSON."""
    return _canonical(snapshot.details()["active"]["inputs"]) + b"\n"


def export_ledger(snapshot: BriefRecord) -> bytes:
    """Export the same unrounded ledger recorded in the frozen snapshot."""
    ledger = snapshot.details()["active"]["result"]["ledger"]
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(ledger["columns"])
    writer.writerows(ledger["rows"])
    return output.getvalue().encode("utf-8")
