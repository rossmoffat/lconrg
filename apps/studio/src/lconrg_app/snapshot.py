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
    load_json_without_duplicates,
    parse_case,
)

from .evaluation import ValidCase
from .intake import _validate_years
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from .studio_finance import constant_money_year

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


def _dated_key(finance: dict[str, Any]) -> tuple[str, str | None] | None:
    dated = finance.get("dated")
    if dated is None:
        valuation = f"{finance['base_year']:04d}-01-01"
        if finance["inflation_rate"] is not None:
            return valuation, None
        return None
    nominal = (
        dated.get("inflation_actuals") is not None
        or dated.get("inflation_forecast") is not None
    )
    return dated["valuation_date"], None if nominal else dated["reporting_price_date"]


def _compatible(active: dict[str, Any], comparator: dict[str, Any]) -> bool:
    a, b = active["inputs"]["financial"], comparator["inputs"]["financial"]
    if a.get("dated") is not None or b.get("dated") is not None:
        return _dated_key(a) == _dated_key(b) and _dated_key(a) is not None
    source_a, source_b = (
        a.get("reporting_price_base_year"),
        b.get("reporting_price_base_year"),
    )
    if source_a is not None or source_b is not None:
        if a["base_year"] != b["base_year"]:
            return False
        nominal_a, nominal_b = (
            a["inflation_rate"] is not None,
            b["inflation_rate"] is not None,
        )
        if nominal_a or nominal_b:
            return nominal_a and nominal_b
        year_a = source_a or constant_money_year(FinancialAssumptions(**a))
        year_b = source_b or constant_money_year(FinancialAssumptions(**b))
        return year_a is not None and year_a == year_b
    converted = a["inflation_rate"] is not None and b["inflation_rate"] is not None
    real_year = constant_money_year(FinancialAssumptions(**a))
    same_real = real_year is not None and real_year == constant_money_year(
        FinancialAssumptions(**b)
    )
    return (
        (converted or same_real)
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
    expected = _evaluate(case)
    stored = loaded["result"]
    if isinstance(stored, dict) and "tariffs" not in stored:
        # Older snapshots did not record the additive pair.
        expected.pop("tariffs", None)
    if _canonical(stored) != _canonical(expected):
        raise ValueError(
            "Snapshot result does not reconcile with unrounded engine outputs."
        )
    return loaded


def _check_metadata(payload: dict[str, Any]) -> None:
    schema = payload.get("schema")
    if type(schema) is not int or schema not in (SCHEMA_VERSION, FOCUS_SCHEMA_VERSION):
        raise ValueError("Unsupported snapshot schema.")
    keys = _META_KEYS | _FOCUS_KEYS if schema == FOCUS_SCHEMA_VERSION else _META_KEYS
    if payload.keys() != keys:
        raise ValueError("Unexpected fields for this snapshot schema.")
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


def load_snapshot(data: bytes) -> Snapshot:
    """Reject unsupported or inconsistent replay files; never reinterpret them."""
    if not isinstance(data, bytes) or len(data) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Invalid or oversized Studio snapshot.")
    try:
        envelope = load_json_without_duplicates(data)
        if not isinstance(envelope, dict) or envelope.keys() != {"sha256", "payload"}:
            raise ValueError("Unexpected snapshot envelope.")
        payload, digest = envelope["payload"], envelope["sha256"]
        if not isinstance(payload, dict) or not isinstance(digest, str):
            raise ValueError("Invalid snapshot hash or payload.")
        if not compare_digest(digest, sha256(_canonical(payload)).hexdigest()):
            raise ValueError("Snapshot hash does not match its content.")
        _check_metadata(payload)
        active = _check_case(payload["active"])
        if payload["schema"] == FOCUS_SCHEMA_VERSION:
            _check_focus_context(
                payload, active, _check_case(payload["pricing_baseline"])
            )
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
