"""Read a sealed Brief as a historical record without evaluating its inputs."""

from datetime import date
from math import fsum, isclose, isfinite
from typing import Any

from lconrg import LIFECYCLE_COSTS, MAX_YEAR, MIN_YEAR, MONETARY_INPUTS

from .snapshot import (
    FOCUS_SCHEMA_VERSION,
    HistoricalSnapshot,
    _check_focus_context,
    _check_metadata,
    _portable_case,
    _read_envelope,
)

_COSTS = tuple(MONETARY_INPUTS)
_OPERATING_COSTS = MONETARY_INPUTS.keys() - set(LIFECYCLE_COSTS)
_REQUIRED = {
    "year",
    "capacity_mw",
    "generation_mwh",
    "discount_factor",
    "total_cost_gbp",
    "discounted_cost_gbp",
    "discounted_generation_mwh",
    "annual_lcoe_gbp_per_mwh",
    *_OPERATING_COSTS,
}
_ANNUAL = {"price_basis", "price_base_year", "nominal_discount_rate"}
_DATED = {"payment_date_ordinal", "period_fraction"}
_OPTIONAL = _ANNUAL | _DATED | set(LIFECYCLE_COSTS) | {"index_multiplier"}


def _number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _reconcile(stored: float, expected: float, *, scale: float = 1.0) -> None:
    if not isfinite(expected) or not isclose(
        stored, expected, rel_tol=1e-10, abs_tol=1e-10 * scale
    ):
        raise ValueError("Frozen ledger and totals do not reconcile.")


def _ledger_column_value(name: str, value: object) -> bool:
    if name == "price_basis":
        return value == "nominal"
    if name == "annual_lcoe_gbp_per_mwh" and value is None:
        return True
    return _number(value)


def _ledger_rows(ledger: object, start: int, end: int) -> list[dict[str, Any]]:
    if not isinstance(ledger, dict) or ledger.keys() != {"columns", "rows"}:
        raise ValueError("Invalid frozen ledger.")
    columns, raw = ledger["columns"], ledger["rows"]
    if (
        not isinstance(columns, list)
        or any(not isinstance(name, str) for name in columns)
        or len(set(columns)) != len(columns)
        or not _REQUIRED <= set(columns) <= _REQUIRED | _OPTIONAL
    ):
        raise ValueError("Invalid frozen ledger columns.")
    if not isinstance(raw, list) or not 0 < len(raw) <= MAX_YEAR - MIN_YEAR + 1:
        raise ValueError("Invalid frozen ledger size.")
    rows = []
    for values in raw:
        if not isinstance(values, list) or len(values) != len(columns):
            raise ValueError("Invalid frozen ledger row.")
        row = dict(zip(columns, values, strict=True))
        if not all(_ledger_column_value(name, value) for name, value in row.items()):
            raise ValueError("Invalid frozen ledger cell.")
        rows.append(row)
    years = [row["year"] for row in rows]
    if (
        any(type(year) is not int for year in years)
        or not MIN_YEAR <= years[0] <= start <= end <= years[-1] <= MAX_YEAR
        or years != list(range(years[0], years[-1] + 1))
    ):
        raise ValueError("Invalid frozen ledger year coverage.")

    return rows


def _check_ledger(stored: dict[str, Any], start: int, end: int) -> None:
    rows = _ledger_rows(stored["ledger"], start, end)
    costs = [name for name in _COSTS if name in rows[0]]
    components = stored["components"]
    if (
        not isinstance(components, dict)
        or components.keys() != set(costs)
        or not all(_number(value) for value in components.values())
    ):
        raise ValueError("Invalid frozen cost components.")
    for row in rows:
        gen, disc = row["generation_mwh"], row["discount_factor"]
        fraction = row.get("period_fraction", 1.0)
        if gen < 0 or row["capacity_mw"] < 0 or disc <= 0 or not 0 < fraction <= 1:
            raise ValueError("Invalid frozen ledger quantities.")
        amounts = [row[name] for name in costs]
        _reconcile(row["total_cost_gbp"], fsum(amounts), scale=max(map(abs, amounts)))
        _reconcile(row["discounted_cost_gbp"], row["total_cost_gbp"] * disc)
        _reconcile(row["discounted_generation_mwh"], gen * disc)
        if (row["annual_lcoe_gbp_per_mwh"] is None) != (gen == 0):
            raise ValueError("Invalid frozen annual cost.")

    net = fsum(row["discounted_generation_mwh"] for row in rows)
    capacity = (
        fsum(
            row["capacity_mw"]
            * row["discount_factor"]
            * row.get("period_fraction", 1.0)
            for row in rows
        )
        * 1000
    )
    if net <= 0 or capacity <= 0 or not isfinite(capacity):
        raise ValueError("Frozen ledger has no usable generation or capacity.")
    pv_cost = fsum(row["discounted_cost_gbp"] for row in rows)
    _reconcile(
        stored["lcoe"],
        pv_cost / net,
        scale=fsum(abs(row["discounted_cost_gbp"] / net) for row in rows),
    )
    _reconcile(
        stored["annualised_fixed_cost"],
        fsum(
            (row["capital_gbp"] + row["fixed_opex_gbp"]) * row["discount_factor"]
            for row in rows
        )
        / capacity,
    )
    for name in costs:
        amounts = [row[name] * row["discount_factor"] / net for row in rows]
        _reconcile(components[name], fsum(amounts), scale=fsum(map(abs, amounts)))
    spread_cost = components["capital_gbp"] + fsum(
        fsum(row[name] for name in costs if name != "capital_gbp")
        * row["discount_factor"]
        / net
        for row in rows
        if not row["generation_mwh"]
    )
    for row in rows:
        if gen := row["generation_mwh"]:
            _reconcile(
                row["annual_lcoe_gbp_per_mwh"],
                fsum(row[name] for name in costs if name != "capital_gbp") / gen
                + spread_cost,
            )


def _check_result(line: dict[str, Any]) -> None:
    case = _portable_case(line)
    stored = line["result"]
    keys = {"lcoe", "annualised_fixed_cost", "components", "ledger"}
    if (
        not isinstance(stored, dict)
        or not keys <= stored.keys() <= keys | {"tariffs"}
        or not _number(stored["lcoe"])
        or not _number(stored["annualised_fixed_cost"])
    ):
        raise ValueError("Invalid frozen result fields.")
    if "tariffs" in stored:
        pair = stored["tariffs"]
        if (
            not isinstance(pair, dict)
            or pair.keys()
            != {"flat_nominal", "inflation_linked", "reporting_price_date"}
            or not _number(pair["flat_nominal"])
            or not _number(pair["inflation_linked"])
        ):
            raise ValueError("Invalid frozen tariffs.")
        period = pair["reporting_price_date"]
        if not isinstance(period, str) or len(period) not in (4, 7):
            raise ValueError("Invalid frozen tariff reporting period.")
        parsed = date.fromisoformat(period + ("-01-01" if len(period) == 4 else "-01"))
        if not MIN_YEAR <= parsed.year <= MAX_YEAR:
            raise ValueError("Invalid frozen tariff reporting period.")
        _reconcile(pair["flat_nominal"], stored["lcoe"])
    start = case.plant.start_year
    _check_ledger(stored, start, start + case.plant.lifetime_years - 1)


def load_historical_snapshot(data: bytes) -> HistoricalSnapshot:
    """Check the historical record's integrity while preserving its original bytes."""
    try:
        envelope, digest = _read_envelope(data)
        payload = envelope["payload"]
        _check_metadata(payload, installed_engine=False)
        active, comparator = payload["active"], payload["comparator"]
        _check_result(active)
        if comparator is not None:
            _check_result(comparator)
        if payload["comparison"] != "withheld" and (
            payload["comparison"] != "comparable" or comparator is None
        ):
            raise ValueError("Invalid frozen comparison state.")
        if payload["schema"] == FOCUS_SCHEMA_VERSION:
            anchor = payload["pricing_baseline"]
            _check_result(anchor)
            _check_focus_context(payload, active, anchor)
        return HistoricalSnapshot(data, digest)
    except (
        TypeError,
        OverflowError,
        RecursionError,
        UnicodeError,
        AttributeError,
    ) as exc:
        raise ValueError(f"Invalid historical Studio snapshot. {exc}") from exc
