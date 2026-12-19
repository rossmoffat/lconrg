"""Bridge the Focus component to the authoritative Python pricing workspace."""

from collections.abc import Callable
from math import isfinite
from pathlib import Path
from typing import Any, Literal, TypedDict

import streamlit as st

from .evaluation import ValidCase
from .focus_metrics import operating_years
from .portfolio import CaseKey, ScenarioId, TechnologyId
from .revisions import (
    Edit,
    LoadShift,
    LoadYearEdit,
    PriceShift,
    PriceYearEdit,
    driver_values,
    input_terms,
)

FOCUS_KEY = "studio_focus_widget"
_ASSETS = Path(__file__).with_name("focus_widget")
DRIVERS: dict[Literal["gas", "carbon", "load"], tuple[str, str, str]] = {
    "gas": ("Gas price", "£/MWh of fuel (HHV)", "fuel_price_gbp_per_mwh"),
    "carbon": ("Carbon price", "£/tCO₂", "carbon_price_gbp_per_tonne"),
    "load": ("Load factor", "% of available hours", ""),
}


def mount_focus(data: dict[str, Any], on_action: Callable[[], None]) -> object:
    """Use Streamlit's supported, shadow-isolated component API."""
    # Isolation defaults to true on both 1.51 and the locked Streamlit.
    draw = st.components.v2.component(
        "lconrg_focus",
        html=(
            '<div class="focus-widget"></div>'
            '<p class="focus-announcement" role="status" aria-live="polite" '
            'aria-atomic="true"></p>'
        ),
        css=(_ASSETS / "focus.css").read_text(encoding="utf-8"),
        js=(_ASSETS / "focus.js").read_text(encoding="utf-8"),
    )
    return draw(data=data, key=FOCUS_KEY, on_action_change=on_action).get("action")


class DriverCurve(TypedDict):
    """One editable driver and its displayed annual values."""

    kind: str
    label: str
    unit: str
    scope: str
    terms: str
    rows: list[list[float]]


def driver_payload(
    active: ValidCase,
    baseline: ValidCase,
    fuelled_pairs: tuple[CaseKey, ...],
    label: Callable[[CaseKey], str],
    *,
    technology_label: Callable[[TechnologyId], str] | None = None,
    scenario_label: Callable[[ScenarioId], str] | None = None,
) -> dict[str, DriverCurve]:
    """Send display curves and scope, never a copy of the calculation engine."""
    fuelled = active.key in fuelled_pairs
    payload: dict[str, DriverCurve] = {}
    for kind, (title, unit, field) in DRIVERS.items():
        if kind != "load" and not fuelled:
            continue
        before = driver_values(baseline.effective_inputs, kind)
        working = driver_values(active.effective_inputs, kind)
        scale = 100 if kind == "load" else 1
        tech = (
            technology_label(active.key.technology_id)
            if technology_label
            else label(active.key).partition(" / ")[0]
        )
        scenario = (
            scenario_label(active.key.scenario_id)
            if scenario_label
            else label(active.key).partition(" / ")[2]
        )
        suffix = f" (in {scenario})" if scenario else ""
        scope = f"Affects {tech} only{suffix}."
        terms = ""
        if field:
            names = list(
                dict.fromkeys(
                    technology_label(pair.technology_id)
                    if technology_label
                    else label(pair).partition(" / ")[0]
                    for pair in fuelled_pairs
                )
            )
            affected = _affected_technologies(names)
            scope = f"Shared market curve — changing this updates {affected}{suffix}."
            mode, ref = input_terms(active.effective_inputs, field)
            terms = f"{mode.capitalize()} {ref if ref is not None else ''}".strip()
        payload[kind] = {
            "kind": kind,
            "label": title,
            "unit": unit,
            "scope": scope,
            "terms": terms,
            "rows": [
                [year, before[year] * scale, val * scale]
                for year, val in sorted(working.items())
            ],
        }
    return payload


def _affected_technologies(names: list[str]) -> str:
    if len(names) == 2:
        return f"both {names[0]} and {names[1]}"
    if len(names) > 2:
        return ", ".join(names[:-1]) + f", and {names[-1]}"
    return names[0]


def _edit_number(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError("Enter a number.")
    if isinstance(raw, str) and len(raw) > 64:
        raise ValueError("Enter a shorter number.")
    try:
        value = float(raw)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Enter a finite number.") from exc
    if not isfinite(value):
        raise ValueError("Enter a finite number.")
    return value


def _shift_multiplier(raw: object) -> float:
    if raw is None or isinstance(raw, str) and not raw.strip():
        raise ValueError("Enter a percentage shift before applying.")
    value = _edit_number(raw)
    if not -100 <= value <= 900:
        raise ValueError("Enter a percentage shift between −100% and +900%.")
    return 1 + value / 100


def validated_edit(action: dict[str, Any], active: ValidCase) -> Edit:
    """Translate a validated component action into an existing revision command."""
    kind = action.get("driver")
    raw = action.get("value")
    if action["kind"] == "shift":
        factor = _shift_multiplier(raw)
        if kind == "load":
            return LoadShift(active.key, factor)
        if kind in ("gas", "carbon"):
            return PriceShift(active.key.scenario_id, kind, factor)
    elif action["kind"] == "year":
        value = _edit_number(raw)
        year = action.get("year")
        if type(year) is not int or year not in operating_years(active):
            raise ValueError("Select an operating year for this asset.")
        if kind == "load":
            if not 0 <= value <= 100:
                raise ValueError("Enter a load factor from 0% to 100%.")
            return LoadYearEdit(active.key, year, value / 100)
        if kind in ("gas", "carbon"):
            return PriceYearEdit(active.key.scenario_id, kind, year, value)
    raise ValueError("This assumption cannot be edited.")
