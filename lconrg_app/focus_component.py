"""Bridge the Focus component to the authoritative Python pricing workspace."""

from collections.abc import Callable
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import streamlit as st

from .evaluation import ValidCase
from .focus_metrics import operating_years
from .portfolio import CaseKey
from .revisions import (
    Edit,
    LoadShift,
    LoadYearEdit,
    PriceShift,
    PriceYearEdit,
    driver_values,
    input_terms,
)

_ASSETS = Path(__file__).with_name("focus_widget")
DRIVERS: dict[Literal["gas", "carbon", "load"], tuple[str, str, str]] = {
    "gas": ("Gas price", "£/MWh of fuel (HHV)", "fuel_price_gbp_per_mwh"),
    "carbon": ("Carbon price", "£/tCO₂", "carbon_price_gbp_per_tonne"),
    "load": ("Load factor", "% of available hours", ""),
}


def _ignore() -> None:
    """Register the trigger; process it against the current model after mount."""


def mount_focus(data: dict[str, Any]) -> object:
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
    return draw(data=data, key="studio_focus_widget", on_action_change=_ignore).get(
        "action"
    )


def driver_payload(
    active: ValidCase,
    baseline: ValidCase,
    fuelled_pairs: tuple[CaseKey, ...],
    label: Callable[[CaseKey], str],
) -> dict[str, Any]:
    """Send display curves and scope, never a copy of the calculation engine."""
    fuelled = active.key in fuelled_pairs
    payload: dict[str, Any] = {}
    for kind, (title, unit, field) in DRIVERS.items():
        if kind != "load" and not fuelled:
            continue
        before = driver_values(baseline.effective_inputs, kind)
        working = driver_values(active.effective_inputs, kind)
        scale = 100 if kind == "load" else 1
        scope = f"Case only · {label(active.key)}"
        terms = ""
        if field:
            names = ", ".join(label(pair) for pair in fuelled_pairs)
            scope = f"Shared · {names}"
            mode, ref = input_terms(active.effective_inputs, field)
            terms = f"{mode.capitalize()} {ref if ref is not None else ''}".strip()
        payload[kind] = {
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


def validated_edit(action: dict[str, Any], active: ValidCase) -> Edit:
    """Translate a validated component action into an existing revision command."""
    kind = action.get("driver")
    value = _edit_number(action.get("value"))
    if action["kind"] == "shift":
        if value < -100:
            raise ValueError("Enter a shift of −100% or more.")
        factor = 1 + value / 100
        if kind == "load":
            return LoadShift(active.key, factor)
        if kind in ("gas", "carbon"):
            return PriceShift(active.key.scenario_id, kind, factor)
    elif action["kind"] == "year":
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
