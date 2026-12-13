"""Native controls and read-only curves for Focus's scoped assumptions."""

from collections.abc import Callable
from hashlib import sha256
from inspect import signature
from math import isclose, isfinite
from typing import Literal

import altair as alt
import pandas as pd
import streamlit as st

from .evaluation import CaseEvaluation, ValidCase
from .portfolio import CaseKey
from .revisions import (
    Edit,
    LoadShift,
    LoadYearEdit,
    PriceShift,
    PriceYearEdit,
    Revision,
    driver_values,
    input_terms,
)
from .studio_style import scope_chip

Driver = Literal["gas", "carbon", "load"]
_LABELS = {"gas": "Gas price", "carbon": "Carbon price", "load": "Load factor"}
_UNITS = {
    "gas": "£/MWh of fuel (HHV)",
    "carbon": "£/tCO₂",
    "load": "% of available hours",
}
_FIELDS = {"gas": "fuel_price_gbp_per_mwh", "carbon": "carbon_price_gbp_per_tonne"}


def _readout(values: dict[int, float], *, scale: float) -> str:
    lo, hi = min(values.values()) * scale, max(values.values()) * scale
    return f"{lo:,.2f}" if isclose(lo, hi) else f"{lo:,.2f}–{hi:,.2f}"


def _chart(
    baseline: dict[int, float], working: dict[int, float], driver: Driver
) -> None:
    scale = 100 if driver == "load" else 1
    source = pd.DataFrame(
        [
            {"Year": year, "Value": value * scale, "Curve": label}
            for label, values in (("Pricing baseline", baseline), ("Working", working))
            for year, value in values.items()
        ]
    )
    chart = (
        alt.Chart(source)
        .mark_line(point=len(working) <= 8)
        .encode(
            x=alt.X(
                "Year:Q",
                scale=alt.Scale(zero=False, nice=False),
                axis=alt.Axis(labelAngle=0, labelOverlap=True, format="d", tickCount=6),
            ),
            y=alt.Y("Value:Q", title=_UNITS[driver], scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Curve:N",
                scale=alt.Scale(
                    domain=["Pricing baseline", "Working"],
                    range=["#718d7f", "#13654f"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            strokeDash=alt.StrokeDash(
                "Curve:N",
                scale=alt.Scale(
                    domain=["Pricing baseline", "Working"], range=[[5, 3], [1, 0]]
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Year:Q", format="d"),
                "Curve:N",
                alt.Tooltip("Value:Q", format=",.2f"),
            ],
        )
        .properties(height=142, background="transparent")
        .configure_axis(
            gridColor="#cbd6cd",
            labelColor="#4f635b",
            titleColor="#4f635b",
            domain=False,
            tickColor="#cbd6cd",
            labelLimit=84,
        )
        .configure_legend(labelColor="#4f635b")
        .configure_view(stroke=None)
    )
    if "width" in signature(st.altair_chart).parameters:
        st.altair_chart(chart, width="stretch", theme=None)
    else:
        st.altair_chart(chart, use_container_width=True, theme=None)
    frame = source.pivot(index="Year", columns="Curve", values="Value")
    with st.expander("Annual values table"):
        st.dataframe(frame, width="stretch")


def _all_years(
    driver: Driver,
    case: ValidCase,
    key: str,
    apply: Callable[[Edit], None],
) -> None:
    with st.form(key=f"{key}_all_years", border=False):
        input_col, button_col = st.columns(
            [2, 1], gap="small", vertical_alignment="bottom"
        )
        with input_col:
            value = st.text_input(
                f"All-year shift (%) · {_LABELS[driver]}",
                placeholder="e.g. +10 or -15",
                help="Scales every year of the locked pricing baseline, replacing "
                "any exact-year overrides. 35 means 35% above baseline.",
            )
        with button_col:
            submitted = st.form_submit_button("Apply", type="primary")
        if submitted:
            try:
                percentage = float(value)
                if not isfinite(percentage) or percentage < -100:
                    raise ValueError
            except ValueError:
                st.error(
                    "Enter a signed percentage of −100 or more, such as 35 or -10."
                )
                return
            multiplier = 1 + percentage / 100
            edit: Edit = (
                LoadShift(case.key, multiplier)
                if driver == "load"
                else PriceShift(case.key.scenario_id, driver, multiplier)
            )
            apply(edit)


def _year(
    driver: Driver,
    case: ValidCase,
    current: dict[int, float],
    key: str,
    apply: Callable[[Edit], None],
) -> None:
    year = st.selectbox("Operating year", sorted(current), key=f"{key}_year")
    if year is None:
        return
    with st.form(key=f"{key}_{year}_exact", border=False):
        if driver == "load":
            value = st.number_input(
                "Exact year value (% of available hours)",
                0.0,
                100.0,
                value=current[year] * 100,
                step=0.01,
                format="%.6f",
            )
            edit: Edit = LoadYearEdit(case.key, year, value / 100)
        else:
            value = st.number_input(
                f"Exact year value ({_UNITS[driver]})",
                value=current[year],
                step=0.01,
                format="%.6f",
            )
            edit = PriceYearEdit(case.key.scenario_id, driver, year, value)
        if st.form_submit_button("Apply selected year"):
            apply(edit)


def render_workbench(
    active: CaseEvaluation,
    baseline: ValidCase,
    revision: Revision,
    fuelled_pairs: tuple[CaseKey, ...],
    label: Callable[[CaseKey], str],
    apply: Callable[[Edit], None],
) -> None:
    """Edit one driver and show its pricing baseline and current annual profile."""
    if not isinstance(active, ValidCase):
        return
    available: tuple[Driver, ...] = (
        ("gas", "carbon", "load") if active.key in fuelled_pairs else ("load",)
    )
    identity = sha256(repr(active.key).encode()).hexdigest()[:16]
    preferred = st.session_state.get("studio_active_driver")
    driver_key = f"studio_assumption_{identity}"
    if (
        st.session_state.pop("studio_sync_driver", False)
        or driver_key not in st.session_state
    ):
        st.session_state[driver_key] = (
            preferred if preferred in available else available[0]
        )
    with st.container(key="studio_drivers"):
        driver = st.radio(
            "Assumption",
            available,
            format_func=_LABELS.__getitem__,
            horizontal=True,
            key=driver_key,
            label_visibility="collapsed",
        )
    st.session_state.studio_active_driver = driver
    before = driver_values(baseline.effective_inputs, driver)
    current = driver_values(active.effective_inputs, driver)
    scale = 100 if driver == "load" else 1
    with st.container(key="studio_driver_layout"):
        editor, figure = st.columns([1, 1.45], gap="small")
    with editor:
        st.caption(
            f"Pricing baseline {_readout(before, scale=scale)} · "
            f"Working {_readout(current, scale=scale)} {_UNITS[driver]}."
        )
        if driver == "load":
            scope_chip(f"Case only · {label(active.key)}.")
        else:
            names = ", ".join(label(pair) for pair in fuelled_pairs)
            mode, year = input_terms(active.effective_inputs, _FIELDS[driver])
            term = f"{mode} {year}" if year is not None else mode
            scope_chip(f"Shared · {names}.")
            st.caption(f"{term.capitalize()} · Exact edits affect the selected year.")
        identity = f"studio_edit_{identity}_{driver}_{revision.number}"
        _all_years(driver, active, identity, apply)
    with figure:
        _chart(before, current, driver)
    with st.expander("Edit individual years"):
        _year(driver, active, current, identity, apply)
