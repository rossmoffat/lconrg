"""Native bulk editing underneath the officially supported Focus component."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal

import pandas as pd
import streamlit as st

from .evaluation import ValidCase
from .portfolio import CaseKey
from .revisions import (
    Edit,
    LoadProfileEdit,
    LoadRangeShift,
    PriceProfileEdit,
    PriceRangeShift,
    driver_values,
)

Driver = Literal["gas", "carbon", "load"]
_DRIVERS: dict[Driver, tuple[str, str, str]] = {
    "gas": ("Gas price", "£/MWh of fuel (HHV)", "fuel_price_gbp_per_mwh"),
    "carbon": ("Carbon price", "£/tCO₂", "carbon_price_gbp_per_tonne"),
    "load": ("Load factor", "% of available hours", ""),
}
_MAX_ABSOLUTE_PRICE = 10_000_000
_MAX_SHIFT = 900.0


@dataclass(frozen=True)
class _DriverContext:
    kind: Driver
    key: CaseKey
    baseline: dict[int, float]
    working: dict[int, float]
    target: str
    on_edit: Callable[[Edit], None]

    @property
    def label(self) -> str:
        return _DRIVERS[self.kind][0]

    @property
    def unit(self) -> str:
        return _DRIVERS[self.kind][1]


def _number(value: object, empty: str) -> float:
    if value is None:
        raise ValueError(empty)
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
        raise ValueError("Enter a finite number.")
    return float(value)


def _multiplier(value: object) -> float:
    shift = _number(value, "Enter a percentage shift before applying.")
    if not -100 <= shift <= _MAX_SHIFT:
        raise ValueError(
            f"Enter a percentage shift between −100% and +{_MAX_SHIFT:g}%."
        )
    return 1 + shift / 100


def _exact_value(kind: Driver, value: object) -> float:
    amount = _number(value, "Enter a value for every edited year.")
    if kind == "load":
        if not 0 <= amount <= 100:
            raise ValueError("Enter a load factor from 0% to 100%.")
        return amount / 100
    if abs(amount) > _MAX_ABSOLUTE_PRICE:
        raise ValueError(f"Prices must be within ±£{_MAX_ABSOLUTE_PRICE:,}.")
    return amount


def _exact_edit(context: _DriverContext, values: tuple[tuple[int, float], ...]) -> Edit:
    if context.kind == "load":
        return LoadProfileEdit(context.key, values)
    return PriceProfileEdit(context.key.scenario_id, context.kind, values)


def _apply_table(context: _DriverContext) -> None:
    with st.expander("Edit annual profile"):
        st.caption(
            "Edit or paste values into the Working column. "
            "The pricing baseline and year columns are read-only."
        )
        table = pd.DataFrame(
            [
                (year, context.baseline.get(year), value)
                for year, value in sorted(context.working.items())
            ],
            columns=["Year", "Pricing baseline", "Working"],
        )
        with st.form(f"{context.target}_table"):
            edited = st.data_editor(
                table,
                disabled=["Year", "Pricing baseline"],
                num_rows="fixed",
                hide_index=True,
                height=285,
                width="stretch",
                column_config={
                    "Year": st.column_config.NumberColumn(format="%d"),
                    "Pricing baseline": st.column_config.NumberColumn(format="%.4f"),
                    "Working": st.column_config.NumberColumn(
                        format="%.4f",
                        help=context.unit,
                        required=True,
                    ),
                },
                key=f"{context.target}_grid",
            )
            submit = st.form_submit_button("Apply table edits")
        if not submit:
            return
        try:
            values = tuple(
                (year, _exact_value(context.kind, working))
                for year, working in edited[["Year", "Working"]].itertuples(
                    index=False, name=None
                )
                if working != context.working[year]
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        if values:
            context.on_edit(_exact_edit(context, values))
        else:
            st.info("No annual values changed.")


def _range_edit(
    context: _DriverContext,
    first: int,
    last: int,
    method: str,
    value: float | None,
) -> Edit:
    if first > last:
        raise ValueError("Choose a To year on or after the From year.")
    if method == "Flat value":
        exact = _exact_value(context.kind, value)
        return _exact_edit(
            context, tuple((year, exact) for year in range(first, last + 1))
        )
    multiplier = _multiplier(value)
    if context.kind == "load":
        return LoadRangeShift(context.key, first, last, multiplier)
    return PriceRangeShift(
        context.key.scenario_id, context.kind, first, last, multiplier
    )


def _apply_range(context: _DriverContext) -> None:
    with st.expander("Edit a year range"):
        st.caption(
            f"Flat values use {context.unit}; percentage shifts use each year's "
            "locked price or load factor. Years outside the range are unchanged."
        )
        years = sorted(context.working)
        with st.form(f"{context.target}_range"):
            left, right = st.columns(2, gap="small")
            with left:
                first = st.selectbox("From year", years, key=f"{context.target}_from")
            with right:
                last = st.selectbox(
                    "To year", years, index=len(years) - 1, key=f"{context.target}_to"
                )
            method = st.radio(
                "Range edit method",
                ["Flat value", "Percentage shift"],
                horizontal=True,
                key=f"{context.target}_method",
            )
            value = st.number_input(
                "Range value or shift (%)",
                value=None,
                key=f"{context.target}_range_value",
            )
            submit = st.form_submit_button("Apply to range")
        if submit:
            try:
                change = _range_edit(context, first, last, method, value)
            except ValueError as exc:
                st.error(str(exc))
            else:
                context.on_edit(change)


def render_profile_edits(
    active: ValidCase,
    pricing: ValidCase,
    *,
    driver: Driver,
    epoch: str,
    revision_number: int,
    on_edit: Callable[[Edit], None],
) -> None:
    """Edit the selected driver in bulk without duplicating its Focus control."""
    key = active.key
    target = (
        f"studio_profile_{epoch}_{key.technology_id}:{key.scenario_id}"
        f":{driver}:{revision_number}"
    )
    current = active.effective_inputs
    before = pricing.effective_inputs
    scale = 100 if driver == "load" else 1
    context = _DriverContext(
        driver,
        key,
        {year: val * scale for year, val in driver_values(before, driver).items()},
        {year: val * scale for year, val in driver_values(current, driver).items()},
        target,
        on_edit,
    )
    with st.container(key="studio_profile_edits"):
        st.caption(f"Bulk edits · {context.label} · {context.unit}")
        _apply_table(context)
        _apply_range(context)
