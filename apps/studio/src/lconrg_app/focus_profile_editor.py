"""Native bulk editing underneath the officially supported Focus component."""

from collections.abc import Callable, Mapping, Sequence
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
BulkMethod = Literal["range", "annual"]
_METHOD_LABELS: dict[BulkMethod, str] = {
    "range": "Year range",
    "annual": "Annual values",
}
_RANGE_INPUTS: dict[Driver, str] = {
    "gas": "Gas price (£/MWh HHV)",
    "carbon": "Carbon price (£/tCO₂)",
    "load": "Load factor (%)",
}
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
    affected_cases: Mapping[str, tuple[int, int] | None]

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


def _year_span(years: Sequence[int]) -> str:
    ranges: list[tuple[int, int]] = []
    for year in sorted(set(years)):
        if ranges and year == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], year)
        else:
            ranges.append((year, year))
    return ", ".join(
        str(first) if first == last else f"{first}–{last}" for first, last in ranges
    )


def _preview_scope(context: _DriverContext, years: Sequence[int]) -> None:
    if not years:
        st.caption("No changes to apply.")
        return
    cases = {
        label: relevant
        for label, window in context.affected_cases.items()
        if window is not None
        and (relevant := [year for year in years if window[0] <= year <= window[1]])
    }
    st.caption(
        f"Before you apply · {len(years)} "
        f"{'year' if len(years) == 1 else 'years'} ({_year_span(years)}) · "
        f"{len(cases)} {'case' if len(cases) == 1 else 'cases'} "
        "with confirmed coverage."
    )
    if cases:
        st.caption(
            " · ".join(
                f"{label}: {_year_span(values)}" for label, values in cases.items()
            )
        )

    unknown = [
        label for label, window in context.affected_cases.items() if window is None
    ]
    if unknown:
        st.caption(
            f"Year coverage unconfirmed: {', '.join(unknown)}. "
            "These cases are checked by the model before an edit can be applied."
        )


def _apply_table(context: _DriverContext) -> None:
    st.caption(
        "Edit cells or paste a column into Working. "
        "The pricing baseline and year columns are read-only."
    )
    table = pd.DataFrame(
        [
            (year, context.baseline.get(year), value)
            for year, value in sorted(context.working.items())
        ],
        columns=["Year", "Pricing baseline", "Working"],
    )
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
                label=f"Working · {context.unit}",
                format="%.4f",
                required=True,
            ),
        },
        key=f"{context.target}_grid",
    )
    raw_changes = [
        (year, working)
        for year, working in edited[["Year", "Working"]].itertuples(
            index=False, name=None
        )
        if working != context.working[year]
    ]
    _preview_scope(context, [year for year, _ in raw_changes])
    if st.button(
        "Apply table edits",
        key=f"{context.target}_commit_table",
        disabled=not raw_changes,
        type="primary",
    ):
        try:
            values = tuple(
                (year, _exact_value(context.kind, working))
                for year, working in raw_changes
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            context.on_edit(_exact_edit(context, values))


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
    st.caption("Years outside the range are unchanged.")
    years = sorted(context.working)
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
    percent = method == "Percentage shift"
    _preview_scope(context, list(range(first, last + 1)))
    with st.form(f"{context.target}_range"):
        value = st.number_input(
            "Shift from baseline (%)" if percent else _RANGE_INPUTS[context.kind],
            value=None,
            key=f"{context.target}_range_{'shift' if percent else 'flat'}",
            help=(
                "Percent change from each year's locked pricing baseline."
                if percent
                else "Set the same input for every selected year."
            ),
        )
        submit = st.form_submit_button(
            "Apply to range",
            type="primary",
            disabled=first > last,
        )
    if first > last:
        st.error("Choose a To year on or after the From year.")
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
    method: BulkMethod,
    scope: str,
    affected_cases: Mapping[str, tuple[int, int] | None],
    on_undo: Callable[[], None],
    can_undo: bool,
    error: str | None = None,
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
        affected_cases,
    )
    with st.container(key="studio_profile_edits", border=True):
        st.html(
            f'<h3 id="studio-bulk-heading" tabindex="-1" data-method="{method}">'
            f"{context.label} · {_METHOD_LABELS[method]}</h3>"
        )
        st.caption(scope)
        st.write(
            f"**£{active.result.lcoe_gbp_per_mwh:,.2f}/MWh LCOE** "
            f"· Working R{revision_number:02d}"
        )
        if st.button("Undo last change", key="studio_bulk_undo", disabled=not can_undo):
            on_undo()
        if error:
            st.error(error)
        if method == "annual":
            _apply_table(context)
        else:
            _apply_range(context)
