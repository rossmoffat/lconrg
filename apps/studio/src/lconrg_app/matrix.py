"""Native comparisons for an evaluated Studio workspace and its pricing baseline."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TypeVar

import pandas as pd
import streamlit as st

from lconrg import ComparisonMeasure, describe_finance

from .evaluation import CaseEvaluation, InvalidCase, ValidCase
from .focus_attribution import display_delta
from .focus_metrics import focus_metrics
from .portfolio import CaseKey, ScenarioId, TechnologyId
from .revisions import Revision
from .studio_finance import (
    comparable,
    comparison_decision,
    nominal_rate,
    price_basis,
    result_discount_label,
)

_MEASURES = ("LCOE", "SRMC", "Annualised fixed cost")
_INDEXED = "Inflation-linked tariff"
_FLAT = "Flat nominal tariff"
_DUAL = (_INDEXED, _FLAT)
_SORTS = ("Lowest first", "Highest first")
_DESNZ_CENTRAL = ScenarioId("2030-central")
_DESNZ_GAS_LOAD_SCENARIOS = {"2030-low-load", "2030-high-load"}
_DESNZ_CENTRAL_ONLY_TECHS = {
    "onshore-wind",
    "fixed-offshore-wind",
    "large-scale-solar",
}
_INSPECT_KEYS = ("studio_matrix_technology", "studio_matrix_scenario")
_COMPACT_CSS = """
<style>
.st-key-studio_matrix_compact, .st-key-studio_matrix_detail_toggle {
    display: none !important;
}
@media (max-width: 640px) {
    .st-key-studio_matrix_compact, .st-key-studio_matrix_detail_toggle {
        display: flex !important;
    }
    .st-key-studio_matrix_default_table { display: none !important; }
}
</style>
"""


@dataclass(frozen=True)
class _Cell:
    label: str
    value: float | None
    baseline: float | None
    change: float | None
    rate: float | None
    status: str


_LabelId = TypeVar("_LabelId", bound=str)


def _display_names(names: Mapping[_LabelId, str]) -> dict[_LabelId, str]:
    counts = Counter(names.values())
    return {
        key: (label if counts[label] == 1 else f"{label} ({key})")
        for key, label in names.items()
    }


def _metric(case: ValidCase, measure: str, year: int | None) -> float | None:
    if measure in _DUAL:
        pair = case.result.tariffs
        if pair is None:
            return None
        if measure == _INDEXED:
            return pair.inflation_linked_gbp_per_mwh
        return pair.flat_nominal_gbp_per_mwh
    if measure == "LCOE":
        return case.result.lcoe_gbp_per_mwh
    if measure == "Annualised fixed cost":
        return case.result.annualised_fixed_cost_gbp_per_kw_year
    return focus_metrics(case, year).srmc


_POLICY_MEASURES = {
    "LCOE": ComparisonMeasure.LCOE,
    "Annualised fixed cost": ComparisonMeasure.FIXED_COST,
    "SRMC": ComparisonMeasure.SRMC,
    _INDEXED: ComparisonMeasure.INDEXED_TARIFF,
    _FLAT: ComparisonMeasure.FLAT_TARIFF,
}


def _measure_comparable(
    first: ValidCase, second: ValidCase, measure: str, year: int | None = None
) -> bool:
    return comparable(first, second, _POLICY_MEASURES[measure], year)


def _has_basis(case: ValidCase, measure: str, year: int | None) -> bool:
    return _measure_comparable(case, case, measure, year)


def _anchor(
    preferred: CaseEvaluation | None,
    revision: Revision,
    scenario: ScenarioId,
    measure: str,
    year: int | None = None,
) -> ValidCase | None:
    if isinstance(preferred, ValidCase) and _has_basis(preferred, measure, year):
        return preferred
    return next(
        (
            cell
            for key, cell in revision.cases.items()
            if key.scenario_id == scenario
            and isinstance(cell, ValidCase)
            and _has_basis(cell, measure, year)
        ),
        None,
    )


@dataclass(frozen=True)
class _Comparison:
    working: Revision
    pricing: Revision
    anchor: ValidCase | None
    measure: str
    year: int | None
    is_desnz: bool

    @property
    def unit(self) -> str:
        return "£/kW/year" if self.measure == "Annualised fixed cost" else "£/MWh"

    def sparse(self, key: CaseKey) -> bool:
        if (
            not self.is_desnz
            or key.scenario_id not in _DESNZ_GAS_LOAD_SCENARIOS
            or key.technology_id not in _DESNZ_CENTRAL_ONLY_TECHS
        ):
            return False
        central = CaseKey(key.technology_id, _DESNZ_CENTRAL)
        return isinstance(self.working.cases.get(central), ValidCase) and not any(
            item.technology_id == key.technology_id
            and item.scenario_id != _DESNZ_CENTRAL
            for item in self.working.cases
        )

    def cell(self, key: CaseKey, label: str) -> _Cell:
        current = self.working.cases.get(key)
        if not isinstance(current, ValidCase):
            status = (
                "Invalid"
                if isinstance(current, InvalidCase)
                else "Not modelled for this gas-load scenario"
                if self.sparse(key)
                else "Not loaded"
            )
            return _Cell(label, None, None, None, None, status)
        own_basis = comparison_decision(
            current, current, _POLICY_MEASURES[self.measure], self.year
        )
        if not own_basis.comparable:
            status = "Basis not established"
            if "metric_unavailable" in own_basis.reasons:
                status = (
                    "No confirmed pair for this case"
                    if self.measure in _DUAL
                    else "No net generation in period"
                )
            return _Cell(label, None, None, None, None, status)
        if self.anchor is None or not _measure_comparable(
            self.anchor, current, self.measure, self.year
        ):
            return _Cell(label, None, None, None, None, "Not comparable on this basis")

        value = _metric(current, self.measure, self.year)
        if value is None or not isfinite(value):
            return _Cell(label, None, None, None, None, "No net generation in period")
        prior = self.pricing.cases.get(key)
        baseline = (
            _metric(prior, self.measure, self.year)
            if isinstance(prior, ValidCase)
            and _measure_comparable(prior, current, self.measure, self.year)
            else None
        )
        change = None if baseline is None else display_delta(value, baseline)
        return _Cell(label, value, baseline, change, nominal_rate(current), "")


def _ordered(cells: Sequence[_Cell], *, descending: bool) -> list[_Cell]:
    available = sorted(
        (cell for cell in cells if cell.value is not None),
        key=lambda cell: cell.value if cell.value is not None else 0.0,
        reverse=descending,
    )
    return [*available, *(cell for cell in cells if cell.value is None)]


def _set_inspection(key: CaseKey) -> None:
    st.session_state[_INSPECT_KEYS[0]] = key.technology_id
    st.session_state[_INSPECT_KEYS[1]] = key.scenario_id


def _controls(
    active: CaseKey,
    technologies: Mapping[TechnologyId, str],
    scenarios: Mapping[ScenarioId, str],
    *,
    dual: bool = False,
) -> tuple[str, bool, ScenarioId]:
    if st.session_state.get("studio_matrix_source") != active or (
        st.session_state.get(_INSPECT_KEYS[1]) not in scenarios
        or st.session_state.get(_INSPECT_KEYS[0]) not in technologies
    ):
        st.session_state["studio_matrix_source"] = active
        _set_inspection(
            CaseKey(
                active.technology_id
                if active.technology_id in technologies
                else next(iter(technologies)),
                active.scenario_id
                if active.scenario_id in scenarios
                else next(iter(scenarios)),
            )
        )

    metric, scenario_control, order_control = st.columns(3, gap="small")
    with metric:
        options = (*_MEASURES, *_DUAL) if dual else _MEASURES
        if st.session_state.get("studio_matrix_focus_metric") not in options:
            st.session_state.pop("studio_matrix_focus_metric", None)
        measure = st.radio("Cost measure", options, key="studio_matrix_focus_metric")
    with scenario_control:
        scenario = st.selectbox(
            "Matrix scenario",
            list(scenarios),
            index=None,
            format_func=scenarios.__getitem__,
            key=_INSPECT_KEYS[1],
        )
    with order_control:
        order = st.selectbox("Matrix cost order", _SORTS, key="studio_matrix_order")
    return measure, order == _SORTS[1], scenario or active.scenario_id


def _format(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+,.2f}" if signed else f"{value:,.2f}"


def _show_ranked(comparison: _Comparison, cells: Sequence[_Cell]) -> None:
    st.subheader("Selected-scenario comparison")
    if comparison.anchor is None:
        st.info(
            "No available case is eligible for this measure and delivery selection."
        )
    elif comparison.measure not in _DUAL:
        st.text(price_basis(comparison.anchor) or "Basis not established")
    if comparison.measure == "SRMC":
        st.caption(
            f"SRMC delivery period: {comparison.year}."
            if comparison.year is not None
            else "SRMC uses the first six operating years of each case."
        )
    st.caption(
        "Cost ranking only; dispatchability and investment merit are not ranked."
    )
    if comparison.anchor is not None and comparison.measure in _DUAL:
        anchor = comparison.anchor
        terms = describe_finance(anchor.effective_inputs, anchor.result)
        pair = anchor.result.tariffs
        if pair is not None:
            basis = (
                pair.reporting_price_date
                if comparison.measure == _INDEXED
                else "nominal"
            )
            st.caption(
                f"Tariff basis: {basis} · valuation date: {terms.valuation_date}."
            )
    if len({round(cell.rate, 10) for cell in cells if cell.rate is not None}) > 1:
        st.caption("Ranked cases use different discount rates.")
    st.html(_COMPACT_CSS)
    with st.container(key="studio_matrix_compact"):
        for cell in cells:
            result = (
                f"£{cell.value:,.2f}{comparison.unit.removeprefix('£')}"
                if cell.value is not None
                else cell.status
            )
            st.text(f"{cell.label} · {result}")
    with st.container(key="studio_matrix_detail_toggle"):
        details = st.checkbox(
            "Show detailed comparison columns", key="studio_matrix_detail_columns"
        )
    table_key = "studio_matrix_full_table" if details else "studio_matrix_default_table"
    with st.container(key=table_key):
        rows = [
            (
                cell.label,
                _format(cell.baseline),
                cell.status or _format(cell.value),
                _format(cell.change, signed=True),
            )
            for cell in cells
        ]
        st.table(
            pd.DataFrame(
                rows,
                columns=[
                    "Technology",
                    f"Baseline ({comparison.unit})",
                    "Working",
                    "Change",
                ],
            ),
            border="horizontal",
        )
        st.caption("— means no comparable baseline or result is available.")


def _inspect(
    comparison: _Comparison,
    selected: CaseKey,
    name: str,
) -> None:
    st.subheader("Selected Matrix case")
    st.text(name)
    result = comparison.working.cases.get(selected)
    if not isinstance(result, ValidCase):
        if isinstance(result, InvalidCase):
            st.text(f"Invalid: {result.error}")
        elif comparison.sparse(selected):
            st.text("Not modelled for this gas-load scenario")
            st.button(
                "View central case",
                key="studio_matrix_view_central",
                on_click=_set_inspection,
                args=(CaseKey(selected.technology_id, _DESNZ_CENTRAL),),
            )
        else:
            st.text("Not loaded for this technology and scenario.")
        return
    value = _metric(result, comparison.measure, comparison.year)
    title = (
        "Levelised cost of electricity"
        if comparison.measure == "LCOE"
        else comparison.measure
    )
    if value is None:
        st.info(
            "No confirmed pair for this case."
            if comparison.measure in _DUAL
            else "No net generation in the selected delivery period."
        )
    else:
        st.metric(title, f"£{value:,.2f}{comparison.unit.removeprefix('£')}")
    terms = describe_finance(result.effective_inputs, result.result)
    st.caption(
        f"Valuation date {terms.valuation_date} · "
        f"Discount rate {result_discount_label(result)}."
    )


def _show_grid(
    comparison: _Comparison,
    technologies: Mapping[TechnologyId, str],
    scenarios: Mapping[ScenarioId, str],
) -> None:
    rows = []
    for technology_id, name in technologies.items():
        row = [name]
        for scenario_id in scenarios:
            cell = comparison.cell(CaseKey(technology_id, scenario_id), name)
            row.append(cell.status or _format(cell.value))
        rows.append(row)
    unit = comparison.unit
    measure = comparison.measure
    st.caption(
        f"Full scenario grid · working {measure} ({unit}) where comparable. "
        "Scroll the grid for more columns."
    )
    columns = ["Technology", *scenarios.values()]
    if columns.count("Technology") > 1:
        columns[0] = "Technology (row)"
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")


def render_matrix(
    revision: Revision,
    active: CaseKey,
    technology_labels: Mapping[TechnologyId, str],
    scenario_labels: Mapping[ScenarioId, str],
    *,
    comparison: str | None = None,
    pricing: Revision | None = None,
    delivery_year: int | None = None,
    is_desnz: bool = False,
) -> CaseKey:
    """Compare a working revision while keeping sparse inspection local."""
    st.header("Technology × scenario matrix")
    baseline = pricing if pricing is not None else revision
    st.caption(
        f"Working revision R{revision.number:02d} · "
        f"locked pricing baseline R{baseline.number:02d}"
    )
    if comparison is not None:
        st.text(f"Comparison benchmark: {comparison}")
    if not technology_labels or not scenario_labels:
        st.info("Load at least one technology and scenario to compare.")
        return active

    technologies = _display_names(technology_labels)
    scenarios = _display_names(scenario_labels)
    dual = any(
        isinstance(item, ValidCase) and item.result.tariffs is not None
        for item in revision.cases.values()
    )
    measure, descending, scenario = _controls(
        active, technologies, scenarios, dual=dual
    )
    pending = st.session_state[_INSPECT_KEYS[0]]
    preferred = (
        revision.cases.get(CaseKey(pending, scenario))
        if pending in technologies
        else None
    )
    view = _Comparison(
        revision,
        baseline,
        _anchor(preferred, revision, scenario, measure, delivery_year),
        measure,
        delivery_year,
        is_desnz,
    )
    rows = [
        view.cell(CaseKey(key, scenario), name) for key, name in technologies.items()
    ]
    _show_ranked(view, _ordered(rows, descending=descending))

    technology = st.selectbox(
        "Inspect technology",
        list(technologies),
        index=None,
        format_func=technologies.__getitem__,
        key=_INSPECT_KEYS[0],
    )
    if technology is None:
        return active
    selected = CaseKey(technology, scenario)
    _inspect(view, selected, f"{technologies[technology]} / {scenarios[scenario]}")
    if st.checkbox("Show full scenario grid", key="studio_matrix_grid"):
        _show_grid(view, technologies, scenarios)
    if isinstance(revision.cases.get(selected), ValidCase):
        # Mark the submitted value, not the formerly supplied active case:
        # the next rerun can be a second real widget change, not a no-op sync.
        st.session_state["studio_matrix_source"] = selected
        return selected
    return active
