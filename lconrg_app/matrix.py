"""Native Matrix review of the shared, evaluated Studio revision."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TypeVar

import pandas as pd
import streamlit as st

from .evaluation import CaseEvaluation, InvalidCase, ValidCase
from .portfolio import CaseKey, ScenarioId, TechnologyId
from .revisions import Revision
from .studio_finance import comparable, nominal_rate, price_basis


@dataclass(frozen=True)
class _Cell:
    label: str
    value: float | None
    rate: float | None
    status: str


_LabelId = TypeVar("_LabelId", bound=str)


def _display_names(names: Mapping[_LabelId, str]) -> dict[_LabelId, str]:
    counts = Counter(names.values())
    return {
        key: (label if counts[label] == 1 else f"{label} ({key})")
        for key, label in names.items()
    }


def _cell(label: str, result: CaseEvaluation | None, anchor: ValidCase | None) -> _Cell:
    if isinstance(result, InvalidCase):
        return _Cell(label, None, None, "Invalid")
    if not isinstance(result, ValidCase):
        return _Cell(label, None, None, "Not loaded")
    candidate_basis = price_basis(result)
    value = result.result.lcoe_gbp_per_mwh
    if candidate_basis is None or not isfinite(value):
        return _Cell(label, None, None, "Basis not established")
    if anchor is None or not comparable(anchor, result):
        return _Cell(label, None, None, "Not comparable to selected case")
    return _Cell(label, value, nominal_rate(result), "")


def _ordered(cells: Sequence[_Cell], *, descending: bool) -> list[_Cell]:
    available = sorted(
        (cell for cell in cells if cell.value is not None),
        key=lambda cell: cell.value if cell.value is not None else 0.0,
        reverse=descending,
    )
    return [*available, *(cell for cell in cells if cell.value is None)]


def _inspect(result: CaseEvaluation | None, name: str) -> None:
    st.subheader("Selected Matrix case")
    st.text(name)
    if not isinstance(result, ValidCase):
        message = (
            f"Invalid: {result.error}"
            if isinstance(result, InvalidCase)
            else "Not loaded for this technology and scenario."
        )
        st.text(message)
        return
    finance = result.effective_inputs.financial
    st.metric(
        "Levelised cost of electricity", f"£{result.result.lcoe_gbp_per_mwh:,.2f}/MWh"
    )
    st.text(price_basis(result) or "Basis not established; excluded from ranking.")
    st.caption(
        f"Discount base: {finance.base_year} · rate: {nominal_rate(result):.1%}."
    )


def render_matrix(
    revision: Revision,
    active: CaseKey,
    technology_labels: Mapping[TechnologyId, str],
    scenario_labels: Mapping[ScenarioId, str],
    *,
    comparison: str | None = None,
) -> CaseKey:
    """Inspect the shared revision without changing its pinned comparator."""
    st.header("Technology × scenario matrix")
    st.caption(f"Working revision {revision.number} · generation cost only")
    if comparison is not None:
        st.text(f"Pinned comparator: {comparison}")
    if not technology_labels or not scenario_labels:
        st.info("Load at least one technology and scenario to compare.")
        return active

    technologies = _display_names(technology_labels)
    scenarios = _display_names(scenario_labels)
    technology_default = (
        active.technology_id
        if active.technology_id in technologies
        else next(iter(technologies))
    )
    scenario_default = (
        active.scenario_id if active.scenario_id in scenarios else next(iter(scenarios))
    )
    if st.session_state.get("studio_matrix_source") != active or (
        st.session_state.get("studio_matrix_scenario") not in scenarios
        or st.session_state.get("studio_matrix_technology") not in technologies
    ):
        st.session_state["studio_matrix_source"] = active
        st.session_state["studio_matrix_scenario"] = scenario_default
        st.session_state["studio_matrix_technology"] = technology_default
    scenario = st.selectbox(
        "Matrix scenario",
        list(scenarios),
        index=None,
        format_func=scenarios.__getitem__,
        key="studio_matrix_scenario",
    )
    technology = st.selectbox(
        "Inspect technology",
        list(technologies),
        index=None,
        format_func=technologies.__getitem__,
        key="studio_matrix_technology",
    )
    if scenario is None or technology is None:
        return active

    selected = CaseKey(technology, scenario)
    result = revision.cases.get(selected)
    anchor = result if isinstance(result, ValidCase) else None
    basis = price_basis(anchor) if anchor is not None else None
    _inspect(result, f"{technologies[technology]} / {scenarios[scenario]}")
    st.subheader("Selected-scenario comparison")
    st.caption(
        "LCOE does not measure dispatchability, capacity value or investment merit."
    )
    order = st.selectbox(
        "Matrix cost order",
        ("Lowest first", "Highest first"),
        key="studio_matrix_order",
    )
    cells = [
        _cell(name, revision.cases.get(CaseKey(key, scenario)), anchor)
        for key, name in technologies.items()
    ]
    ordered = _ordered(cells, descending=order == "Highest first")
    if basis is None:
        st.info(
            "Select a valid case with a known financial basis to rank compatible costs."
        )
    else:
        st.text(basis)
    for cell in ordered:
        status = cell.status if cell.value is None else f"£{cell.value:,.2f}/MWh"
        st.text(f"{cell.label} · {status}")
    if len({round(cell.rate, 10) for cell in ordered if cell.rate is not None}) > 1:
        st.caption("Ranked cases use different discount rates.")

    if st.checkbox("Show full scenario grid", key="studio_matrix_grid"):
        _render_grid(revision, technologies, scenarios, anchor)
    return selected


def _render_grid(
    revision: Revision,
    technologies: Mapping[TechnologyId, str],
    scenarios: Mapping[ScenarioId, str],
    anchor: ValidCase | None,
) -> None:
    rows = []
    for tech_id, name in technologies.items():
        row = [name]
        for scenario_id in scenarios:
            cell = _cell(
                name, revision.cases.get(CaseKey(tech_id, scenario_id)), anchor
            )
            row.append(cell.status if cell.value is None else f"{cell.value:,.2f}")
        rows.append(row)
    st.caption(
        "Full scenario grid · £/MWh where comparable. Scroll the grid for more columns."
    )
    columns = ["Technology", *scenarios.values()]
    if columns.count("Technology") > 1:
        columns[0] = "Technology (row)"
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")
