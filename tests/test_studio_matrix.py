"""Matrix UI and comparison tests on an already evaluated Studio revision."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

_SCRIPT = """
import streamlit as st
from lconrg_app.focus_examples import (
    BASIS_CHECK, STARTING_PAIR, TECHNOLOGIES, SCENARIOS, example_portfolio,
)
from lconrg_app.matrix import render_matrix
from lconrg_app.revisions import Workspace, GasEdit

if "book" not in st.session_state:
    st.session_state.book = Workspace(
        example_portfolio(include_basis_fixture=True),
        fuelled_technologies={"ccgt", "engines"},
    )
    st.session_state.active = STARTING_PAIR
if st.button("Apply shared gas edit"):
    st.session_state.book.apply(GasEdit(STARTING_PAIR.scenario_id, 1.25))
if st.button("Return to base case"):
    st.session_state.active = STARTING_PAIR
active = st.session_state.active
selection = render_matrix(
    st.session_state.book.current,
    active,
    {**TECHNOLOGIES, BASIS_CHECK: "Monetary basis example"},
    SCENARIOS,
    comparison="CCGT / Reference · £86.79/MWh",
)
if active != selection:
    st.session_state.active = selection
    st.rerun()
"""


def _text(app):
    return [item.value for item in app.text]


def test_matrix_compares_one_scenario_by_default_and_preserves_selection():
    app = AppTest.from_string(_SCRIPT).run()
    assert not app.exception
    assert not app.dataframe
    assert app.metric[0].value == "£86.79/MWh"
    assert any("Basis not established" in value for value in _text(app))
    before = app.session_state.active
    entries = _text(app)
    wind = next(i for i, item in enumerate(entries) if item.startswith("Onshore wind"))
    ccgt = next(i for i, item in enumerate(entries) if item.startswith("CCGT ·"))
    assert wind < ccgt
    app.selectbox(key="studio_matrix_order").select("Highest first").run()
    assert not app.exception
    assert app.session_state.active == before
    entries = _text(app)
    wind = next(i for i, item in enumerate(entries) if item.startswith("Onshore wind"))
    ccgt = next(i for i, item in enumerate(entries) if item.startswith("CCGT ·"))
    assert wind > ccgt


def test_matrix_grid_distinguishes_unavailable_and_invalid_from_zero():
    app = AppTest.from_string(_SCRIPT).run()
    app.checkbox(key="studio_matrix_grid").check().run()
    assert not app.exception
    table = app.dataframe[0].value.set_index("Technology")
    assert table.loc["Onshore wind", "Gas shock"] == "Not loaded"
    assert table.loc["Gas engines", "Gas shock"] == "Invalid"
    assert table.loc["Monetary basis example", "Reference"] == "Basis not established"
    assert table.loc["CCGT", "Reference"] == "86.79"


def test_matrix_selection_drives_shared_case_without_moving_pinned_comparator():
    app = AppTest.from_string(_SCRIPT).run()
    app.selectbox(key="studio_matrix_scenario").select("gas-shock").run()
    assert app.session_state.active.scenario_id == "gas-shock"
    assert app.metric[0].value == "£98.53/MWh"
    assert "Pinned comparator: CCGT / Reference · £86.79/MWh" in _text(app)
    app.selectbox(key="studio_matrix_technology").select("engines").run()
    assert app.session_state.active.technology_id == "engines"
    assert not app.metric
    assert any(value.startswith("Invalid:") for value in _text(app))
    next(
        button for button in app.button if button.label == "Return to base case"
    ).click().run()
    assert app.session_state.active.technology_id == "ccgt"
    assert app.session_state.active.scenario_id == "reference"
    next(
        button for button in app.button if button.label == "Apply shared gas edit"
    ).click().run()
    assert app.metric[0].value == "£98.53/MWh"
    assert "Pinned comparator: CCGT / Reference · £86.79/MWh" in _text(app)
    assert any("Working revision 1" in item.value for item in app.caption)
    assert not app.exception
