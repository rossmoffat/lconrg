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
    assert "Comparison benchmark: CCGT / Reference · £86.79/MWh" in _text(app)
    app.selectbox(key="studio_matrix_technology").select("engines").run()
    assert app.session_state.active.technology_id == "ccgt"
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
    assert "Comparison benchmark: CCGT / Reference · £86.79/MWh" in _text(app)
    assert any("Working revision R01" in item.value for item in app.caption)
    assert not app.exception


_DESNZ_SCRIPT = """
import streamlit as st
from lconrg_app.focus_sources import (
    DESNZ_SCENARIOS, DESNZ_TECHNOLOGIES, load_desnz_sample,
)
from lconrg_app.matrix import render_matrix
from lconrg_app.revisions import Workspace

if "book" not in st.session_state:
    loaded = load_desnz_sample()
    st.session_state.book = Workspace(
        loaded.portfolio, fuelled_technologies=loaded.fuelled,
    )
    st.session_state.active = loaded.portfolio.keys()[0]
book = st.session_state.book
active = st.session_state.active
st.session_state.active = render_matrix(
    book.current,
    active,
    DESNZ_TECHNOLOGIES,
    DESNZ_SCENARIOS,
    comparison="Gas CCGT / 2030 central load",
    pricing=book.pricing_baseline,
    delivery_year=2032,
    is_desnz=True,
)
"""


@pytest.mark.parametrize("order", ["scenario first", "technology first"])
def test_desnz_back_to_back_options_do_not_drop_selection(order):
    app = AppTest.from_string(_DESNZ_SCRIPT).run()
    scenario = "studio_matrix_scenario", "2030-low-load"
    tech = "studio_matrix_technology", "gas-reciprocating-engine"
    controls = (scenario, tech) if order == "scenario first" else (tech, scenario)
    for key, value in controls:
        app.selectbox(key=key).select(value).run()
    assert not app.exception
    assert app.session_state.active.technology_id == "gas-reciprocating-engine"
    assert app.session_state.active.scenario_id == "2030-low-load"
    assert app.metric[0].value == "£238.07/MWh"


def test_desnz_missing_inspection_preserves_ranking_and_working_case():
    app = AppTest.from_string(_DESNZ_SCRIPT).run()
    app.selectbox(key="studio_matrix_scenario").select("2030-low-load").run()
    prior = app.session_state.active
    app.selectbox(key="studio_matrix_technology").select("onshore-wind").run()
    assert not app.exception
    assert app.session_state.active == prior
    assert not app.metric
    assert "Not modelled for this gas-load scenario" in _text(app)
    for technology in ("Gas CCGT", "Gas reciprocating engine"):
        assert any(row.startswith(f"{technology} · £") for row in _text(app))
    app.button(key="studio_matrix_view_central").click().run()
    assert app.session_state.active.technology_id == "onshore-wind"
    assert app.session_state.active.scenario_id == "2030-central"
    assert app.metric[0].value == "£59.93/MWh"


def test_selected_metric_controls_table_grid_and_inspection():
    app = AppTest.from_string(_DESNZ_SCRIPT).run()
    assert not any("SRMC delivery period" in cap.value for cap in app.caption)
    app.radio(key="studio_matrix_focus_metric").set_value("SRMC").run()
    assert any("SRMC delivery period: 2032." in cap.value for cap in app.caption)
    rows = app.table[0].value.set_index("Technology")
    app.checkbox(key="studio_matrix_grid").check().run()
    grid = app.dataframe[0].value.set_index("Technology")
    assert rows.loc["Gas CCGT", "Working"] == grid.loc["Gas CCGT", "2030 central load"]
    assert app.metric[0].value == f"£{rows.loc['Gas CCGT', 'Working']}/MWh"
    assert any("working SRMC" in cap.value for cap in app.caption)
    app.radio(key="studio_matrix_focus_metric").set_value("Annualised fixed cost").run()
    assert not any("SRMC delivery period" in cap.value for cap in app.caption)
    assert app.metric[0].value.endswith("/kW/year")
    assert any("working Annualised fixed cost" in cap.value for cap in app.caption)


def test_matrix_can_select_each_tariff_without_ranking_an_unpriced_case():
    script = _SCRIPT.replace(
        'if "book" not in st.session_state:',
        """
from dataclasses import replace
from lconrg import Case
from lconrg_app.portfolio import Portfolio

def with_tariff_pair():
    base = example_portfolio(include_basis_fixture=True)
    inputs = {key: base.case_for(key) for key in base.keys()}
    case = inputs[STARTING_PAIR]
    inputs[STARTING_PAIR] = Case(
        case.plant, case.scenario,
        replace(case.financial, reporting_price_base_year=2024, inflation_rate=0.02),
    )
    return Portfolio(inputs)

if "book" not in st.session_state:""",
    ).replace(
        "        example_portfolio(include_basis_fixture=True),",
        "        with_tariff_pair(),",
    )
    app = AppTest.from_string(script).run()
    metric = app.radio(key="studio_matrix_focus_metric")
    metric.set_value("Inflation-linked tariff").run()
    assert not app.exception
    assert app.metric[0].label == "Inflation-linked tariff"
    indexed = app.metric[0].value
    assert any("No confirmed pair for this case" in value for value in _text(app))
    metric = app.radio(key="studio_matrix_focus_metric")
    metric.set_value("Flat nominal tariff").run()
    assert not app.exception
    assert app.metric[0].label == "Flat nominal tariff"
    assert app.metric[0].value != indexed
