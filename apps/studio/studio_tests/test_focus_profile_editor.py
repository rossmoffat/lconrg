"""Native assumption editor and atomic workspace editing tests."""

import pytest

from lconrg_app.evaluation import ValidCase
from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, example_portfolio
from lconrg_app.portfolio import CaseKey
from lconrg_app.revisions import (
    LoadProfileEdit,
    LoadRangeShift,
    PriceProfileEdit,
    PriceRangeShift,
    Workspace,
    driver_values,
)

CCGT_REFERENCE = CaseKey(CCGT, REFERENCE)
ENGINES_REFERENCE = CaseKey(ENGINES, REFERENCE)


@pytest.fixture
def workspace():
    return Workspace(example_portfolio(), fuelled_technologies={CCGT, ENGINES})


def _profile(workspace, key, driver):
    result = workspace.current.cases[key]
    assert isinstance(result, ValidCase)
    return driver_values(result.effective_inputs, driver)


def test_exact_price_grid_edits_commit_once_for_every_eligible_case(workspace):
    opening = {
        key: _profile(workspace, key, "gas")
        for key in (CCGT_REFERENCE, ENGINES_REFERENCE)
    }
    command = PriceProfileEdit(REFERENCE, "gas", ((2030, 33), (2032, 39)))
    assert workspace.apply(command)
    assert workspace.current.number == 1
    assert set(workspace.current.changed_keys) == opening.keys()
    for key, before in opening.items():
        assert _profile(workspace, key, "gas") == before | {2030: 33, 2032: 39}
    assert workspace.undo()
    for key, before in opening.items():
        assert _profile(workspace, key, "gas") == before


def test_load_table_is_case_local_and_invalid_row_aborts_whole_edit(workspace):
    ccgt = _profile(workspace, CCGT_REFERENCE, "load")
    engines = _profile(workspace, ENGINES_REFERENCE, "load")
    assert not workspace.apply(
        LoadProfileEdit(CCGT_REFERENCE, ((2030, 0.51), (2032, 1.2)))
    )
    assert workspace.current.number == 0
    assert _profile(workspace, CCGT_REFERENCE, "load") == ccgt
    assert workspace.apply(
        LoadProfileEdit(CCGT_REFERENCE, ((2030, 0.51), (2032, 0.48)))
    )
    assert _profile(workspace, CCGT_REFERENCE, "load") == ccgt | {
        2030: 0.51,
        2032: 0.48,
    }
    assert _profile(workspace, ENGINES_REFERENCE, "load") == engines


def test_range_shifts_locked_values_while_other_working_years_remain(workspace):
    before = _profile(workspace, CCGT_REFERENCE, "gas")
    assert workspace.apply(PriceProfileEdit(REFERENCE, "gas", ((2030, 33), (2032, 39))))
    assert workspace.apply(PriceRangeShift(REFERENCE, "gas", 2031, 2033, 1.2))
    during = _profile(workspace, CCGT_REFERENCE, "gas")
    assert during == before | {2030: 33} | {
        year: before[year] * 1.2 for year in range(2031, 2034)
    }
    assert not workspace.apply(PriceRangeShift(REFERENCE, "gas", 2020, 2032, 1.2))
    assert _profile(workspace, CCGT_REFERENCE, "gas") == during
    load = _profile(workspace, CCGT_REFERENCE, "load")
    assert workspace.apply(LoadRangeShift(CCGT_REFERENCE, 2030, 2039, 0.9))
    assert _profile(workspace, CCGT_REFERENCE, "load") == load | {
        year: load[year] * 0.9 for year in range(2030, 2040)
    }


def test_component_scope_and_server_shift_validation(workspace):
    pytest.importorskip("streamlit")
    from lconrg_app.focus_component import driver_payload, validated_edit

    case = workspace.current.cases[CCGT_REFERENCE]
    assert isinstance(case, ValidCase)
    labels = {CCGT: "CCGT", ENGINES: "Gas engines"}
    payload = driver_payload(
        case,
        case,
        (CCGT_REFERENCE, ENGINES_REFERENCE),
        lambda key: f"{labels[key.technology_id]} / Reference",
    )
    assert payload["load"]["scope"] == "Affects CCGT only (in Reference)."
    assert payload["gas"]["scope"] == (
        "Shared market curve — changing this updates both CCGT and Gas engines "
        "(in Reference)."
    )
    with pytest.raises(ValueError, match="Enter a percentage shift before applying"):
        validated_edit({"kind": "shift", "driver": "gas", "value": " "}, case)
    with pytest.raises(ValueError, match="900"):
        validated_edit({"kind": "shift", "driver": "gas", "value": 10_000}, case)


_UI = """
import streamlit as st
from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, example_portfolio
from lconrg_app.focus_profile_editor import render_profile_edits
from lconrg_app.portfolio import CaseKey
from lconrg_app.revisions import Workspace
key = CaseKey(CCGT, REFERENCE)
if 'workspace' not in st.session_state:
    st.session_state.workspace = Workspace(
        example_portfolio(), fuelled_technologies={CCGT, ENGINES}
    )
workspace = st.session_state.workspace
pricing = workspace.pricing_baseline
current = workspace.current
def edit(command):
    workspace.apply(command)
    st.rerun()
def undo():
    workspace.undo()
    st.rerun()
render_profile_edits(
    current.cases[key], pricing.cases[key], revision_number=current.number,
    epoch='fixture', driver='gas', on_edit=edit,
    method=METHOD, scope='Updates CCGT and gas engines in Reference.',
    affected_cases={'CCGT': (2030, 2054), 'Gas engines': (2032, 2054),
                    'Incomplete peer': None},
    on_undo=undo, can_undo=workspace.can_undo,
)
"""


def _button(app, label):
    return next(item for item in app.button if item.label == label)


def test_native_range_form_limits_edit_to_requested_years():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(_UI.replace("METHOD", repr("range"))).run()
    assert not app.exception
    app.selectbox[0].select(2032)
    app.selectbox[1].select(2034).run()
    assert app.number_input[0].label == "Gas price (£/MWh HHV)"
    assert any("3 years (2032–2034)" in entry.value for entry in app.caption)
    assert any(
        "CCGT: 2032–2034 · Gas engines: 2032–2034" in entry.value
        for entry in app.caption
    )
    assert any(
        "Year coverage unconfirmed: Incomplete peer" in entry.value
        for entry in app.caption
    )
    assert app.session_state.workspace.current.number == 0
    app.radio[0].set_value("Percentage shift").run()
    assert app.number_input[0].label == "Shift from baseline (%)"
    app.radio[0].set_value("Flat value").run()
    app.number_input[0].set_value(-5.0)
    _button(app, "Apply to range").click().run()
    assert not app.exception
    ws = app.session_state.workspace
    assert ws.current.number == 1
    assert _profile(ws, CCGT_REFERENCE, "gas")[2032] == -5.0
    case = ws.current.cases[CCGT_REFERENCE]
    assert isinstance(case, ValidCase)
    assert case.result.annual_cashflows.loc[2032, "fuel_gbp"] < 0
    assert _profile(ws, CCGT_REFERENCE, "gas")[2030] == 28.0


def test_native_grid_submits_edits_as_a_single_revision():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(_UI.replace("METHOD", repr("annual"))).run()
    grid_key = "studio_profile_fixture_ccgt:reference:gas:0_grid"
    app.session_state[grid_key] = {
        "edited_rows": {0: {"Working": 31.0}, 2: {"Working": 36.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert any("2 years (2030, 2032)" in entry.value for entry in app.caption)
    assert any(
        "CCGT: 2030, 2032 · Gas engines: 2032" in entry.value for entry in app.caption
    )
    assert app.session_state.workspace.current.number == 0
    _button(app, "Apply table edits").click().run()
    assert not app.exception
    ws = app.session_state.workspace
    assert ws.current.number == 1
    assert _profile(ws, CCGT_REFERENCE, "gas")[2030] == 31.0
    assert _profile(ws, CCGT_REFERENCE, "gas")[2032] == 36.0
    _button(app, "Undo last change").click().run()
    assert _profile(ws, CCGT_REFERENCE, "gas")[2030] == 28.0


@pytest.mark.parametrize("state_change", [None, "technology", "revision", "view"])
def test_component_edit_callback_commits_once_before_render(
    workspace, monkeypatch, state_change
):
    pytest.importorskip("streamlit")
    from lconrg_app import focus
    from lconrg_app.focus_component import FOCUS_KEY

    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    active = workspace.current.cases[CCGT_REFERENCE]
    context = ["preview", str(CCGT), str(REFERENCE), 0, 0]
    data = {"context": context, "drivers": {"gas": {}}}
    action = {
        "context": context,
        "nonce": "one edit",
        "kind": "shift",
        "driver": "gas",
        "value": "+10",
    }
    state = State(
        {
            FOCUS_KEY: {"action": action},
            "studio_workspace": workspace,
            "studio_working": workspace.current,
            "studio_widget_epoch": "preview",
            "studio_widget_ack": None,
            "studio_view": "Focus",
            "studio_focus_enabled": True,
            "studio_technology": CCGT,
            "studio_scenario": REFERENCE,
        }
    )
    monkeypatch.setattr(focus.st, "session_state", state)

    def unexpected_rerun():
        pytest.fail("The callback should use the incoming Streamlit rerun.")

    monkeypatch.setattr(focus.st, "rerun", unexpected_rerun)
    if state_change == "technology":
        state.studio_technology = ENGINES
    elif state_change == "revision":
        assert workspace.apply(PriceProfileEdit(REFERENCE, "gas", ((2030, 42),)))
    elif state_change == "view":
        state.studio_view = "Brief"

    previous = workspace.current.number
    focus._apply_component_edit(data, workspace, active)
    focus._dispatch_widget_action(action, data, workspace, active)
    assert state.studio_widget_ack == action["nonce"]
    if state_change is None:
        assert state.studio_widget_error is None
        assert workspace.current.number == previous + 1
        assert state.studio_working.number == workspace.current.number
        assert set(workspace.current.changed_keys) == {
            CCGT_REFERENCE,
            ENGINES_REFERENCE,
        }
    else:
        assert "Case changed" in state.studio_widget_error
        assert workspace.current.number == previous
