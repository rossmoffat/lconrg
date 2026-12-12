"""Exercise the full Focus import, live edit and evidence path."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from lconrg_app.evaluation import ValidCase
from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, WIND
from lconrg_app.portfolio import CaseKey, ScenarioId, TechnologyId

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture
def focus():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    ).run()
    return app.toggle(key="studio_focus_enabled").set_value(True).run()


def _input(app, label):
    return next(control for control in app.number_input if control.label == label)


def _button(app, key):
    return app.button(key=key).click().run()


def test_shared_curve_then_case_load_undo_and_evidence(focus):
    scope = (CaseKey(CCGT, REFERENCE), CaseKey(ENGINES, REFERENCE))
    assert focus.metric[0].value == "£86.79/MWh"
    _input(focus, "Gas curve multiplier (%)").set_value(125.0).run()
    assert not focus.exception
    assert focus.metric[0].value == "£98.53/MWh"
    workspace = focus.session_state["studio_workspace"]
    assert workspace.current.changed_keys == scope
    wind_key = CaseKey(WIND, REFERENCE)
    assert workspace.current.cases[wind_key].result.lcoe_gbp_per_mwh == (
        workspace.pinned.cases[wind_key].result.lcoe_gbp_per_mwh
    )

    _input(focus, "Operating load factor (%)").set_value(48.0).run()
    assert not focus.exception
    assert focus.metric[0].value == "£102.90/MWh"
    assert workspace.current.changed_keys == scope[:1]
    assert "Pinned comparator: CCGT / Reference" in " ".join(
        entry.value for entry in focus.caption
    )
    focus.checkbox(key="studio_show_evidence").check().run()
    assert not focus.exception
    assert "Evidence from working revision 2" in [c.value for c in focus.caption]
    assert any(
        "£3.10bn → £2.94bn" in item.value and "35.74 → 28.59 TWh" in item.value
        for item in focus.caption
    )
    focus.checkbox(key="studio_show_ledger").check().run()
    ledger = next(
        frame.value
        for frame in focus.dataframe
        if ("discounted_cost_gbp" in frame.value.columns)
    )
    assert ledger["discounted_cost_gbp"].sum() == pytest.approx(2_942_030_276.377402)
    assert ledger["discounted_generation_mwh"].sum() == pytest.approx(
        28_591_935.410624094
    )
    assert (
        ledger["annual_lcoe_gbp_per_mwh"].loc[2028]
        != (ledger["annual_lcoe_gbp_per_mwh"].loc[2028])
    )
    assert not focus.exception
    _button(focus, "studio_undo")
    assert focus.metric[0].value == "£98.53/MWh"


def test_bad_load_draft_preserves_revision_and_result(focus):
    _input(focus, "Operating load factor (%)").set_value(0.0).run()
    assert not focus.exception
    assert focus.metric[0].value == "£86.79/MWh"
    assert "Working revision 0" in [entry.value for entry in focus.caption]
    assert any("Lifetime discounted generation" in item.value for item in focus.error)


def _case_json(market=None):
    scenario = {"load_factor": 0.6}
    if market is not None:
        scenario["market_data_csv"] = market
    return json.dumps(
        {
            "plant": {
                "capacity_mw": 100,
                "efficiency": 0.5,
                "start_year": 2030,
                "lifetime_years": 2,
                "capital_cost_gbp": {"2029": 100000000},
            },
            "scenario": scenario,
            "financial": {
                "base_year": 2029,
                "discount_rate": 0.08,
                "inflation_rate": 0.0,
                "price_base_year": 2029,
                "price_basis": "nominal",
            },
        }
    ).encode()


def _uploads(app, items: Sequence[tuple[str, bytes, str]]) -> None:
    app.file_uploader(key="studio_files").set_value(list(items)).run()


def test_partial_import_requires_binding_and_explicit_clean_commit(focus):
    _uploads(
        focus,
        [
            ("demo-tech__central.json", _case_json("gas.csv"), "application/json"),
            ("bad-case__central.json", b"{}", "application/json"),
            (
                "gas.csv",
                (
                    b"year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
                    b"2030,nominal,,25\n2031,nominal,,30\n"
                ),
                "text/csv",
            ),
        ],
    )
    _button(focus, "studio_stage_import")
    assert any("needs an explicit CSV binding" in item.value for item in focus.error)
    assert focus.metric[0].value == "£86.79/MWh"
    control = next(
        box
        for box in focus.selectbox
        if box.label == "Market CSV — demo-tech__central.json"
    )
    control.select("gas.csv").run()
    _button(focus, "studio_stage_import")
    assert not focus.exception
    assert focus.metric[0].value == "£86.79/MWh"
    assert focus.button(key="studio_load_import").proto.disabled
    ready = next(m for m in focus.multiselect if m.label == "Ready cases to load")
    key = CaseKey(TechnologyId("demo-tech"), ScenarioId("central"))
    ready.set_value([key]).run()
    _button(focus, "studio_load_import")
    assert not focus.exception
    assert focus.selectbox(key="studio_technology").value == "demo-tech"
    workspace = focus.session_state["studio_workspace"]
    loaded = workspace.current.cases[key]
    assert isinstance(loaded, ValidCase)
    fuel = loaded.effective_inputs.scenario.fuel_price_gbp_per_mwh
    assert fuel[2030] == 25.0
    assert set(workspace.current.cases) == {key}
    focus.checkbox(key="studio_show_evidence").check().run()
    effective = next(f.value for f in focus.dataframe if "Input" in f.value)
    assert (
        effective.set_index("Input").loc["Gas input source", "Effective value"]
        == "Market CSV gas.csv"
    )


def test_slider_updates_exact_input_without_replacing_pin(focus):
    focus.slider(key="studio_gas_reference_slider").set_value(125.0).run()
    assert not focus.exception
    assert _input(focus, "Gas curve multiplier (%)").value == 125.0
    assert focus.metric[0].value == "£98.53/MWh"
    assert "Pinned comparator: CCGT / Reference" in " ".join(
        entry.value for entry in focus.caption
    )
