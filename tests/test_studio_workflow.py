"""Exercise the full Focus import, live edit and evidence path."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from lconrg_app.evaluation import ValidCase
from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, WIND
from lconrg_app.portfolio import CaseKey, ScenarioId, TechnologyId
from tests.studio_visual_helpers import quote_values, studio_quotes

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


def _assumption(app, value):
    return (
        next(control for control in app.radio if control.label == "Assumption")
        .set_value(value)
        .run()
    )


def _shift(app, value):
    control = next(
        control
        for control in app.text_input
        if control.label.startswith("All-year shift (%) · ")
    )
    control.set_value(value)
    return (
        next(button for button in app.button if button.label == "Apply").click().run()
    )


def _button(app, key):
    return app.button(key=key).click().run()


def test_shared_curve_then_case_load_undo_and_evidence(focus):
    scope = (CaseKey(CCGT, REFERENCE), CaseKey(ENGINES, REFERENCE))
    assert quote_values(focus)[0] == "£86.79/MWh"
    _shift(focus, "25")
    assert not focus.exception
    assert quote_values(focus)[0] == "£98.53/MWh"
    workspace = focus.session_state["studio_workspace"]
    assert workspace.current.changed_keys == scope
    wind_key = CaseKey(WIND, REFERENCE)
    assert workspace.current.cases[wind_key].result.lcoe_gbp_per_mwh == (
        workspace.pinned.cases[wind_key].result.lcoe_gbp_per_mwh
    )

    _assumption(focus, "load")
    _shift(focus, "-20")
    assert not focus.exception
    assert quote_values(focus)[0] == "£102.90/MWh"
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
    assert quote_values(focus)[0] == "£98.53/MWh"


def test_bad_load_draft_preserves_revision_and_result(focus):
    _assumption(focus, "load")
    _shift(focus, "-100")
    assert not focus.exception
    assert quote_values(focus)[0] == "£86.79/MWh"
    assert any(entry.value.startswith("Working revision 0") for entry in focus.caption)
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
    assert quote_values(focus)[0] == "£86.79/MWh"
    control = next(
        box
        for box in focus.selectbox
        if box.label == "Market CSV — demo-tech__central.json"
    )
    control.select("gas.csv").run()
    _button(focus, "studio_stage_import")
    assert not focus.exception
    assert quote_values(focus)[0] == "£86.79/MWh"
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


def test_exact_year_entry_without_drag_and_rebase_undo(focus):
    assert not focus.slider
    _shift(focus, "25")
    active = CaseKey(CCGT, REFERENCE)
    workspace = focus.session_state["studio_workspace"]
    assert quote_values(focus)[0] == "£98.53/MWh"
    _button(focus, "studio_rebase")
    assert workspace.pricing_baseline.cases[
        active
    ].result.lcoe_gbp_per_mwh == pytest.approx(98.5316584)
    _input(focus, "Exact year value (£/MWh of fuel (HHV))").set_value(45.0)
    next(b for b in focus.button if b.label == "Apply selected year").click().run()
    assert not focus.exception
    values = workspace.current.cases[
        active
    ].effective_inputs.scenario.fuel_price_gbp_per_mwh
    assert values[2030] == 45.0 and values[2031] == 34.5
    _button(focus, "studio_undo")
    assert quote_values(focus)[0] == "£98.53/MWh"
    _button(focus, "studio_reset")
    assert quote_values(focus)[0] == "£86.79/MWh"
    _button(focus, "studio_undo")
    assert quote_values(focus)[0] == "£98.53/MWh"
    assert "Pinned comparator: CCGT / Reference" in " ".join(
        entry.value for entry in focus.caption
    )


def test_native_metric_context_and_portable_recovery(focus):
    labels = [label for label, _ in studio_quotes(focus)]
    assert labels == [
        "Whole-life cost · LCOE",
        "Dispatch cost · SRMC",
        "Annualised fixed cost",
    ]
    _shift(focus, "25")
    _button(focus, "studio_rebase")
    _assumption(focus, "carbon")
    focus.selectbox(key="studio_delivery_period").select(2032).run()
    _button(focus, "studio_prepare_draft")
    raw = focus.session_state["studio_draft_download"]
    separate = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    ).run()
    separate.toggle(key="studio_focus_enabled").set_value(True).run()
    assert quote_values(separate)[0] == "£86.79/MWh"
    assert "studio_draft_download" not in separate.session_state
    separate.file_uploader(key="studio_draft_upload").set_value(
        ("local-draft.json", raw, "application/json")
    ).run()
    _button(separate, "studio_restore_draft")
    assert not separate.exception
    assert quote_values(separate)[0] == "£98.53/MWh"
    assert separate.selectbox(key="studio_delivery_period").value == 2032
    assert next(r for r in separate.radio if r.label == "Assumption").value == "carbon"
    assert separate.button(key="studio_undo").proto.disabled


def test_frozen_brief_receives_delivery_year_and_pricing_baseline(focus):
    _shift(focus, "25")
    focus.selectbox(key="studio_delivery_period").select(2032).run()
    focus.radio(key="studio_view").set_value("Brief").run()
    _button(focus, "studio_brief_freeze")
    assert not focus.exception and not focus.error
    frozen = focus.session_state["studio_brief_frozen"]
    details = frozen.details()
    assert details["delivery_year"] == 2032
    assert details["pricing_revision"] == 0
