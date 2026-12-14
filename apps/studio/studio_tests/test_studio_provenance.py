"""Verify native Studio sample loading and source context from the app entry point."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.focus_sources import load_desnz_sample
from lconrg_app.studio_finance import comparable, price_basis


def _app():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    ).run()
    return app.toggle(key="studio_focus_enabled").set_value(True).run()


def _captions(app):
    return [item.value for item in app.caption]


def test_curated_desnz_dataset_has_expected_cases_and_real_basis():
    sample = load_desnz_sample()
    assert len(sample.portfolio.keys()) == 15
    assert len(sample.fuelled) == 4
    first = sample.portfolio.keys()[0]
    case = evaluate_case(sample.portfolio, first)
    assert isinstance(case, ValidCase)
    assert case.result.lcoe_gbp_per_mwh == pytest.approx(141.2039, abs=0.0001)
    assert price_basis(case) == "Real 2024 GBP per net MWh"
    assert comparable(case, case)
    assert sample.sources[first].market_name == "gas-and-traded-carbon-2024-gbp.csv"


def test_opening_source_desnz_button_and_matrix_have_one_comparator():
    app = _app()
    assert "Data source: Built-in opening example" in _captions(app)
    assert (
        "Monetary basis example" not in app.selectbox(key="studio_technology").options
    )
    app.button(key="studio_load_desnz").click().run(timeout=10)
    assert not app.exception
    assert "Data source: DESNZ sample data" in _captions(app)
    assert len(app.selectbox(key="studio_technology").options) == 7
    assert app.selectbox(key="studio_technology").value == "gas-ccgt"
    assert app.selectbox(key="studio_scenario").value == "2030-central"
    assert "Model Inputs & Calculation Basis" in [item.label for item in app.expander]
    assert not app.button(key="studio_pin_selected").proto.disabled
    app.radio(key="studio_view").set_value("Matrix").run()
    assert not app.exception
    pin = next(item.value for item in app.text if "Comparison benchmark:" in item.value)
    assert pin.count("Comparison benchmark:") == 1
    assert app.metric[0].value == "£141.20/MWh"


def test_sample_requires_confirmation_when_working_revision_has_edits():
    app = _app()
    app.session_state.studio_workspace.rebase()
    app.session_state.studio_working = app.session_state.studio_workspace.current
    app.button(key="studio_load_desnz").click().run()
    assert "Data source: Built-in opening example" in _captions(app)
    assert any(
        "will replace the current portfolio" in item.value for item in app.warning
    )
    next(
        item
        for item in app.button
        if item.label == "Replace workspace with DESNZ sample"
    ).click().run(timeout=10)
    assert "Data source: DESNZ sample data" in _captions(app)


def test_desnz_cases_accept_exact_shared_real_prices():
    from lconrg_app.revisions import PriceProfileEdit, Workspace, driver_values

    sample = load_desnz_sample()
    workspace = Workspace(sample.portfolio, fuelled_technologies=sample.fuelled)
    base = sample.portfolio.keys()[0]
    assert workspace.apply(PriceProfileEdit(base.scenario_id, "gas", ((2030, 31.0),)))
    current = workspace.current
    assert len(current.changed_keys) == 4
    for key in current.changed_keys:
        case = current.cases[key]
        assert isinstance(case, ValidCase)
        assert driver_values(case.effective_inputs, "gas")[2030] == 31.0


def test_studio_widget_declares_monetary_basis_near_the_headline():
    from studio_tests.studio_visual_helpers import focus_data

    app = _app()
    assert focus_data(app)["price_basis_short"] == "Nominal GBP"
    assert "Data & sources" in {item.proto.popover.label for item in app.get("popover")}
    app.button(key="studio_load_desnz").click().run(timeout=10)
    assert focus_data(app)["price_basis_short"] == "Real 2024 GBP"
    assert app.button(key="studio_load_desnz").label == "Reload DESNZ sample data"


def test_portable_draft_restores_desnz_case_provenance_and_money_basis():
    from studio_tests.studio_visual_helpers import action, focus_data, quote_values

    app = _app()
    app.button(key="studio_load_desnz").click().run(timeout=10)
    action(app, "shift", driver="gas", value="10")
    assert quote_values(app)[0] == "£145.51/MWh"
    app.button(key="studio_prepare_draft").click().run()
    data = app.session_state.studio_draft_download

    restored = _app()
    restored.file_uploader(key="studio_draft_upload").set_value(
        ("working-draft.json", data, "application/json")
    ).run()
    restored.button(key="studio_restore_draft").click().run(timeout=10)
    assert not restored.exception
    assert "Data source: DESNZ sample data" in _captions(restored)
    assert restored.selectbox(key="studio_technology").value == "gas-ccgt"
    assert focus_data(restored)["price_basis_short"] == "Real 2024 GBP"
    assert quote_values(restored)[0] == "£145.51/MWh"
    origins = restored.session_state.studio_sources
    assert any(
        source.market_name == "gas-and-traded-carbon-2024-gbp.csv"
        for source in origins.values()
    )
