"""Exercise Focus from the same Streamlit entry point as Classic."""

from pathlib import Path

import pytest

from tests.studio_visual_helpers import action, focus_data, quote_values, studio_html

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture
def entrypoint():
    return AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    ).run()


def _focus(app):
    return app.toggle(key="studio_focus_enabled").set_value(True).run()


def _text(app):
    elements = (*app.caption, *app.markdown, *app.info, *app.error)
    return "\n".join(item.value for item in elements)


def test_classic_default_and_focus_opt_in(entrypoint):
    assert entrypoint.title[0].value == "LCOE Scenario Lab"
    assert entrypoint.metric[0].value == "£83.46/MWh"
    app = _focus(entrypoint)
    assert not app.exception
    assert 'aria-label="LCONRG Focus"' in studio_html(app)
    assert quote_values(app)[0] == "£86.79/MWh"
    assert "Pinned comparator: CCGT / Reference" in _text(app)
    assert not any(slider.key == "base_fuel_slider" for slider in app.slider)
    app.toggle(key="studio_focus_enabled").set_value(False).run()
    assert app.title[0].value == "LCOE Scenario Lab"
    assert app.metric[0].value == "£83.46/MWh"
    assert "studio-mast" not in studio_html(app)


def test_selection_preserves_pin_until_an_explicit_pin_action(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("engines").run()
    assert not app.exception
    assert "Pinned comparator: CCGT / Reference" in _text(app)
    assert "Discount rates differ" in _text(app)
    comparison = focus_data(app)["comparison"]
    assert [row[0] for row in comparison[:3]] == ["Onshore wind", "CCGT", "Gas engines"]
    assert comparison[2][2] == "Selected"
    assert app.selectbox(key="studio_technology").value == "engines"
    assert "Pinned comparator: CCGT / Reference" in _text(app)
    app.button(key="studio_pin_selected").click().run()
    assert "Pinned comparator: Gas engines / Reference" in _text(app)
    app.selectbox(key="studio_technology").select("ccgt").run()
    app.selectbox(key="studio_scenario").select("gas-shock").run()
    assert quote_values(app)[0] == "£98.53/MWh"
    assert "Pinned comparator: Gas engines / Reference" in _text(app)
    assert focus_data(app)["scenario"] == "Gas shock"


def test_missing_invalid_and_unsupported_states(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("other-basis").run()
    assert quote_values(app)
    assert "Pinned peer delta withheld" in focus_data(app)["quotes"][0]["note"]
    assert any(
        row[2] == "Monetary basis not comparable"
        for row in focus_data(app)["comparison"]
    )
    assert app.button(key="studio_pin_selected").proto.disabled

    app.selectbox(key="studio_scenario").select("gas-shock").run()
    app.selectbox(key="studio_technology").select("engines").run()
    assert not quote_values(app)
    assert "Invalid: Lifetime discounted generation" in _text(app)
    assert app.button(key="studio_pin_selected").proto.disabled
    app.selectbox(key="studio_technology").select("onshore-wind").run()
    assert not quote_values(app)
    assert "Not loaded: no case was supplied" in _text(app)
    assert "Pinned comparator: CCGT / Reference" in _text(app)


def test_stale_component_events_are_rejected_after_case_change(entrypoint):
    app = _focus(entrypoint)
    context = focus_data(app)["context"]
    app.selectbox(key="studio_technology").select("engines").run()
    action(app, "shift", context=context, driver="gas", value="25")
    assert not app.exception
    assert "Case changed" in focus_data(app)["error"]
    assert app.session_state.studio_workspace.current.number == 0


def test_wind_breakdown_omits_nonapplicable_costs_without_rounding_engine(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("onshore-wind").run()
    assert not app.exception
    assert quote_values(app) == ["£51.01/MWh", "£0.50/MWh", "£145.91/kW/year"]
    lcoe, dispatch, fixed = focus_data(app)["quotes"]
    assert dispatch["parts"] == [["Variable O&M", 0.5]]
    assert dict(fixed["parts"])["Annualised CAPEX"] == pytest.approx(115.9119)
    assert dict(fixed["parts"])["Fixed O&M"] == pytest.approx(30)
    assert not {"Fuel", "Carbon emissions", "CO₂ transport and storage"}.intersection(
        dict(lcoe["parts"])
    )
    active = app.session_state.studio_active
    cashflows = app.session_state.studio_working.cases[active].result.annual_cashflows
    assert "carbon_transport_storage_gbp" in cashflows
    assert sum(cashflows["capital_gbp"]) > 0


def test_unpriced_but_applicable_fuel_stays_visible(entrypoint):
    app = _focus(entrypoint)
    action(app, "shift", driver="gas", value="-100")
    assert not app.exception
    parts = dict(focus_data(app)["quotes"][1]["parts"])
    assert parts["Fuel"] == 0
    assert "CO₂ transport and storage" not in parts


def test_focus_component_reuses_native_matrix(entrypoint):
    app = _focus(entrypoint)
    action(app, "matrix")
    assert not app.exception
    assert app.radio(key="studio_view").value == "Matrix"
    assert not focus_data(app)


def test_component_cannot_edit_a_driver_outside_its_scope(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("onshore-wind").run()
    action(app, "shift", driver="gas", value="25")
    assert not app.exception
    assert app.session_state.studio_workspace.current.number == 0
    assert quote_values(app)[0] == "£51.01/MWh"
