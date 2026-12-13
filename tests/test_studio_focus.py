"""Exercise Focus from the same Streamlit entry point as Classic."""

from pathlib import Path

import pytest

from tests.studio_visual_helpers import quote_values, studio_html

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
    comparison = studio_html(app).split('class="studio-field"', 1)[1]
    assert comparison.index(">CCGT<") < comparison.index(">Gas engines<")
    assert comparison.index(">Onshore wind<") < comparison.index(">CCGT<")
    assert '<li class="selected"><span>Gas engines' in comparison
    assert "£/MWh" in comparison
    assert app.selectbox(key="studio_technology").value == "engines"
    assert "Pinned comparator: CCGT / Reference" in _text(app)
    app.button(key="studio_pin_selected").click().run()
    assert "Pinned comparator: Gas engines / Reference" in _text(app)
    app.selectbox(key="studio_technology").select("ccgt").run()
    app.selectbox(key="studio_scenario").select("gas-shock").run()
    assert quote_values(app)[0] == "£98.53/MWh"
    assert "Pinned comparator: Gas engines / Reference" in _text(app)
    assert "Generation cost · Gas shock" in studio_html(app)


def test_missing_invalid_and_unsupported_states(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("other-basis").run()
    assert quote_values(app)
    assert "Pinned peer delta withheld" in _text(app)
    assert "Monetary basis not comparable" in studio_html(app)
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


def test_comparison_with_no_valid_case_does_not_draw_bars():
    app = AppTest.from_string("""
from lconrg_app.studio_style import field_strip
field_strip("Test", [("Invalid <case>", None, "Invalid")])
""").run()
    assert not app.exception
    html = studio_html(app)
    assert "Invalid &lt;case&gt;" in html
    assert "studio-field-track" not in html


def test_wind_breakdown_omits_nonapplicable_costs_without_rounding_engine(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("onshore-wind").run()
    html = studio_html(app)
    assert not app.exception
    assert quote_values(app) == ["£51.01/MWh", "£0.50/MWh", "£145.91/kW/year"]
    assert "<dt>Variable O&amp;M</dt><dd>0.50</dd>" in html
    assert "<dt>Annualised CAPEX</dt><dd>115.91</dd>" in html
    assert "<dt>Fixed O&amp;M</dt><dd>30.00</dd>" in html
    for cost in ("Fuel", "Carbon emissions", "CO₂ transport and storage"):
        assert f"{cost}</dt>" not in html
    active = app.session_state.studio_active
    cashflows = app.session_state.studio_working.cases[active].result.annual_cashflows
    assert "carbon_transport_storage_gbp" in cashflows
    assert sum(cashflows["capital_gbp"]) > 0


def test_unpriced_but_applicable_fuel_stays_visible(entrypoint):
    app = _focus(entrypoint)
    next(f for f in app.text_input if "All-year shift" in f.label).set_value("-100")
    next(b for b in app.button if b.label == "Apply").click().run()
    assert not app.exception
    html = studio_html(app)
    assert "<dt>Fuel</dt><dd>0.00</dd>" in html
    assert "CO₂ transport and storage</dt>" not in html
