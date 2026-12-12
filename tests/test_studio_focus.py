"""Exercise Focus from the same Streamlit entry point as Classic."""

from pathlib import Path

import pytest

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


def _comparison_html(app):
    return next(
        x.proto.body for x in app.get("html") if 'class="studio-bars"' in x.proto.body
    )


def test_classic_default_and_focus_opt_in(entrypoint):
    assert entrypoint.title[0].value == "LCOE Scenario Lab"
    assert entrypoint.metric[0].value == "£83.46/MWh"
    app = _focus(entrypoint)
    assert not app.exception
    assert app.title[0].value == "LCONRG Focus"
    assert app.metric[0].value == "£86.79/MWh"
    assert "Pinned comparator: CCGT / Reference" in _text(app)
    assert not any(slider.key == "base_fuel_slider" for slider in app.slider)
    app.toggle(key="studio_focus_enabled").set_value(False).run()
    assert app.title[0].value == "LCOE Scenario Lab"
    assert app.metric[0].value == "£83.46/MWh"


def test_selection_preserves_pin_until_an_explicit_pin_action(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("engines").run()
    assert not app.exception
    assert "Pinned comparator: CCGT / Reference" in _text(app)
    assert "Discount rates differ" in _text(app)
    chart = _comparison_html(app)
    assert chart.index("Onshore wind") < chart.index("Gas engines")
    assert 'class="studio-bar is-selected"' in chart
    assert "£/MWh" in chart
    app.selectbox(key="studio_cost_order").select("Highest first").run()
    text = _text(app)
    chart = _comparison_html(app)
    assert chart.index("Gas engines") < chart.index("Onshore wind")
    assert app.selectbox(key="studio_technology").value == "engines"
    assert "Pinned comparator: CCGT / Reference" in text
    app.button(key="studio_pin_selected").click().run()
    assert "Pinned comparator: Gas engines / Reference" in _text(app)
    app.selectbox(key="studio_technology").select("ccgt").run()
    app.selectbox(key="studio_scenario").select("gas-shock").run()
    assert app.metric[0].value == "£98.53/MWh"
    assert "Pinned comparator: Gas engines / Reference" in _text(app)
    assert "Compare technologies · Gas shock" in [h.value for h in app.subheader]


def test_missing_invalid_and_unsupported_states(entrypoint):
    app = _focus(entrypoint)
    app.selectbox(key="studio_technology").select("other-basis").run()
    assert app.metric
    assert "Delta not shown" in _text(app)
    assert "Not ranked: monetary basis not established" in _text(app)
    assert app.button(key="studio_pin_selected").proto.disabled

    app.selectbox(key="studio_scenario").select("gas-shock").run()
    app.selectbox(key="studio_technology").select("engines").run()
    assert not app.metric
    assert "Invalid: Lifetime discounted generation" in _text(app)
    assert app.button(key="studio_pin_selected").proto.disabled
    app.selectbox(key="studio_technology").select("onshore-wind").run()
    assert not app.metric
    assert "Not loaded: no case was supplied" in _text(app)
    assert "Pinned comparator: CCGT / Reference" in _text(app)
