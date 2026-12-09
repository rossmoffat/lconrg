"""Interaction tests for the Streamlit app."""

from io import BytesIO
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app():
    return AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    ).run()


def annual_ledger(app):
    return next(table.value for table in app.dataframe if "fuel_gbp" in table.value)


def test_live_fuel_price_and_load_factor(app):
    assert not app.exception
    original = app.metric[0].value
    assert original == "£83.46/MWh"
    original_ledger = annual_ledger(app).copy()

    app.slider(key="base_fuel_slider").set_value(30.0).run()
    assert app.number_input(key="base_fuel").value == 30.0
    assert app.metric[0].value != original
    assert annual_ledger(app)["fuel_gbp"].sum() > original_ledger["fuel_gbp"].sum()

    app.number_input(key="base_fuel").set_value(24.0).run()
    assert app.slider(key="base_fuel_slider").value == 24.0
    assert app.metric[0].value == original
    assert annual_ledger(app).equals(original_ledger)

    app.number_input(key="base_load").set_value(70.0).run()
    assert app.slider(key="base_load_slider").value == 70.0
    assert app.metric[0].value != original


def test_exact_fuel_price_can_extend_slider_range(app):
    app.number_input(key="base_fuel").set_value(85.13).run()
    assert not app.exception
    assert app.slider(key="base_fuel_slider").value == 85.13
    assert app.number_input(key="base_fuel").value == 85.13


def test_annual_fuel_profile_disables_constant_controls(app, monkeypatch):
    import streamlit as st

    csv = "year,fuel_price_gbp_per_mwh\n" + "".join(
        f"{year},30\n" for year in range(2030, 2055)
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            st, "file_uploader", lambda *args, **kwargs: BytesIO(csv.encode())
        )
        app.run()
        assert app.slider(key="base_fuel_slider").proto.disabled
        assert app.number_input(key="base_fuel").proto.disabled
        assert app.metric[0].value != "£83.46/MWh"

    app.run()
    assert not app.slider(key="base_fuel_slider").proto.disabled
    assert app.metric[0].value == "£83.46/MWh"
