"""Interaction tests for the Streamlit app."""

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


def test_annual_fuel_profile_disables_constant_controls(app):
    csv = "year,fuel_price_gbp_per_mwh\n" + "".join(
        f"{year},30\n" for year in range(2030, 2055)
    )
    app.file_uploader(key="base_upload").set_value(
        ("annual.csv", csv.encode(), "text/csv")
    ).run()
    assert app.slider(key="base_fuel_slider").proto.disabled
    assert app.number_input(key="base_fuel").proto.disabled
    assert app.metric[0].value != "£83.46/MWh"

    app.file_uploader(key="base_upload").clear().run()
    assert not app.slider(key="base_fuel_slider").proto.disabled
    assert app.metric[0].value == "£83.46/MWh"


def click_button(app, label):
    next(button for button in app.button if button.label == label).click().run()


def edit_capital_schedule(app, **changes):
    app.session_state["capital_schedule"] = {
        "edited_rows": {},
        "added_rows": [],
        "deleted_rows": [],
        **changes,
    }
    click_button(app, "Apply annual schedule")


def test_capital_entry_modes_reproduce_default_schedule(app):
    original = annual_ledger(app).copy()
    click_button(app, "Apply total and timing")
    assert not app.exception
    assert annual_ledger(app).equals(original)
    assert app.metric[0].value == "£83.46/MWh"

    app.radio[0].set_value("Equal split").run()
    assert annual_ledger(app).equals(original)
    assert any(caption.value == "Proposed capital schedule" for caption in app.caption)
    click_button(app, "Apply total and timing")
    assert annual_ledger(app).loc[[2028, 2029], "capital_gbp"].tolist() == [
        240e6,
        240e6,
    ]

    edit_capital_schedule(
        app, edited_rows={0: {"Spend (£m)": 200.0}, 1: {"Spend (£m)": 280.0}}
    )
    assert not app.exception
    assert app.metric[0].value == "£83.46/MWh"
    assert annual_ledger(app).equals(original)


def test_invalid_capital_draft_keeps_last_applied_schedule(app):
    original = annual_ledger(app).copy()
    edit_capital_schedule(app, added_rows=[{"Year": 2030}])
    assert not app.exception
    assert "Row 3 needs a year and an amount." in app.error[0].value
    assert app.warning[0].value == "Using the last applied capital schedule."
    assert annual_ledger(app).equals(original)

    edit_capital_schedule(app, added_rows=[{"Year": 2030, "Spend (£m)": 20.0}])
    assert not app.error
    assert not app.warning
    assert annual_ledger(app).loc[2030, "capital_gbp"] == 20e6


def test_whole_life_cost_can_be_added_updated_and_removed(app):
    original = annual_ledger(app).copy()
    kind = next(select for select in app.selectbox if select.label == "Cost type")
    kind.select("residual_value_gbp")
    next(value for value in app.number_input if value.label == "Cost year").set_value(
        2055
    )
    next(value for value in app.number_input if value.label == "Amount (£m)").set_value(
        15.0
    )
    click_button(app, "Add or update cost")
    assert not app.exception
    assert annual_ledger(app).loc[2055, "residual_value_gbp"] == -15e6

    next(value for value in app.number_input if value.label == "Amount (£m)").set_value(
        20.0
    )
    click_button(app, "Add or update cost")
    assert annual_ledger(app).loc[2055, "residual_value_gbp"] == -20e6

    next(select for select in app.selectbox if select.label == "Cost to remove").select(
        ("residual_value_gbp", 2055)
    ).run()
    click_button(app, "Remove cost")
    assert annual_ledger(app).equals(original)


def test_comparison_is_opt_in(app):
    assert not any(metric.label == "Comparison LCOE" for metric in app.metric)
    next(
        box for box in app.checkbox if box.label == "Compare a second case"
    ).check().run()
    app.checkbox(key="copy_base").uncheck().run()
    app.number_input(key="comparison_fuel").set_value(30.0).run()
    assert not app.exception
    assert app.metric[0].value == "£83.46/MWh"
    assert (
        next(metric for metric in app.metric if metric.label == "Comparison LCOE").value
        == "£94.37/MWh"
    )


NEGATIVE_PRICE_NOTE = "Negative prices are included as entered."


def test_negative_price_shows_info(app):
    assert not any(NEGATIVE_PRICE_NOTE in info.value for info in app.info)
    app.number_input(key="base_carbon").set_value(-20.0).run()
    assert not app.exception
    assert any(NEGATIVE_PRICE_NOTE in info.value for info in app.info)


def test_annual_tab_shows_applied_schedule(app):
    app.radio[0].set_value("Equal split").run()
    click_button(app, "Apply total and timing")
    annual = next(tab for tab in app.tabs if tab.label == "Annual schedule")
    editor = next(iter(annual.children.values())).children
    table = next(child.value for child in editor.values() if child.type == "dataframe")
    assert table.to_dict("list") == {"Year": [2028, 2029], "Spend (£m)": [240.0, 240.0]}

    edit_capital_schedule(app, added_rows=[{"Year": 2030, "Spend (£m)": 20.0}])
    click_button(app, "Apply annual schedule")
    assert not app.error
    assert app.session_state["applied_capital"] == {
        2028: 240.0,
        2029: 240.0,
        2030: 20.0,
    }


def test_capital_years_use_shared_limits(app):
    edit_capital_schedule(app, added_rows=[{"Year": 2401, "Spend (£m)": 1.0}])
    assert "Row 3 needs a whole year from 1800 to 2400." in app.error[0].value


def upload_market(app, prices, basis="real", base_year=2029, case="base"):
    csv = "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n" + "".join(
        f"{year},{basis},{base_year},{price}\n" for year, price in prices.items()
    )
    app.file_uploader(key=f"{case}_market_upload").set_value(
        ("central.csv", csv.encode(), "text/csv")
    ).run()


def test_market_upload_reuse_different_windows_replace_and_clear(app):
    prices = {year: 25 + year - 2030 for year in range(2030, 2056)}
    upload_market(app, prices)
    assert not app.error
    assert app.number_input(key="base_fuel").proto.disabled
    assert any("2029 GBP" in c.value for c in app.caption)
    original = annual_ledger(app).copy()
    ratio = original.fuel_gbp / original.generation_mwh
    assert ratio.loc[2030] == pytest.approx(prices[2030] / 0.55)

    next(
        box for box in app.checkbox if box.label == "Compare a second case"
    ).check().run()
    assert app.metric[-1].value == app.metric[0].value
    app.checkbox(key="copy_base").uncheck().run()
    next(
        n for n in app.number_input if n.label == "Comparison first operating year"
    ).set_value(2031).run()
    assert not app.exception
    assert not app.error
    assert app.number_input(key="comparison_fuel").proto.disabled
    assert annual_ledger(app).equals(original)
    next(s for s in app.selectbox if s.label == "Scenario").select("Comparison").run()
    comparison = annual_ledger(app)
    assert comparison.generation_mwh.loc[2031] > 0
    assert comparison.fuel_gbp.loc[2055] / comparison.generation_mwh.loc[
        2055
    ] == pytest.approx(prices[2055] / 0.55)

    app.checkbox(key="reuse_market").uncheck().run()
    assert not app.number_input(key="comparison_fuel").proto.disabled
    upload_market(app, {2031: 18}, case="comparison")
    assert app.error and not any(m.label == "Comparison LCOE" for m in app.metric)
    assert any(m.label == "Levelised cost of electricity" for m in app.metric)
    app.file_uploader(key="comparison_market_upload").clear().run()
    assert not app.error
    assert any(m.label == "Comparison LCOE" for m in app.metric)
    app.file_uploader(key="base_market_upload").clear().run()
    assert not app.number_input(key="base_fuel").proto.disabled
    assert app.metric[0].value == "£83.46/MWh"


def test_market_and_annual_upload_conflict(app):
    upload_market(app, dict.fromkeys(range(2030, 2055), 30))
    app.file_uploader(key="base_upload").set_value(
        ("annual.csv", b"year,fuel_price_gbp_per_mwh\n2030,0\n", "text/csv")
    ).run()
    assert "both CSV files supply fuel_price_gbp_per_mwh" in app.error[0].value
    assert not app.metric


@pytest.mark.parametrize("basis", ["real", "nominal"])
def test_market_basis_matches_inline_calculation(app, basis):
    from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe

    next(box for box in app.checkbox if box.label == "Apply inflation").check().run()
    prices = {year: 20 + year - 2030 for year in range(2030, 2055)}
    upload_market(app, prices, basis=basis, base_year=2029 if basis == "real" else "")
    expected = calculate_lcoe(
        PlantSpec(
            capacity_mw=700,
            efficiency=0.55,
            start_year=2030,
            lifetime_years=25,
            availability=0.91,
            capital_cost_gbp={2028: 200e6, 2029: 280e6},
            fixed_opex_gbp=12e6,
            variable_opex_gbp_per_mwh=0.5,
            fuel_carbon_intensity_t_per_mwh=0.185,
        ),
        Scenario(
            load_factor=0.6,
            fuel_price_gbp_per_mwh=prices,
            carbon_price_gbp_per_tonne=65,
            co2_transport_storage_gbp_per_tonne=10,
        ),
        FinancialAssumptions(
            base_year=2029,
            discount_rate=0.08,
            inflation_rate=0.02,
            price_base_year=2029,
            price_basis_overrides={"fuel_price_gbp_per_mwh": basis},
        ),
    )
    assert not app.error
    assert app.metric[0].value == f"£{expected.lcoe_gbp_per_mwh:,.2f}/MWh"
    assert annual_ledger(app).equals(
        expected.annual_cashflows.join(expected.annual_lcoe_gbp_per_mwh)
    )
