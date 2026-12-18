"""Dated cashflows, actual CPI and forecast continuity are deterministic."""

import json
from datetime import date

import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, load_case, parse_case
from lconrg.cli import main
from lconrg.dated import inflation_levels, month, ons_cpi_snapshot


def settings(**changes):
    return {
        "plant": {
            "capacity_mw": 1,
            "efficiency": 1,
            "start_year": 2024,
            "lifetime_years": 1,
            "fixed_opex_gbp": 100,
            "price_base_date": "2023-12",
        },
        "scenario": {"load_factor": 1, "hours_in_year": 366},
        "financial": {
            "base_year": 2023,
            "discount_rate": 0.08,
            "discount_rate_basis": "real",
            "dated": {
                "valuation_date": "2023-12-31",
                "reporting_price_date": "2023-12",
                **changes,
            },
        },
    }


def result(payload):
    case = parse_case(json.dumps(payload))
    return calculate_lcoe(case.plant, case.scenario, case.financial)


def actuals():
    return {
        "source": "uk_cpi",
        "vintage": "2024-02-14",
        "months": {"2023-12": 100, "2024-01": 102},
    }


def test_actuals_and_forecast_are_spliced_with_monthly_compounding():
    dates = set(map(month, ["2023-12", "2024-01", "2024-02", "2024-03"]))
    levels = inflation_levels(dates, actuals=actuals(), forecast={"2024": 1.01**12 - 1})
    assert levels[month("2024-01")] == 102
    assert levels[month("2024-02")] == pytest.approx(103.02)
    assert levels[month("2024-03")] == pytest.approx(104.0502)
    assert inflation_levels(dates, actuals=actuals(), forecast=1.01**12 - 1) == levels
    with pytest.raises(ValueError, match="do not cover 2023-11"):
        inflation_levels(dates | {month("2023-11")}, actuals=actuals(), forecast=0.02)
    with pytest.raises(ValueError, match="does not cover 2024"):
        inflation_levels(dates, actuals=actuals(), forecast={"2025": 0.02})


def test_march_close_and_leap_year_stub_match_hand_calculation():
    payload = settings(
        year_end="03-31",
        first_operating_date="2024-01-01",
        inflation_actuals=actuals(),
        inflation_forecast=1.01**12 - 1,
    )
    priced = result(payload)
    cash = priced.annual_cashflows.loc[2024]
    assert cash.payment_date_ordinal == date(2024, 3, 31).toordinal()
    assert cash.period_fraction == pytest.approx(91 / 366)
    assert cash.generation_mwh == 91
    assert cash.fixed_opex_gbp == pytest.approx(100 * 91 / 366 * 1.040502)
    raw_discount = 1.08 ** (-(date(2024, 3, 31) - date(2023, 12, 31)).days / 365.25)
    assert cash.discount_factor == pytest.approx(raw_discount / 1.040502)
    assert priced.pricing_metadata.valuation_date == "2023-12-31"
    assert priced.pricing_metadata.last_actual_month == "2024-01"
    assert priced.pricing_metadata.inflation_actuals_vintage == "2024-02-14"
    assert priced.lcoe_gbp_per_mwh == pytest.approx(100 / 366 * 1.040502)
    payload["plant"]["price_base_date"] = "2024-01"
    assert result(payload).lcoe_gbp_per_mwh == pytest.approx(
        priced.lcoe_gbp_per_mwh / 1.02
    )


def test_calendar_year_uses_dated_valuation_without_enabling_inflation():
    priced = result(settings())
    cash = priced.annual_cashflows.loc[2024]
    assert cash.payment_date_ordinal == date(2024, 12, 31).toordinal()
    assert cash.generation_mwh == 366
    assert cash.discount_factor == pytest.approx(1.08 ** (-366 / 365.25))
    assert "index_multiplier" not in priced.annual_cashflows
    assert priced.pricing_metadata.tariff_basis == "inflation-linked"


def test_market_date_overrides_financial_price_date_for_market_only(tmp_path):
    inputs = settings(
        year_end="03-31", inflation_actuals=actuals(), inflation_forecast=0
    )
    inputs["scenario"]["market_data_csv"] = "curve.csv"
    inputs["financial"]["price_base_date_overrides"] = {
        "fuel_price_gbp_per_mwh": "2023-12"
    }
    (tmp_path / "curve.csv").write_text(
        "year,price_basis,price_base_year,price_base_date,fuel_price_gbp_per_mwh\n"
        "2024,real,,2024-01,1\n",
        encoding="utf-8",
    )
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps(inputs), encoding="utf-8")
    case = load_case(case_file)
    priced = calculate_lcoe(case.plant, case.scenario, case.financial)
    cash = priced.annual_cashflows.loc[2024]
    assert cash.fixed_opex_gbp == pytest.approx(102)
    assert cash.fuel_gbp == 366
    assert (
        priced.pricing_metadata.input_price_base_dates["fuel_price_gbp_per_mwh"]
        == "2024-01"
    )
    command = CliRunner().invoke(main, ["run", str(case_file), "--json"])
    assert command.exit_code == 0, command.output
    assert json.loads(command.stdout)["Base"]["pricing_metadata"]["year_end"] == "03-31"


def test_uk_cpi_exports_pinned_official_format_without_network(tmp_path):
    raw = {
        "description": {"cdid": "D7BT", "releaseDate": "2024-02-14"},
        "months": [
            {"year": "2023", "month": "December", "value": "100"},
            {"year": "2024", "month": "January", "value": "102"},
        ],
    }
    fixture = tmp_path / "ons.json"
    fixture.write_text(json.dumps(raw), encoding="utf-8")
    command = CliRunner().invoke(main, ["uk-cpi", "--from-file", str(fixture)])
    assert command.exit_code == 0, command.output
    assert json.loads(command.stdout) == actuals() == ons_cpi_snapshot(raw)
