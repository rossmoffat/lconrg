"""Dated cashflows, actual CPI and forecast continuity are deterministic."""

import csv
import json
from datetime import date

import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, calculate_portfolio, load_case, parse_case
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


def test_march_close_rejects_first_operating_date_after_period_end():
    payload = settings(year_end="03-31", first_operating_date="2024-04-01")
    with pytest.raises(ValueError, match="first_operating_date must fall within"):
        result(payload)


def test_calendar_year_uses_dated_valuation_without_enabling_inflation():
    priced = result(settings())
    cash = priced.annual_cashflows.loc[2024]
    assert cash.payment_date_ordinal == date(2024, 12, 31).toordinal()
    assert cash.generation_mwh == 366
    assert cash.discount_factor == pytest.approx(1.08 ** (-366 / 365.25))
    assert "index_multiplier" not in priced.annual_cashflows
    assert priced.pricing_metadata.tariff_basis == "inflation-linked"


@pytest.mark.parametrize("override_month", [None, "2024-01"])
def test_dated_plant_field_year_overrides_default_month(override_month):
    payload = settings(inflation_forecast=0.02)
    payload["plant"].update(
        start_year=2025,
        capital_cost_gbp={"2025": 100},
        price_base_date="2024-06",
        price_base_year_overrides={"fixed_opex_gbp": 2023},
    )
    if override_month is not None:
        payload["plant"]["price_base_date_overrides"] = {
            "fixed_opex_gbp": override_month
        }

    case = parse_case(json.dumps(payload))
    priced = calculate_lcoe(
        case.plant, case.scenario, case.financial, include_inflation_audit=True
    )
    base_dates = priced.pricing_metadata.input_price_base_dates
    cash = priced.annual_cashflows.loc[2025]
    assert base_dates["capital_cost_gbp"] == "2024-06"
    assert cash.capital_gbp == pytest.approx(100 * 1.02 ** (18 / 12))
    assert base_dates["fixed_opex_gbp"] == (override_month or "2023-12")
    elapsed_months = 24 if override_month is None else 23
    factor = 1.02 ** (elapsed_months / 12)
    assert cash.fixed_opex_gbp == pytest.approx(100 * factor)
    audit = next(
        row for row in priced.inflation_audit if "fixed_opex_gbp" in row.cost_lines
    )
    assert audit.price_base_month == base_dates["fixed_opex_gbp"]
    assert audit.applied_multiplier == pytest.approx(factor)


@pytest.mark.parametrize(
    ("basis_columns", "basis_cells", "effective_month", "expected_fuel"),
    [
        ("price_base_date", "real,2024-01", "2024-01", 366),
        ("price_base_year,price_base_date", "real,2024,2024-01", "2024-01", 366),
        ("price_base_year,price_base_date", "real,2023,2024-01", "2024-01", 366),
        ("price_base_year,price_base_date", "real,,2024-01", "2024-01", 366),
        ("price_base_year", "real,2023", "2023-12", 366 * 1.02),
        ("price_base_date", "nominal,", None, 366),
    ],
)
def test_market_basis_matches_in_dated_case_and_portfolio(
    tmp_path, basis_columns, basis_cells, effective_month, expected_fuel
):
    inputs = settings(
        year_end="03-31", inflation_actuals=actuals(), inflation_forecast=0
    )
    inputs["scenario"]["market_data_csv"] = "curve.csv"
    inputs["financial"]["price_base_date_overrides"] = {
        "fuel_price_gbp_per_mwh": "2024-02"
    }
    (tmp_path / "curve.csv").write_text(
        f"year,price_basis,{basis_columns},fuel_price_gbp_per_mwh\n"
        f"2024,{basis_cells},1\n",
        encoding="utf-8",
    )
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps(inputs), encoding="utf-8")
    case = load_case(case_file)
    priced = calculate_lcoe(case.plant, case.scenario, case.financial)
    del inputs["scenario"]["market_data_csv"]
    portfolio_file = tmp_path / "portfolio.json"
    portfolio_file.write_text(
        json.dumps(
            {
                "markets": {"fuel": "curve.csv"},
                "cases": {"Base": {**inputs, "market": "fuel"}},
            }
        ),
        encoding="utf-8",
    )
    member = calculate_portfolio(portfolio_file)["Base"]
    assert member.entry.case == case

    fuel = "fuel_price_gbp_per_mwh"
    for calculation in (priced, member.result):
        cash = calculation.annual_cashflows.loc[2024]
        assert cash.fixed_opex_gbp == pytest.approx(102)
        assert cash.fuel_gbp == pytest.approx(expected_fuel)
        assert calculation.pricing_metadata.input_price_base_dates.get(fuel) == (
            effective_month
        )

    for action, path in [("run", case_file), ("portfolio", portfolio_file)]:
        command = CliRunner().invoke(main, [action, str(path), "--json"])
        assert command.exit_code == 0, command.output
        summary = json.loads(command.stdout)["Base"]
        assert summary["lcoe_gbp_per_mwh"] == pytest.approx(priced.lcoe_gbp_per_mwh)
        assert summary["pricing_metadata"]["input_price_base_dates"].get(fuel) == (
            effective_month
        )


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


def test_dated_pair_reconciles_both_tariffs_to_same_cost_pv():
    payload = settings(
        year_end="03-31", inflation_actuals=actuals(), inflation_forecast=0.02
    )
    payload["plant"]["lifetime_years"] = 2
    priced = result(payload)
    assert priced.tariffs is not None
    pair = priced.tariffs
    assert pair.reporting_price_date == "2023-12"
    assert pair.flat_nominal_gbp_per_mwh == priced.lcoe_gbp_per_mwh
    assert pair.inflation_linked_gbp_per_mwh == pytest.approx(100 / 366)
    assert pair.flat_nominal_gbp_per_mwh > pair.inflation_linked_gbp_per_mwh
    assert (
        pair.flat_nominal_gbp_per_mwh * pair.flat_revenue_weight_mwh
        == pytest.approx(pair.discounted_cost_gbp)
    )
    assert pair.inflation_linked_gbp_per_mwh * pair.indexed_revenue_weight_mwh == (
        pytest.approx(pair.discounted_cost_gbp)
    )
    payload["plant"]["price_basis"] = "nominal"
    nominal = result(payload)
    assert nominal.tariffs.flat_nominal_gbp_per_mwh == pytest.approx(100 / 366)
    assert nominal.tariffs.inflation_linked_gbp_per_mwh < 100 / 366


def test_opt_in_annual_pair_matches_two_year_analytical_example(tmp_path):
    payload = {
        "plant": {
            "capacity_mw": 1,
            "efficiency": 1,
            "start_year": 2025,
            "lifetime_years": 2,
            "fixed_opex_gbp": 100,
        },
        "scenario": {"load_factor": 1, "hours_in_year": 1},
        "financial": {
            "base_year": 2024,
            "price_base_year": 2024,
            "reporting_price_base_year": 2024,
            "discount_rate": 0.08,
            "discount_rate_basis": "real",
            "inflation_rate": 0.02,
        },
    }
    path = tmp_path / "annual.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    command = CliRunner().invoke(main, ["run", str(path), "--json"])
    assert command.exit_code == 0, command.output
    priced = json.loads(command.stdout)["Base"]
    assert priced["lcoe_gbp_per_mwh"] == pytest.approx(102.9706889989)
    assert priced["tariffs"]["inflation_linked_gbp_per_mwh"] == pytest.approx(100)
    assert priced["tariffs"]["discounted_cost_gbp"] == pytest.approx(178.33, abs=0.01)
    del payload["financial"]["reporting_price_base_year"]
    assert result(payload).tariffs is None


def test_real_reporting_month_changes_only_the_indexed_quote():
    p = settings(year_end="03-31", inflation_actuals=actuals(), inflation_forecast=0)
    earlier = result(p).tariffs
    p["financial"]["dated"]["reporting_price_date"] = "2024-01"
    later = result(p).tariffs
    assert later.flat_nominal_gbp_per_mwh == earlier.flat_nominal_gbp_per_mwh
    assert later.inflation_linked_gbp_per_mwh == pytest.approx(
        earlier.inflation_linked_gbp_per_mwh * 1.02
    )


def test_inflation_audit_csv_reconciles_effective_months(tmp_path):
    payload = settings(
        year_end="03-31",
        first_operating_date="2024-01-01",
        inflation_actuals=actuals(),
        inflation_forecast=1.01**12 - 1,
    )
    payload["plant"].update(
        {
            "capital_cost_gbp": {"2024": 20},
            "variable_opex_gbp_per_mwh": 2,
            "price_basis_overrides": {"variable_opex_gbp_per_mwh": "nominal"},
        }
    )
    payload["scenario"]["market_data_csv"] = "market.csv"
    (tmp_path / "market.csv").write_text(
        "year,price_basis,price_base_year,price_base_date,fuel_price_gbp_per_mwh\n"
        "2024,real,,2024-01,1\n",
        encoding="utf-8",
    )
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(payload), encoding="utf-8")
    case = load_case(case_path)
    before = calculate_lcoe(case.plant, case.scenario, case.financial)
    audited = calculate_lcoe(
        case.plant, case.scenario, case.financial, include_inflation_audit=True
    )
    assert before.inflation_audit == ()
    assert before.lcoe_gbp_per_mwh == audited.lcoe_gbp_per_mwh
    assert before.tariffs == audited.tariffs
    assert before.annual_cashflows.equals(audited.annual_cashflows)
    assert len(audited.inflation_audit) == 3
    audit_path = tmp_path / "audit.csv"
    cashflows = tmp_path / "cash.csv"
    args = [
        "run",
        str(case_path),
        "--json",
        "--csv",
        str(cashflows),
        "--inflation-audit-csv",
        str(audit_path),
    ]
    cmd = CliRunner().invoke(main, args + ["--compare", str(case_path)])
    assert cmd.exit_code == 0, cmd.output
    assert "inflation_audit" not in json.loads(cmd.stdout)["Base"]
    with audit_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["case"] for row in rows] == ["Base"] * 3 + ["Comparison"] * 3
    by_month = {r["price_base_month"]: r for r in rows[:3]}
    assert all(r["payment_date"] == "2024-03-31" for r in rows)
    assert all(r["period_start"] == "2023-04-01" for r in rows)
    plant = by_month["2023-12"]
    assert plant["cost_lines"] == "capital_gbp; fixed_opex_gbp"
    assert plant["base_cpi_source"] == "actual"
    assert plant["payment_cpi_source"] == "forecast"
    assert plant["actuals_vintage"] == "2024-02-14"
    assert float(plant["base_cpi"]) == 100
    assert float(plant["payment_cpi"]) == pytest.approx(104.0502)
    assert float(plant["applied_multiplier"]) == pytest.approx(1.040502)
    fuel = by_month["2024-01"]
    assert fuel["cost_lines"] == "fuel_gbp"
    assert float(fuel["applied_multiplier"]) == pytest.approx(1.0201)
    nominal = by_month[""]
    assert nominal["treatment"] == "nominal_no_uplift"
    assert nominal["cost_lines"] == "variable_opex_gbp"
    assert nominal["applied_multiplier"] == "1.0"
    assert nominal["base_cpi"] == nominal["payment_cpi"] == ""
    uninflated = {
        "capital_gbp": 20,
        "fixed_opex_gbp": 100 * 91 / 366,
        "fuel_gbp": 91,
        "variable_opex_gbp": 182,
    }
    for row in rows[:3]:
        for column in row["cost_lines"].split("; "):
            assert audited.annual_cashflows.loc[2024, column] == pytest.approx(
                uninflated[column] * float(row["applied_multiplier"])
            )
    with cashflows.open(newline="", encoding="utf-8") as f:
        assert "applied_multiplier" not in next(csv.DictReader(f))
    repeat = CliRunner().invoke(
        main, ["run", str(case_path), "--inflation-audit-csv", str(audit_path)]
    )
    assert repeat.exit_code != 0
    assert "File exists" in repeat.output
    assert audit_path.read_text(encoding="utf-8").count("nominal_no_uplift") == 2


@pytest.mark.parametrize(
    ("forecast", "treatment", "base_source"),
    [
        (None, "no_cpi_required", None),
        (0.02, "indexed", "forecast_anchor"),
    ],
)
def test_forecast_only_audit_and_no_cpi(forecast, treatment, base_source):
    payload = settings(inflation_forecast=forecast)
    case = parse_case(json.dumps(payload))
    priced = calculate_lcoe(
        case.plant, case.scenario, case.financial, include_inflation_audit=True
    )
    [row] = priced.inflation_audit
    assert row.treatment == treatment
    assert row.base_cpi_source == base_source
    assert row.applied_multiplier == pytest.approx(1.0 if forecast is None else 1.02)


def test_inflation_audit_requires_dated_case_and_distinct_paths(tmp_path):
    path = tmp_path / "case.json"
    audit = tmp_path / "audit.csv"
    payload = settings()
    del payload["financial"]["dated"]
    del payload["plant"]["price_base_date"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    args = ["run", str(path), "--inflation-audit-csv", str(audit)]
    cmd = CliRunner().invoke(main, args)
    assert cmd.exit_code != 0
    assert "Inflation audit requires financial.dated" in cmd.output
    assert not audit.exists()
    cmd = CliRunner().invoke(main, args + ["--csv", str(audit)])
    assert cmd.exit_code != 0
    assert "Use distinct cashflow and inflation audit paths" in cmd.output
    assert not audit.exists()


@pytest.mark.parametrize(
    ("vintage", "expected"),
    [
        ("=1+1", "'=1+1"),
        ("+1+1", "'+1+1"),
        ("-1+1", "'-1+1"),
        ("@SUM(A1)", "'@SUM(A1)"),
        ("  =1+1", "'  =1+1"),
        ("2024-02-14", "2024-02-14"),
    ],
)
def test_inflation_audit_csv_escapes_formulas(tmp_path, vintage, expected):
    payload = settings(
        inflation_actuals={**actuals(), "vintage": vintage},
        inflation_forecast=0.02,
    )
    case_path = tmp_path / "case.json"
    audit_path = tmp_path / "audit.csv"
    case_path.write_text(json.dumps(payload), encoding="utf-8")

    result = CliRunner().invoke(
        main, ["run", str(case_path), "--inflation-audit-csv", str(audit_path)]
    )
    assert result.exit_code == 0, result.output

    with audit_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert rows
    assert all(row["actuals_vintage"] == expected for row in rows)
