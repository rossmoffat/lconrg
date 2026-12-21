"""Reconcile dated real hurdles against an independent deflated-cash control."""

import csv
import hashlib
import json
from decimal import Decimal as D
from pathlib import Path
from shutil import copytree

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    calculate_dcf,
    calculate_measure,
    calculate_portfolio,
    load_portfolio,
    load_replay,
)
from lconrg.cli import main

SAMPLES = Path(__file__).resolve().parents[1] / "samples/portfolio"
PENNY = {"abs": 0.005, "rel": 0}
FACTOR = {"abs": 1e-12, "rel": 0}
NPV = {"measure": "project-npv"}


@pytest.fixture
def mixed(tmp_path):
    raw = json.loads((SAMPLES / "shared-dated-gbp.json").read_text())
    financial = raw["financial"]
    financial["dated"]["reporting_price_date"] = "2026-12"
    financial["dated"]["inflation_actuals"]["months"].update(
        {"2027-01": 106, "2027-02": 107, "2027-03": 109}
    )
    financial["dated"]["inflation_forecast"] = {
        "2027": 0.12,
        "2028": 0.06,
        "2029": -0.02,
    }
    raw["cases"]["ccgt"]["plant"].update(discount_rate=0.07, discount_rate_basis="real")
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(raw))
    return path


@pytest.mark.parametrize("same_day", [False, True])
def test_real_hurdle_with_uneven_cpi_and_separate_reporting_month(mixed, same_day):
    raw = json.loads(mixed.read_text())
    if same_day:
        raw["cases"]["ccgt"]["shared_annual_costs"]["dcf_valuation_date"] = "2027-03-31"
        mixed.write_text(json.dumps(raw))
    result = calculate_measure(mixed, **NPV)
    ledger = result.base.annual_cashflows
    assert ledger.payment_date.tolist() == ["2027-03-31", "2028-03-31", "2029-03-31"]
    elapsed_days = [0, 366, 731] if same_day else [-1, 365, 730]
    assert ledger.year_fraction.tolist() == pytest.approx(
        [days / 365.25 for days in elapsed_days], **FACTOR
    )

    march = D(109)
    origin = march if same_day else march * D("1.12") ** (D(1) / 12)
    reporting = D(104)
    # Nine forecast months in 2027, followed by the respective calendar rates.
    cpi_28 = march * D("1.12") ** (D(9) / 12) * D("1.06") ** (D(3) / 12)
    cpi_29 = march * D("1.12") ** (D(9) / 12) * D("1.06") * D("0.98") ** (D(3) / 12)
    cpis = [march, cpi_28, cpi_29]
    # Depreciation is absent. Nominal fuel is unchanged and capex and fixed
    # O&M use July and December source bases respectively.
    unit_cash = [
        -D(100_000_000) / 100,
        D(25_000_000 - 6_000_000) / cpi_28 - D(9_000_000) / reporting,
        D(29_000_000 - 8_000_000) / cpi_29 - D(9_000_000) / reporting,
    ]
    weights = [D("1.07") ** (-D(days) / D("365.25")) for days in elapsed_days]
    assert ledger.net_cash.tolist() == pytest.approx(
        [float(cash * cpi) for cash, cpi in zip(unit_cash, cpis, strict=True)], **PENNY
    )
    valuation_pv = [
        float(cash * origin * weight)
        for cash, weight in zip(unit_cash, weights, strict=True)
    ]
    reported_pv = [
        float(cash * reporting * weight)
        for cash, weight in zip(unit_cash, weights, strict=True)
    ]
    assert ledger.valuation_month_pv.tolist() == pytest.approx(valuation_pv, **PENNY)
    assert ledger.discounted_net_cash.tolist() == pytest.approx(reported_pv, **PENNY)
    assert result.npv == pytest.approx(sum(reported_pv), **PENNY)
    assert ledger.real_discount_factor.tolist() == pytest.approx(
        [float(weight) for weight in weights], **FACTOR
    )
    assert ledger.nominal_discount_factor.tolist() == pytest.approx(
        [float(w * origin / c) for w, c in zip(weights, cpis, strict=True)], **FACTOR
    )
    assert ledger.reporting_rebase_factor.tolist() == pytest.approx(
        [float(reporting / origin)] * 3, **FACTOR
    )
    assert ledger.payment_cpi.tolist() == pytest.approx(
        [float(c) for c in cpis], **FACTOR
    )
    assert ledger.payment_cpi_source.tolist() == ["actual", "forecast", "forecast"]
    assert ledger.valuation_cpi_source.unique().tolist() == [
        "actual" if same_day else "forecast"
    ]
    assert ledger.valuation_cpi.unique().tolist() == pytest.approx(
        [float(origin)], **FACTOR
    )
    assert ledger.reporting_cpi_source.unique().tolist() == ["actual"]
    assert ledger.reporting_cpi.unique().tolist() == [104]
    assert ledger.cpi_actuals_vintage.unique().tolist() == ["synthetic-2026-12"]
    assert ledger.discount_rate_source.unique().tolist() == ["plant"]
    assert ledger.discount_rate_basis.unique().tolist() == ["real"]
    assert result.base.reporting_price_date == "2026-12"
    if same_day:
        assert ledger.nominal_discount_factor.iloc[0] == 1
    else:
        assert ledger.nominal_discount_factor.iloc[0] > 1
    assert {
        (line, row.price_base_month, row.treatment)
        for row in result.cost_inflation_audit
        for line in row.cost_lines
    } == {
        ("capital_gbp", "2026-07", "indexed"),
        ("fixed_opex_gbp", "2026-12", "indexed"),
        ("fuel_gbp", None, "nominal_no_uplift"),
    }


def test_zero_inflation_matches_nominal_and_annual_basis_checks_survive(mixed):
    raw = json.loads(mixed.read_text())
    dated = raw["financial"]["dated"]
    dated["inflation_forecast"] = 0
    dated["inflation_actuals"]["months"] = dict.fromkeys(
        dated["inflation_actuals"]["months"], 100
    )
    mixed.write_text(json.dumps(raw))
    real = calculate_measure(mixed, **NPV)
    with pytest.raises(ValueError, match="does not match"):
        calculate_dcf(load_portfolio(mixed)["ccgt"].dcf_project)
    raw["cases"]["ccgt"]["plant"]["discount_rate_basis"] = "nominal"
    mixed.write_text(json.dumps(raw))
    nominal = calculate_measure(mixed, **NPV)
    pd.testing.assert_frame_equal(
        real.base.annual_cashflows[nominal.base.annual_cashflows.columns],
        nominal.base.annual_cashflows,
        check_exact=True,
    )
    assert real.npv == nominal.npv
    assert "reporting_price_date" not in nominal.to_dict()


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"inflation_actuals": None}, "requires pinned CPI actuals"),
        ({"reporting_price_date": "2026-06"}, "actuals do not cover 2026-06"),
        ({"inflation_forecast": {"2027": 0.12}}, "forecast does not cover 2028"),
        ({"inflation_forecast": {"2027": 0.12, "2028": -1}}, "greater than -100%"),
    ],
)
def test_missing_or_invalid_real_cpi_fails(mixed, updates, match):
    raw = json.loads(mixed.read_text())
    raw["financial"]["dated"].update(updates)
    mixed.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=match):
        calculate_measure(mixed, **NPV)


def test_cpi_must_cover_dcf_schedule_and_valuation_origin(mixed):
    raw = json.loads(mixed.read_text())
    member = raw["cases"]["ccgt"]
    # The plant and LCOE require CPI through March 2029, but this additional
    # receipt needs a later forecast with no annual fallback.
    member["dcf"]["revenue"]["2030"] = 5
    mixed.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="forecast does not cover 2030"):
        calculate_measure(mixed, **NPV)

    del member["dcf"]["revenue"]["2030"]
    dated = raw["financial"]["dated"]
    dated["inflation_actuals"]["months"].pop("2026-07")
    member["plant"]["price_base_date_overrides"]["capital_cost_gbp"] = "2026-08"
    member["dcf"]["base_year"] = 2026
    member["shared_annual_costs"]["dcf_valuation_date"] = "2026-07-31"
    mixed.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="actuals do not cover 2026-07"):
        calculate_measure(mixed, **NPV)


def _run(*args):
    result = CliRunner().invoke(main, [str(value) for value in args])
    assert result.exit_code == 0, result.output
    return result.output


@pytest.mark.parametrize("explicit_benchmark", [False, True])
def test_signed_stub_margin_cli_and_offline_replay(
    tmp_path, monkeypatch, explicit_benchmark
):
    source = copytree(SAMPLES / "market-profit", tmp_path / "inputs")
    manifest = source / "project.json"
    raw = json.loads(manifest.read_text())
    member = raw["cases"]["ccgt"]
    finance = member["financial"]
    finance["dated"].update(reporting_price_date="2027-11", inflation_forecast=0.06)
    finance["dated"]["inflation_actuals"]["vintage"] = " =1+1"
    finance["discount_rate_basis"] = "real"
    if explicit_benchmark:
        member["dcf"].update(discount_rate=0.07, discount_rate_basis="real")
    (source / "margin-installed.csv").write_text(
        "year,price_basis,price_base_date,market_profit_gbp_per_installed_mw_year\n"
        "2028,real,2027-11,-19600\n"
    )
    manifest.write_text(json.dumps(raw))
    measure = calculate_measure(manifest, **NPV)
    member_result = calculate_portfolio(manifest, include_dcf=True)["ccgt"]
    pd.testing.assert_frame_equal(
        measure.base.annual_cashflows, member_result.dcf.annual_cashflows
    )
    # 200 MW × 183/366 = 100 installed MW-years. The signed £1.96m
    # margin escalates to −£2.12m. Fuel and emissions are covered by it.
    # £1.5m other receipts less retained £0.5m O&M leaves −£1.12m.
    expected_rate = D("1.07") if explicit_benchmark else D("1.10")
    expected_source = "dcf" if explicit_benchmark else "case"
    weight = expected_rate ** (-D(366) / D("365.25"))
    expected_npv = float(-D(3_000_000) * D("0.98") - D(1_120_000) * 98 / 106 * weight)
    assert measure.npv == pytest.approx(expected_npv, **PENNY)
    assert measure.discount_rate_source == expected_source
    assert measure.base.annual_cashflows.discount_rate_source.unique().tolist() == [
        expected_source
    ]
    assert measure.base.annual_cashflows.discount_rate.unique().tolist() == [
        float(expected_rate - 1)
    ]
    assert measure.base.annual_cashflows.cpi_actuals_vintage.unique().tolist() == [
        " =1+1"
    ]
    assert measure.base.annual_cashflows.net_cash.tolist() == pytest.approx(
        [-3_000_000, -1_120_000], **PENNY
    )
    margin = measure.receipts["market_profit"]
    assert margin["cash"] == {"2028": pytest.approx(-2_120_000, **PENNY)}
    assert margin["price_source"]["effective_price_base_month"] == "2027-11"
    assert margin["market_profit"]["avoided_double_counting"] == {
        "fuel": {"2028": 5_000_000},
        "carbon_emissions": {"2028": 1_000_000},
    }
    assert measure.receipts["ancillary"]["cash"] == {"2028": 500_000}
    assert measure.receipts["cm_contract"]["cash"] == {"2028": 1_000_000}

    snapshot = tmp_path / "measure.json"
    output = _run(
        "portfolio",
        manifest,
        "--measure",
        "project-npv",
        "--json",
        "--replay-manifest",
        snapshot,
    )
    assert json.loads(output) == measure.to_dict()
    record = json.loads(snapshot.read_bytes())
    assert record["resolved"]["measure"] == measure.to_dict()
    resolved = record["resolved"]["entries"]["ccgt"]
    assert resolved["case"]["financial"]["dated"] == finance["dated"]
    assert resolved["dcf_project"]["discount_rate"] == float(expected_rate - 1)
    assert resolved["shared_annual_costs"]["dcf_valuation_date"] == "2027-12-31"
    paths = [manifest, source / "margin-installed.csv", source / "services.csv"]
    assert record["sources"].keys() == {str(path) for path in paths}
    for path in paths:
        assert (
            record["sources"][str(path)]["sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )

    audit_csv, cash_csv, portfolio_replay = (
        tmp_path / name for name in ("cpi.csv", "cash.csv", "portfolio.json")
    )
    export_options = [
        "--json",
        "--dcf-csv",
        cash_csv,
        "--inflation-audit-csv",
        audit_csv,
    ]
    portfolio_output = _run(
        "portfolio", manifest, *export_options, "--replay-manifest", portfolio_replay
    )
    assert (
        json.loads(portfolio_output)["ccgt"]["dcf"]["reporting_price_date"] == "2027-11"
    )
    with cash_csv.open(newline="") as stream:
        assert {row["cpi_actuals_vintage"] for row in csv.DictReader(stream)} == {
            "' =1+1"
        }
    expected_exports = [path.read_bytes() for path in (audit_csv, cash_csv)]
    audit_csv.unlink()
    cash_csv.unlink()
    source.rename(tmp_path / "moved")
    monkeypatch.chdir(tmp_path / "moved")
    assert load_replay(snapshot).measure.to_dict() == measure.to_dict()
    assert _run("replay", snapshot, "--json") == output
    assert _run("replay", portfolio_replay, *export_options) == portfolio_output
    assert [path.read_bytes() for path in (audit_csv, cash_csv)] == expected_exports
