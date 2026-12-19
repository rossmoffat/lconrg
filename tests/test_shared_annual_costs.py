"""Reconcile the shared portfolio schedule against independent cash arithmetic."""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    calculate_annual_cashflows,
    calculate_dcf,
    calculate_portfolio,
    load_portfolio,
    load_replay,
)
from lconrg.cli import main

SAMPLE = (
    Path(__file__).resolve().parents[1] / "samples/portfolio/shared-annual-costs.json"
)
TOL = {"rel": 0, "abs": 1e-12}


@pytest.mark.parametrize(
    ("name", "fx", "revenue1", "revenue2"),
    [("gb", 1, 180, 370), ("ie", 1.2, 230, 495)],
)
def test_lifecycle_and_independent_perturbations(name, fx, revenue1, revenue2):
    entry = load_portfolio(SAMPLE)[name]
    project = entry.dcf_project
    assert project is not None
    result = calculate_portfolio({name: entry}, include_dcf=True)[name]
    raw = result.annual_project_costs
    assert raw is not None
    assert raw.index.tolist() == list(range(2028, 2034))
    assert raw.generation_mwh.tolist() == [0, 0, 50, 100, 0, 0]
    assert raw.development_cost_gbp.tolist() == [40, 0, 0, 0, 0, 0]
    assert raw.fuel_gbp.tolist() == [0, 0, 100, 200, 0, 0]
    assert raw.carbon_emissions_gbp.tolist() == [0, 0, 12.5, 25, 0, 0]
    assert raw.residual_value_gbp.tolist() == [0, 0, 0, 0, -15, 3]
    assert "discount_factor" not in raw

    dcf = result.dcf
    assert dcf is not None
    assert dcf.currency == project.currency
    cash = dcf.annual_cashflows
    assert cash.generation_mwh.to_list() == raw.generation_mwh.to_list()
    costs = [40, 200, 132.5, 267, 5, 3]
    receipts = [0, 0, revenue1, revenue2, 0, 0]
    net = [receipt - fx * cost for receipt, cost in zip(receipts, costs, strict=True)]
    assert cash.net_cash.to_list() == pytest.approx(net, **TOL)
    assert cash.loc[2032, "residual_value"] == 15 * fx
    assert cash.loc[2033, "residual_value"] == -3 * fx
    assert cash.loc[2028, "development"] == 40 * fx
    pv_output = 50 + 100 / 1.05
    pv_cost = sum(cost * 1.05 ** (2 - i) for i, cost in enumerate(costs))
    assert result.result.lcoe_gbp_per_mwh == pytest.approx(pv_cost / pv_output, **TOL)
    assert dcf.npv == pytest.approx(
        sum(amount * 1.1 ** (2 - i) for i, amount in enumerate(net)), **TOL
    )

    case = entry.case
    capital = replace(case.plant, capital_cost_gbp={2029: 230})
    fuel = replace(case.scenario, fuel_price_gbp_per_mwh={2030: 1, 2031: 1.1})
    for changed_case, delta_lcoe, delta_npv in (
        (replace(case, plant=capital), 30 * 1.05 / pv_output, -30 * 1.1 * fx),
        (replace(case, scenario=fuel), 20 / 1.05 / pv_output, -20 / 1.1 * fx),
    ):
        changed = calculate_portfolio(
            {name: replace(entry, case=changed_case)}, include_dcf=True
        )[name]
        assert changed.dcf is not None
        assert changed.result.lcoe_gbp_per_mwh - result.result.lcoe_gbp_per_mwh == (
            pytest.approx(delta_lcoe, **TOL)
        )
        assert changed.dcf.npv - dcf.npv == pytest.approx(delta_npv, **TOL)

    revenue_only = replace(project, revenue={2030: revenue1 + 8, 2031: revenue2})
    changed = calculate_portfolio(
        {name: replace(entry, dcf_project=revenue_only)}, include_dcf=True
    )[name]
    assert changed.dcf is not None
    assert changed.dcf.npv - dcf.npv == pytest.approx(8, **TOL)
    assert changed.result.lcoe_gbp_per_mwh == result.result.lcoe_gbp_per_mwh


def test_lcoe_escalation_does_not_change_real_dcf():
    entry = load_portfolio(SAMPLE)["ie"]
    baseline = calculate_portfolio({"ie": entry}, include_dcf=True)["ie"]
    finance = replace(entry.case.financial, inflation_rate=0.04)
    changed = calculate_portfolio(
        {"ie": replace(entry, case=replace(entry.case, financial=finance))},
        include_dcf=True,
    )["ie"]
    assert baseline.dcf is not None and changed.dcf is not None
    assert changed.dcf.npv == baseline.dcf.npv
    assert changed.result.annual_cashflows.loc[2028, "development_cost_gbp"] == (
        pytest.approx(40 / 1.04**2, **TOL)
    )
    assert changed.result.annual_cashflows.loc[2031, "fuel_gbp"] == 208
    pd.testing.assert_frame_equal(
        changed.annual_project_costs, baseline.annual_project_costs
    )


def test_separate_dcf_base_year_and_cost_year_fx():
    entry = load_portfolio(SAMPLE)["ie"]
    assert entry.dcf_project is not None and entry.shared_annual_costs is not None
    rates = {2028: 1.2, 2029: 1.2, 2030: 1.2, 2031: 1.2, 2032: 1.2, 2033: 1.4}
    inputs = replace(entry.shared_annual_costs, dcf_currency_per_gbp=rates)
    project = replace(entry.dcf_project, base_year=2029)
    changed = replace(entry, shared_annual_costs=inputs, dcf_project=project)
    result = calculate_portfolio({"ie": changed}, include_dcf=True)["ie"]
    assert result.dcf is not None
    expected = (-100.016138241923 - 3 * 0.2 / 1.1**3) / 1.1
    assert result.dcf.npv == pytest.approx(expected, **TOL)
    assert result.result.lcoe_gbp_per_mwh == pytest.approx(4.461724545556, **TOL)


def test_nominal_annual_costs():
    entry = load_portfolio(SAMPLE)["gb"]
    case = entry.case
    financial = replace(
        case.financial,
        price_basis="nominal",
        inflation_rate=0.03,
        discount_rate_basis="nominal",
    )
    assert entry.dcf_project is not None and entry.shared_annual_costs is not None
    project = replace(
        entry.dcf_project, cash_flow_basis="nominal", discount_rate_basis="nominal"
    )
    costs = replace(entry.shared_annual_costs, dcf_real_price_base_year=None)
    nominal = replace(
        entry,
        case=replace(case, financial=financial),
        dcf_project=project,
        shared_annual_costs=costs,
    )
    result = calculate_portfolio({"gb": nominal}, include_dcf=True)["gb"]
    assert result.dcf is not None
    assert result.result.annual_cashflows.loc[2031, "fuel_gbp"] == 200
    assert result.dcf.npv == pytest.approx(-133.649812171300, **TOL)


def test_portfolio_cli_and_offline_replay(tmp_path):
    path = tmp_path / "inputs.json"
    path.write_bytes(SAMPLE.read_bytes())
    snapshot = tmp_path / "snapshot.json"
    dcf_csv = tmp_path / "dcf.csv"
    lcoe_csv = tmp_path / "lcoe.csv"
    output = CliRunner().invoke(
        main,
        [
            "portfolio",
            str(path),
            "--json",
            "--dcf-csv",
            str(dcf_csv),
            "--csv",
            str(lcoe_csv),
            "--replay-manifest",
            str(snapshot),
        ],
    )
    assert output.exit_code == 0, output.output
    expected = calculate_portfolio(path, include_dcf=True)
    report = json.loads(output.stdout)
    for name, member in expected.items():
        assert member.dcf is not None
        assert report[name]["dcf"]["npv"] == member.dcf.npv
        assert report[name]["lcoe_gbp_per_mwh"] == member.result.lcoe_gbp_per_mwh
        assert report[name]["provenance"]["shared_annual_costs"]["currency"] == "GBP"
    assert report["ie"]["provenance"]["shared_annual_costs"]["fx_source"].startswith(
        "Synthetic"
    )
    path.unlink()
    replay_inputs = load_replay(snapshot)
    assert replay_inputs.include_dcf
    replayed = calculate_portfolio(replay_inputs.entries, include_dcf=True)
    for name, member in replayed.items():
        pd.testing.assert_frame_equal(
            member.annual_project_costs, expected[name].annual_project_costs
        )
    replay_csv = tmp_path / "replay-dcf.csv"
    replay_lcoe = tmp_path / "replay-lcoe.csv"
    replay = CliRunner().invoke(
        main,
        [
            "replay",
            str(snapshot),
            "--json",
            "--dcf-csv",
            str(replay_csv),
            "--csv",
            str(replay_lcoe),
        ],
    )
    assert replay.exit_code == 0, replay.output
    assert replay.stdout == output.stdout
    assert replay_csv.read_bytes() == dcf_csv.read_bytes()
    assert replay_lcoe.read_bytes() == lcoe_csv.read_bytes()


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("dcf", "capex", {}, "conflict"),
        ("dcf", "operating_costs", {"2030": 0}, "conflict"),
        ("dcf", "discount_rate_basis", "nominal", "does not match"),
        ("dcf", "currency", "GBP", "must omit shared FX"),
        ("dcf", "cash_flow_basis", "nominal", "does not match"),
        ("plant", "variable_opex_gbp_per_hour", 0, "one variable O&M unit"),
        ("plant", "capital_cost_gbp", {"2029": -200}, "Capital cost.*nonnegative"),
        (
            "plant",
            "price_basis_overrides",
            {"fixed_opex_gbp": "nominal"},
            "does not match",
        ),
        ("plant", "price_base_year", 2029, "price base year"),
        ("financial", "price_basis_overrides", [], "price_basis_overrides must be"),
        ("financial", "price_base_year_overrides", [], "price overrides must be"),
        ("shared_annual_costs", "dcf_real_price_base_year", None, "requires dcf_real"),
        ("shared_annual_costs", "dcf_currency_per_gbp", {}, "Missing shared FX"),
        (
            "shared_annual_costs",
            "dcf_currency_per_gbp",
            {"2032": 0},
            "must be positive",
        ),
        ("shared_annual_costs", "fx_source", " ", "require an FX source"),
    ],
)
def test_rejects_conflicts_or_incomplete_normalization(
    tmp_path, section, key, value, match
):
    data = json.loads(SAMPLE.read_bytes())
    data["cases"]["ie"].setdefault(section, {})[key] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        calculate_portfolio(path, include_dcf=True)


def test_market_price_metadata_conflicts_are_rejected_before_overwrite(tmp_path):
    data = json.loads(SAMPLE.read_bytes())
    data["cases"].pop("ie")
    case = data["cases"]["gb"]
    del case["scenario"]["fuel_price_gbp_per_mwh"]
    case["scenario"]["market_data_csv"] = "fuel.csv"
    (tmp_path / "fuel.csv").write_text(
        "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
        "2030,real,2030,1\n2031,real,2030,1\n"
    )
    path = tmp_path / "market.json"
    path.write_text(json.dumps(data))
    result = calculate_portfolio(path, include_dcf=True)["gb"]
    assert result.dcf is not None
    assert result.dcf.npv == pytest.approx(-133.649812171300, **TOL)
    assert result.entry.scenario_sources["fuel_price_gbp_per_mwh"] == "market"
    for key, value in (
        ("price_basis_overrides", "nominal"),
        ("price_base_year_overrides", 2029),
        ("price_base_date_overrides", "2030-06"),
    ):
        case["financial"] = {key: {"fuel_price_gbp_per_mwh": value}}
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="conflicts with the market"):
            calculate_portfolio(path, include_dcf=True)


def test_missing_fx_for_exactly_offset_terminal_costs():
    entry = load_portfolio(SAMPLE)["ie"]
    assert entry.shared_annual_costs is not None
    rates = dict(entry.shared_annual_costs.dcf_currency_per_gbp)
    rates.pop(2032)
    costs = replace(entry.shared_annual_costs, dcf_currency_per_gbp=rates)
    plant = replace(entry.case.plant, residual_value_gbp={2032: 20, 2033: -3})
    changed = replace(
        entry, case=replace(entry.case, plant=plant), shared_annual_costs=costs
    )
    with pytest.raises(ValueError, match=r"Missing shared FX.*2032"):
        calculate_portfolio({"ie": changed}, include_dcf=True)


def test_timing_and_legacy_signed_residual_boundaries():
    entry = load_portfolio(SAMPLE)["gb"]
    case, project = entry.case, entry.dcf_project
    assert project is not None
    with pytest.raises(
        ValueError, match="residual_value_gbp amounts must be nonnegative"
    ):
        calculate_annual_cashflows(case.plant, case.scenario, case.financial)
    with pytest.raises(ValueError, match="Residual value must be nonnegative"):
        calculate_dcf(replace(project, residual_value={2033: -3}))
    plant = replace(case.plant, capital_cost_gbp={date(2029, 6, 30): 200})
    timed = replace(entry, case=replace(case, plant=plant))
    with pytest.raises(ValueError, match="integer cash-flow years"):
        calculate_portfolio({"gb": timed}, include_dcf=True)
    dated = replace(
        case.financial,
        dated={
            "valuation_date": "2030-12-31",
            "reporting_price_date": "2030-12",
        },
    )
    timed = replace(entry, case=replace(case, financial=dated))
    with pytest.raises(ValueError, match="cannot preserve dated LCOE payment timing"):
        calculate_portfolio({"gb": timed}, include_dcf=True)
    actual_date = date(2030, 7, 1)
    for timed in (
        replace(
            entry, case=replace(case, plant=replace(case.plant, start_year=actual_date))
        ),
        replace(
            entry,
            case=replace(
                case, financial=replace(case.financial, base_year=actual_date)
            ),
        ),
        replace(entry, dcf_project=replace(project, base_year=actual_date)),
    ):
        with pytest.raises(ValueError, match="requires an integer year"):
            calculate_portfolio({"gb": timed}, include_dcf=True)
