"""Check plantless DCF, zero dispatch and genuine zero cost through batch APIs."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    PortfolioEntry,
    calculate_annual_revenue,
    calculate_portfolio,
    load_portfolio,
)
from lconrg.cli import main

SAMPLE = (
    Path(__file__).resolve().parents[1] / "samples/portfolio/annual-metric-status.json"
)
TOL = {"rel": 0, "abs": 1e-12}


def test_lcoe_status_and_independent_annual_cash_flows():
    entries = load_portfolio(SAMPLE)
    revenue = calculate_annual_revenue(
        {2031: 0},
        currency="GBP",
        contracted_capacity_mw=1,
        capacity_derating_fraction=0.8,
        capacity_price_per_kw_year=0.165,
    )
    assert revenue.loc[2031, "capacity_revenue"] == pytest.approx(132, **TOL)
    only = entries["dcf-only"]
    assert only.case is None
    python_only = PortfolioEntry(
        dcf_project=replace(only.dcf_project, revenue=revenue.total_revenue)
    )
    members = calculate_portfolio(
        {**entries, "python-only": python_only}, include_dcf=True
    )
    for name, status in (
        ("dcf-only", "not_requested"),
        ("python-only", "not_requested"),
        ("zero-dispatch", "unavailable"),
    ):
        member = members[name]
        assert member.lcoe_status == status
        assert member.result is None
        assert member.finance is None
        assert member.dcf.npv == pytest.approx(-100 + 132 / 1.1, **TOL)
        assert member.dcf.annual_cashflows.loc[2031, "revenue"] == pytest.approx(
            132, **TOL
        )

    zero = members["zero-lcoe"]
    assert zero.lcoe_status == "calculated"
    assert zero.result.lcoe_gbp_per_mwh == 0
    assert zero.result.annual_cashflows.loc[2031, "generation_mwh"] == 60

    shared = members["shared-costs"]
    assert shared.lcoe_status == "calculated"
    assert shared.annual_project_costs.loc[2030, "capital_gbp"] == 120
    assert shared.annual_project_costs.loc[2031, "fixed_opex_gbp"] == 12
    assert shared.result.lcoe_gbp_per_mwh == pytest.approx((120 * 1.1 + 12) / 60, **TOL)
    assert shared.dcf.npv == pytest.approx(-120 + (165 - 12) / 1.1, **TOL)


def test_cli_and_offline_replay_preserve_lcoe_status(tmp_path):
    runner = CliRunner()
    manifest = tmp_path / "mixed.json"
    manifest.write_bytes(SAMPLE.read_bytes())
    cash = tmp_path / "cash.csv"
    dcf = tmp_path / "dcf.csv"
    replay = tmp_path / "replay.json"
    args = ["portfolio", str(manifest), "--dcf"]
    human = runner.invoke(main, args, terminal_width=120)
    assert human.exit_code == 0, human.output
    assert human.output.count("LCOE not calculated") == 2
    assert "2.40" in human.output and "GBP 19.09" in human.output
    report = runner.invoke(
        main,
        args
        + [
            "--json",
            "--csv",
            str(cash),
            "--dcf-csv",
            str(dcf),
            "--replay-manifest",
            str(replay),
        ],
    )
    assert report.exit_code == 0, report.output
    data = json.loads(report.stdout)
    assert data["dcf-only"]["lcoe_status"] == "not_requested"
    assert data["zero-dispatch"]["lcoe_status"] == "unavailable"
    for name in ("dcf-only", "zero-dispatch"):
        assert data[name]["lcoe_gbp_per_mwh"] is None
        assert data[name]["dcf"]["npv"] == pytest.approx(20, **TOL)
        assert "cost_breakdown_gbp_per_mwh" not in data[name]
    assert data["zero-lcoe"]["lcoe_gbp_per_mwh"] == 0
    assert data["zero-lcoe"]["discounted_generation_mwh"] > 0
    assert data["shared-costs"]["lcoe_gbp_per_mwh"] == pytest.approx(2.4, **TOL)
    rows = pd.read_csv(cash)
    assert rows["case"].drop_duplicates().tolist() == ["zero-lcoe", "shared-costs"]
    assert rows.loc[rows["case"].eq("zero-lcoe"), "annual_lcoe_gbp_per_mwh"].item() == 0
    assert pd.read_csv(dcf)["case"].drop_duplicates().tolist() == [
        "dcf-only",
        "zero-dispatch",
        "shared-costs",
    ]
    manifest.unlink()
    replay_cash = tmp_path / "replay-cash.csv"
    replay_dcf = tmp_path / "replay-dcf.csv"
    repeated = runner.invoke(
        main,
        [
            "replay",
            str(replay),
            "--json",
            "--csv",
            str(replay_cash),
            "--dcf-csv",
            str(replay_dcf),
        ],
    )
    assert repeated.exit_code == 0, repeated.output
    assert repeated.stdout == report.stdout
    assert replay_cash.read_bytes() == cash.read_bytes()
    assert replay_dcf.read_bytes() == dcf.read_bytes()
    replay_human = runner.invoke(main, ["replay", str(replay)], terminal_width=120)
    assert replay_human.output == human.output


@pytest.mark.parametrize("case_name", ["dcf-only", "zero-dispatch"])
@pytest.mark.parametrize(
    ("basis_fields", "message"),
    [
        ({"cash_flow_basis": None}, "cash_flow_basis must be"),
        ({"discount_rate_basis": None}, "cash_flow_basis must be"),
        (
            {"cash_flow_basis": None, "discount_rate_basis": None},
            "cash_flow_basis must be",
        ),
        (
            {"cash_flow_basis": "real", "discount_rate_basis": None},
            "override requires discount_rate_basis",
        ),
        (
            {"cash_flow_basis": None, "discount_rate_basis": "real"},
            "cash_flow_basis must be",
        ),
        (
            {"cash_flow_basis": "real", "discount_rate_basis": "nominal"},
            "does not match",
        ),
        (
            {"cash_flow_basis": "nominal", "discount_rate_basis": "real"},
            "does not match",
        ),
    ],
)
def test_portfolio_explicit_invalid_basis(tmp_path, case_name, basis_fields, message):
    data = json.loads(SAMPLE.read_text())
    member = data["cases"][case_name]
    project = member["dcf"]
    project.pop("cash_flow_basis")
    project.pop("discount_rate_basis", None)
    project.update(base_year=2030, discount_rate=0.1, **basis_fields)
    data["cases"] = {case_name: member}
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=message):
        calculate_portfolio(path, include_dcf=True)
    replay = tmp_path / "replay.json"
    output = CliRunner().invoke(
        main,
        ["portfolio", str(path), "--dcf", "--json", "--replay-manifest", str(replay)],
    )
    assert output.exit_code == 1, output.output
    assert message in output.output
    assert not output.stdout
    assert not replay.exists()


@pytest.mark.parametrize("basis", [None, "real", "nominal"])
def test_plantless_basis_omission_and_paired_declarations(tmp_path, basis):
    data = json.loads(SAMPLE.read_text())
    member = data["cases"]["dcf-only"]
    project = member["dcf"]
    if basis is None:
        del project["cash_flow_basis"], project["discount_rate_basis"]
    else:
        project.update(cash_flow_basis=basis, discount_rate_basis=basis)
    data["cases"] = {"dcf-only": member}
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps(data))

    result = calculate_portfolio(path, include_dcf=True)["dcf-only"]
    assert result.dcf.npv == pytest.approx(-100 + 132 / 1.1, **TOL)
    expected_source = None if basis is None else "dcf"
    assert result.dcf_discount_rate_source == expected_source

    replay = tmp_path / "replay.json"
    runner = CliRunner()
    output = runner.invoke(
        main,
        ["portfolio", str(path), "--dcf", "--json", "--replay-manifest", str(replay)],
    )
    assert output.exit_code == 0, output.output
    dcf = json.loads(output.stdout)["dcf-only"]["dcf"]
    assert dcf["npv"] == result.dcf.npv
    if basis is None:
        assert {
            "cash_flow_basis",
            "discount_rate_basis",
            "discount_rate_source",
        }.isdisjoint(dcf)
    else:
        assert dcf["cash_flow_basis"] == dcf["discount_rate_basis"] == basis
        assert dcf["discount_rate_source"] == expected_source
    path.unlink()
    replayed = runner.invoke(main, ["replay", str(replay), "--json"])
    assert replayed.exit_code == 0, replayed.output
    assert replayed.stdout == output.stdout


def test_dcf_only_csv_has_no_lcoe_rows(tmp_path):
    data = json.loads(SAMPLE.read_text())
    data["cases"] = {"dcf-only": data["cases"]["dcf-only"]}
    path = tmp_path / "only.json"
    path.write_text(json.dumps(data))
    cash = tmp_path / "empty.csv"
    result = CliRunner().invoke(
        main, ["portfolio", str(path), "--dcf", "--csv", str(cash)]
    )
    assert result.exit_code == 0, result.output
    rows = pd.read_csv(cash)
    assert rows.empty
    assert "annual_lcoe_gbp_per_mwh" in rows


def test_zero_dispatch_only_waives_lcoe_when_project_is_evaluated():
    entries = load_portfolio(SAMPLE)
    entry = entries["zero-dispatch"]
    with pytest.raises(ValueError, match="Lifetime discounted generation"):
        calculate_portfolio({"idle": entry})
    with pytest.raises(ValueError, match="Lifetime discounted generation"):
        calculate_portfolio(
            {"idle": replace(entry, dcf_project=None)}, include_dcf=True
        )
    with pytest.raises(ValueError, match="DCF enabled"):
        calculate_portfolio({"only": entries["dcf-only"]})
    invalid_scenario = replace(entry.case.scenario, load_factor=-1)
    invalid = replace(entry, case=replace(entry.case, scenario=invalid_scenario))
    with pytest.raises(ValueError, match="Load factor"):
        calculate_portfolio({"invalid": invalid}, include_dcf=True)


def test_shared_costs_still_value_zero_dispatch_dcf():
    entry = load_portfolio(SAMPLE)["shared-costs"]
    case = replace(entry.case, scenario=replace(entry.case.scenario, load_factor=0))
    result = calculate_portfolio({"idle": replace(entry, case=case)}, include_dcf=True)[
        "idle"
    ]
    assert result.lcoe_status == "unavailable"
    assert result.result is None
    assert result.dcf.annual_cashflows.loc[2031, "generation_mwh"] == 0
    assert result.dcf.npv == pytest.approx(-120 + (165 - 12) / 1.1, **TOL)


@pytest.mark.parametrize(
    ("capacity", "availability", "load", "hourly_opex"),
    [(1e-300, 1e-300, 1, 0), (1e-300, 1, 0, 1e300)],
)
def test_out_of_range_ledger_is_not_valid_zero_dispatch(
    capacity, availability, load, hourly_opex
):
    entry = load_portfolio(SAMPLE)["zero-dispatch"]
    plant = replace(
        entry.case.plant,
        capacity_mw=capacity,
        availability=availability,
        variable_opex_gbp_per_hour=hourly_opex,
    )
    scenario = replace(entry.case.scenario, load_factor=load)
    invalid = replace(entry, case=replace(entry.case, plant=plant, scenario=scenario))
    with pytest.raises(ValueError, match="Lifetime discounted generation"):
        calculate_portfolio({"out-of-range": invalid}, include_dcf=True)
