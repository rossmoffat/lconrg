"""Independently reconcile a mixed-price GBP case through both dated models."""

import csv
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import (
    calculate_measure,
    calculate_portfolio,
    capture_replay,
    load_portfolio,
)
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/shared-dated-gbp.json"
PENNY = {"rel": 0, "abs": 0.005}
RATE_TOL = {"rel": 0, "abs": 1e-6}


@pytest.fixture
def entry():
    return load_portfolio(SAMPLE)["ccgt"]


def _value(entry):
    return calculate_portfolio(
        {"ccgt": entry}, include_dcf=True, include_inflation_audit=True
    )["ccgt"]


def test_shared_nominal_cash_and_dated_value(entry):
    result = _value(entry)
    cash = result.normalized_project_costs
    raw = result.annual_project_costs
    lcoe = result.result
    dcf = result.dcf
    assert cash is not None and raw is not None
    assert lcoe is not None and lcoe.tariffs is not None and dcf is not None
    assert raw.capital_gbp.tolist() == [100_000_000, 0, 0]
    assert raw.fixed_opex_gbp.tolist() == [0, 9_000_000, 9_000_000]
    assert cash.generation_mwh.tolist() == [0, 500_000, 500_000]
    assert cash.fuel_gbp.tolist() == raw.fuel_gbp.tolist() == [0, 6_000_000, 8_000_000]
    assert "discount_factor" not in cash

    dates = ["2027-03-31", "2028-03-31", "2029-03-31"]
    assert dcf.valuation_date == "2027-04-01"
    assert dcf.annual_cashflows.payment_date.tolist() == dates
    assert cash.payment_date_ordinal.tolist() == [
        date.fromisoformat(day).toordinal() for day in dates
    ]
    assert dcf.annual_cashflows.discount_factor.tolist() == pytest.approx(
        [1.11 ** (1 / 365.25), 1.11 ** (-365 / 365.25), 1.11 ** (-730 / 365.25)]
    )
    receipts = dcf.annual_cashflows.revenue
    assert receipts.tolist() == [0, 25_000_000, 29_000_000]
    actual_costs = lcoe.annual_cashflows.total_cost_gbp
    assert actual_costs.tolist() == pytest.approx(
        [104_516_144.88, 15_225_559.71, 17_410_070.91], **PENNY
    )
    assert (receipts - dcf.annual_cashflows.net_cash).tolist() == pytest.approx(
        actual_costs.tolist(), **PENNY
    )
    assert lcoe.tariffs.discounted_cost_gbp == pytest.approx(132_396_134.96, **PENNY)
    assert lcoe.tariffs.inflation_linked_gbp_per_mwh == pytest.approx(
        150.398079, **RATE_TOL
    )
    assert dcf.npv == pytest.approx(-86_331_590.25, **PENNY)

    rows = {
        (line, row.payment_date): row
        for row in result.shared_cost_inflation_audit
        for line in row.cost_lines
    }
    for line, payment, month, level in (
        ("capital_gbp", dates[0], "2026-07", 100),
        ("fixed_opex_gbp", dates[1], "2026-12", 104),
    ):
        row = rows[line, payment]
        assert row.price_base_month == month
        assert row.base_cpi == level
        assert row.base_cpi_source == "actual"
        assert row.payment_cpi_source == "forecast"
        assert row.actuals_vintage == "synthetic-2026-12"
    fuel = rows["fuel_gbp", dates[1]]
    assert fuel.treatment == "nominal_no_uplift"
    assert fuel.applied_multiplier == 1
    assert fuel.base_cpi is None and fuel.payment_cpi is None


def test_equivalent_explicit_nominal_cost_inputs(entry):
    case = entry.case
    nominal = replace(
        entry,
        case=replace(
            case,
            plant=replace(
                case.plant,
                capital_cost_gbp={2027: 100_000_000 * 1.04 * 1.02 ** (3 / 12)},
                fixed_opex_gbp={
                    year: 9_000_000 * 1.02 ** (months / 12)
                    for year, months in ((2028, 15), (2029, 27))
                },
                price_base_date_overrides={},
            ),
            financial=replace(
                case.financial, price_basis="nominal", price_basis_overrides={}
            ),
        ),
    )
    mixed, explicit = _value(entry), _value(nominal)
    pd.testing.assert_frame_equal(
        mixed.normalized_project_costs, explicit.normalized_project_costs
    )
    pd.testing.assert_frame_equal(
        mixed.dcf.annual_cashflows, explicit.dcf.annual_cashflows
    )
    assert mixed.dcf.npv == pytest.approx(explicit.dcf.npv, **PENNY)
    assert mixed.result.tariffs.inflation_linked_gbp_per_mwh == pytest.approx(
        explicit.result.tariffs.inflation_linked_gbp_per_mwh, **RATE_TOL
    )


def test_independent_valuation_date_reporting_month_and_real_lcoe_hurdle(entry):
    original = _value(entry)
    case = entry.case
    finance = case.financial
    changed = _value(
        replace(
            entry,
            case=replace(
                case,
                financial=replace(
                    finance,
                    discount_rate=0.07,
                    discount_rate_basis="real",
                    dated={**finance.dated, "reporting_price_date": "2027-05"},
                ),
            ),
            shared_annual_costs=replace(
                entry.shared_annual_costs, dcf_valuation_date="2027-03-31"
            ),
        )
    )
    real = changed.result
    assert real is not None and real.tariffs is not None
    assert real.pricing_metadata.discount_rate_basis == "real"
    assert real.tariffs.reporting_price_date == "2027-05"
    assert real.annual_cashflows.discount_factor.tolist() == pytest.approx(
        [
            1.07 ** (-days / 365.25) * 1.02 ** ((4 - months) / 12)
            for days, months in ((-1, 3), (365, 15), (730, 27))
        ]
    )
    pd.testing.assert_frame_equal(
        original.normalized_project_costs, changed.normalized_project_costs
    )
    assert changed.dcf.annual_cashflows.discount_factor.iloc[0] == 1
    assert changed.dcf.npv == pytest.approx(
        original.dcf.npv / 1.11 ** (1 / 365.25), **PENNY
    )


@pytest.mark.parametrize(
    ("section", "updates", "error"),
    [
        ("shared_annual_costs", {"dcf_valuation_date": None}, "cannot preserve dated"),
        ("shared_annual_costs", {"dcf_valuation_date": "2028-04-01"}, "dcf.base_year"),
        ("shared_annual_costs", {"fx_source": "test"}, "GBP only"),
        ("dcf_project", {"currency": "EUR"}, "GBP only"),
        (
            "dcf_project",
            {"cash_flow_basis": "real", "discount_rate_basis": "real"},
            "nominal GBP",
        ),
        ("dcf_project", {"revenue": {date(2028, 4, 1): 5}}, "integer cash-flow years"),
        ("dcf_project", {"capex": {2027: 5}}, "conflicts with shared"),
    ],
)
def test_rejects_unsupported_combinations(entry, section, updates, error):
    with pytest.raises(ValueError, match=error):
        _value(replace(entry, **{section: replace(getattr(entry, section), **updates)}))


def test_missing_cpi_is_actionable(entry):
    case = entry.case
    finance = case.financial
    settings = dict(finance.dated)
    del settings["inflation_forecast"]
    with pytest.raises(ValueError, match="Inflation forecast does not cover 2027"):
        _value(
            replace(
                entry, case=replace(case, financial=replace(finance, dated=settings))
            )
        )
    del settings["inflation_actuals"]
    with pytest.raises(ValueError, match="require a CPI path"):
        _value(
            replace(
                entry, case=replace(case, financial=replace(finance, dated=settings))
            )
        )


def test_cli_and_replay_use_identical_dated_cash_and_audit(tmp_path):
    source = tmp_path / "case.json"
    source.write_bytes(SAMPLE.read_bytes())
    snapshot = tmp_path / "replay.json"
    dcf = tmp_path / "dcf.csv"
    audit = tmp_path / "audit.csv"
    runner = CliRunner()
    measure = runner.invoke(
        main, ["portfolio", str(source), "--measure", "project-npv", "--json"]
    )
    assert measure.exit_code == 0, measure.output
    assert json.loads(measure.output)["valuation_date"] == "2027-04-01"
    assert calculate_measure(source, measure="project-npv").npv == pytest.approx(
        -86_331_590.25, **PENNY
    )
    original = runner.invoke(
        main,
        [
            "portfolio",
            str(source),
            "--json",
            "--dcf-csv",
            str(dcf),
            "--inflation-audit-csv",
            str(audit),
            "--replay-manifest",
            str(snapshot),
        ],
    )
    assert original.exit_code == 0, original.output
    original_cash, original_audit = dcf.read_bytes(), audit.read_bytes()
    source.unlink()
    dcf.unlink()
    audit.unlink()
    replayed = runner.invoke(
        main,
        [
            "replay",
            str(snapshot),
            "--json",
            "--dcf-csv",
            str(dcf),
            "--inflation-audit-csv",
            str(audit),
        ],
    )
    assert replayed.exit_code == 0, replayed.output
    assert json.loads(replayed.output) == json.loads(original.output)
    assert dcf.read_bytes() == original_cash
    assert audit.read_bytes() == original_audit


def test_zero_generation_still_exports_dated_cost_audit(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["cases"]["ccgt"]["scenario"]["load_factor"] = 0
    source = tmp_path / "zero.json"
    source.write_text(json.dumps(raw))
    audit = tmp_path / "audit.csv"
    output = CliRunner().invoke(
        main,
        [
            "portfolio",
            str(source),
            "--dcf",
            "--json",
            "--inflation-audit-csv",
            str(audit),
        ],
    )
    assert output.exit_code == 0, output.output
    result = json.loads(output.output)["ccgt"]
    assert result["lcoe_status"] == "unavailable"
    assert result["dcf"]["npv"] < 0
    with audit.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["cost_lines"] == "capital_gbp"
    assert rows[0]["payment_date"] == "2027-03-31"


def test_annual_shared_replay_retains_legacy_record():
    annual = SAMPLE.with_name("shared-annual-costs.json")
    _, snapshot = capture_replay(annual, portfolio=True, include_dcf=True)
    shared = json.loads(snapshot)["resolved"]["gb"]["shared_annual_costs"]
    assert set(shared) == {
        "development_cost_gbp",
        "dcf_real_price_base_year",
        "dcf_currency_per_gbp",
        "fx_source",
    }


def test_rejects_conflicting_variable_price_months(entry):
    case = entry.case
    plant = replace(
        case.plant,
        variable_opex_gbp_per_hour=1000,
        price_base_date_overrides={
            "variable_opex_gbp_per_hour": "2026-07",
            "variable_opex_gbp_per_mwh": "2026-12",
        },
    )
    with pytest.raises(
        ValueError, match="Choose one set of variable O&M price overrides"
    ):
        _value(replace(entry, case=replace(case, plant=plant)))
