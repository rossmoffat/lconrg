"""Exercise the CLI's data and error paths."""

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg.cli import main


def test_saved_cases_compare_and_export_cashflows(tmp_path):
    runner = CliRunner()
    example = runner.invoke(main, ["example"])
    assert example.exit_code == 0
    data = json.loads(example.stdout)
    base = tmp_path / "base.json"
    base.write_text(example.stdout, encoding="utf-8")
    comparison = tmp_path / "comparison.json"
    data["scenario"]["fuel_price_gbp_per_mwh"] = {
        str(year): 40 for year in range(2030, 2055)
    }
    comparison.write_text(json.dumps(data), encoding="utf-8")
    csv = tmp_path / "cashflows.csv"
    args = ["run", str(base), "--compare", str(comparison), "--csv", str(csv), "--json"]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert (
        summary["Comparison"]["lcoe_gbp_per_mwh"] > summary["Base"]["lcoe_gbp_per_mwh"]
    )
    ledger = pd.read_csv(csv)
    assert set(ledger["case"]) == {"Base", "Comparison"}
    assert (
        ledger.loc[ledger["year"] == 2028, "capital_gbp"].tolist() == [200_000_000] * 2
    )

    original = csv.read_bytes()
    result = runner.invoke(main, args)
    assert result.exit_code == 1
    assert csv.read_bytes() == original


def test_incomplete_profile_is_a_cli_error(tmp_path):
    runner = CliRunner()
    data = json.loads(runner.invoke(main, ["example"]).stdout)
    data["scenario"]["load_factor"] = {"2030": 0.5}
    case = tmp_path / "incomplete.json"
    case.write_text(json.dumps(data), encoding="utf-8")

    result = runner.invoke(main, ["run", str(case)])
    assert result.exit_code == 1
    assert "Load factor has missing years: 2031" in result.output


def test_wizard_accepts_defaults_and_exports(tmp_path):
    csv = tmp_path / "wizard.csv"
    # Accept each default and decline the comparison.
    result = CliRunner().invoke(main, ["wizard", "--csv", str(csv)], input="\n" * 18)
    assert result.exit_code == 0, result.output
    assert "LCOE Scenario Lab" in result.output
    assert pd.read_csv(csv)["year"].min() == 2028


def test_wizard_preserves_sparse_capital_and_custom_operating_assumptions(tmp_path):
    csv = tmp_path / "custom.csv"
    answers = [
        "",
        "",
        "",
        "",
        "",  # Plant defaults.
        "2027=120, 2027=260",  # Reject the duplicate year.
        "2030=100, 2027=120, 2029=260",  # Spend before and during operation.
        "",
        "",
        "",
        "50",  # O&M and intensity defaults, 50% capture.
        "",
        "",
        "",
        "20.5",
        "1000",  # Default load and prices, £20.50/t and 1000 hr.
        "2031",
        "10",  # Discount base year and rate.
        "n",  # No comparison.
    ]
    result = CliRunner().invoke(
        main, ["wizard", "--csv", str(csv)], input="\n".join(answers) + "\n"
    )
    assert result.exit_code == 0, result.output
    assert "Enter only one amount for 2027." in result.output

    ledger = pd.read_csv(csv).set_index("year")
    assert ledger.loc[2027:2030, "capital_gbp"].tolist() == [
        120_000_000,
        0,
        260_000_000,
        100_000_000,
    ]
    assert ledger.loc[2030, "discount_factor"] == pytest.approx(1.1)
    generation = 700 * 0.91 * 0.60 * 1000
    assert ledger.loc[2030, "generation_mwh"] == pytest.approx(generation)
    assert ledger.loc[2030, "carbon_transport_storage_gbp"] == pytest.approx(
        generation / 0.55 * 0.185 * 0.50 * 20.5
    )


def _plain(output):
    return " ".join(output.split())


def test_demo_labels_annualised_capital_and_fixed_om():
    result = CliRunner().invoke(main, ["demo"])
    assert result.exit_code == 0, result.output
    output = _plain(result.output)
    assert "Base annualised capital + fixed O&M: £83.52/kW-year" in output
    assert "negative" not in output


def test_negative_price_profile_year_adds_note(tmp_path):
    runner = CliRunner()
    data = json.loads(runner.invoke(main, ["example"]).stdout)
    data["scenario"]["carbon_price_gbp_per_tonne"] = {
        str(year): -5 if year == 2040 else 65 for year in range(2030, 2055)
    }
    case = tmp_path / "negative.json"
    case.write_text(json.dumps(data), encoding="utf-8")

    result = runner.invoke(main, ["run", str(case)])
    assert result.exit_code == 0, result.output
    assert "Base note: negative carbon prices are included as entered" in _plain(
        result.output
    )


def test_negative_comparison_fuel_price_note_names_the_case():
    result = CliRunner().invoke(main, ["demo", "--fuel-price", "-10"])
    assert result.exit_code == 0, result.output
    output = _plain(result.output)
    assert "Comparison note: negative fuel prices" in output
    assert "Base note" not in output


@pytest.mark.parametrize("schedule", ["1799=10", "2401=10"])
def test_wizard_capital_years_use_shared_limits(schedule):
    import click

    from lconrg.cli import _capital_schedule

    with pytest.raises(click.BadParameter, match="from 1800 to 2400"):
        _capital_schedule(schedule)


def test_run_rejects_outlying_spend_before_allocating_years(tmp_path, monkeypatch):
    def unexpected_year_index(*args, **kwargs):
        pytest.fail("RangeIndex was constructed before validating the combined span.")

    runner = CliRunner()
    data = json.loads(runner.invoke(main, ["example"]).stdout)
    data["plant"]["decommissioning_gbp"] = {"3030": 1}
    case = tmp_path / "overlong.json"
    case.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr("lconrg.scenario.pd.RangeIndex", unexpected_year_index)

    result = runner.invoke(main, ["run", str(case)])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Ledger spans 2028 to 3030" in result.output
    assert "Check the spending years and plant lifetime." in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "field", ["major_maintenance_gbp", "decommissioning_gbp", "residual_value_gbp"]
)
@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        (1000, "must be a year-to-amount object"),
        (None, "must be a year-to-amount object"),
        ([1000], "must be a year-to-amount object"),
        ({"not-a-year": 1000}, "must map integer years to amounts"),
        ({"2032": "1000"}, "for 2032 must be a finite number"),
    ],
)
def test_run_rejects_malformed_whole_life_schedules(
    tmp_path, field, schedule, expected
):
    runner = CliRunner()
    data = json.loads(runner.invoke(main, ["example"]).stdout)
    data["plant"][field] = schedule
    case = tmp_path / "malformed.json"
    case.write_text(json.dumps(data), encoding="utf-8")

    result = runner.invoke(main, ["run", str(case)])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert f"{field} {expected}" in result.output
    assert "Traceback" not in result.output


def test_run_keeps_valid_whole_life_costs_after_operations(tmp_path):
    runner = CliRunner()
    data = json.loads(runner.invoke(main, ["example"]).stdout)
    data["plant"].update(
        major_maintenance_gbp={"2032": 11},
        decommissioning_gbp={"2058": 22},
        residual_value_gbp={"2058": 33},
    )
    case = tmp_path / "whole-life.json"
    case.write_text(json.dumps(data), encoding="utf-8")
    csv = tmp_path / "whole-life.csv"

    result = runner.invoke(main, ["run", str(case), "--csv", str(csv), "--json"])
    assert result.exit_code == 0, result.output
    ledger = pd.read_csv(csv).set_index("year")
    assert ledger.index.min() == 2028
    assert ledger.loc[2032, "major_maintenance_gbp"] == 11
    assert ledger.loc[2058, "decommissioning_gbp"] == 22
    assert ledger.loc[2058, "residual_value_gbp"] == -33
    assert ledger.loc[2058, "generation_mwh"] == 0
