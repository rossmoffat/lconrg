import csv
import json
import os

import pytest
from click.testing import CliRunner

from lconrg import compare_measures
from lconrg.cli import main

from .test_refresh import CAPACITY, MEASURES, OVERRIDES, SAMPLE, capacity_edit, save


def _lines(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            (row["view"], int(row["year"]), row["metric"], row["stream"]): row
            for row in csv.DictReader(stream)
        }


def _audit(tmp_path, patch, base=SAMPLE, **kwargs):
    path = tmp_path / "audit.csv"
    report = compare_measures(
        base, overrides=patch, measures=MEASURES, audit_csv=path, **CAPACITY, **kwargs
    )
    return path, report


def test_audit_reconciles_annual_fuel_refresh_and_cli(tmp_path):
    patch = OVERRIDES / "fuel.json"
    path, report = _audit(tmp_path, patch)
    rows = _lines(path)
    assert {r["case"] for r in rows.values()} == {"ccgt"}
    assert {r["base_scenario"] for r in rows.values()} == {"base"}
    assert {r["alternative_scenario"] for r in rows.values()} == {"alternative"}
    annual = {row["year"]: row for row in report["alternative"]["annual_cashflows"]}
    for year in range(2030, 2055):
        output = rows["project", year, "generation_mwh", ""]
        assert output["alternative_value"] == "3348072.0"
        assert output["alternative_unit"] == "MWh"
        operating = rows["project", year, "operating_costs", ""]
        assert float(operating["delta"]) == pytest.approx(
            6_087_403.636363636, abs=1e-7, rel=0
        )
        assert (operating["base_price_basis"], operating["base_price_period"]) == (
            "real",
            "2026",
        )
        rate = rows["project", year, "discount_factor", ""]
        assert float(rate["alternative_value"]) == pytest.approx(1.08 ** (2029 - year))
        assert rate["alternative_valuation"] == "2029"
        assert rate["alternative_unit"] == "dimensionless"
        discounted = rows["project", year, "discounted_net_cash", ""]
        assert (
            float(discounted["alternative_value"])
            == annual[year]["discounted_net_cash"]
        )
        capacity = rows["project", year, "stream_cash", "capacity-contract"]
        assert float(capacity["alternative_value"]) == 15_750_000
        assert (
            float(rows["project", year, "stream_cash", "market"]["base_value"])
            == 284_586_120
        )
        billed = rows["project", year, "billed_kw", "capacity-contract"]
        assert billed["base_unit"] == "kW"
        assert float(billed["base_value"]) == 630_000
        assert float(billed["delta"]) == 0
    assert (
        float(rows["project", 2042, "major_maintenance", ""]["base_value"])
        == 25_000_000
    )
    assert (
        float(rows["project", 2055, "decommissioning", ""]["base_value"]) == 15_000_000
    )
    assert rows["lcoe", 2030, "fuel_gbp", ""]["delta"] != ""

    cli_csv = tmp_path / "cli-audit.csv"
    args = [
        "portfolio",
        str(SAMPLE),
        "--overrides",
        str(patch),
        "--audit-csv",
        str(cli_csv),
        "--json",
    ]
    for measure in MEASURES:
        args.extend(("--measure", measure))
    args.extend(
        ("--target", "capacity-contract", "--start-year", "2030", "--term-years", "15")
    )
    cli = CliRunner().invoke(main, args)
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.output) == report
    assert cli_csv.read_bytes() == path.read_bytes()


def test_audit_does_not_invent_cash_or_align_capex_horizons(tmp_path):
    path, _ = _audit(tmp_path, OVERRIDES / "capex.json")
    rows = _lines(path)
    removed = rows["project", 2028, "capex", ""]
    assert float(removed["base_value"]) == 200_000_000
    assert removed["alternative_value"] == removed["delta"] == ""
    assert (
        removed["delta_unavailable_reason"]
        == "horizon_mismatch;alternative:year_not_in_ledger"
    )
    assert (
        rows["project", 2030, "capex", ""]["delta_unavailable_reason"]
        == "horizon_mismatch"
    )
    raw = json.loads(SAMPLE.read_text())
    raw["cases"]["ccgt"]["shared_annual_costs"]["development_cost_gbp"] = {"2028": 0}
    base = save(tmp_path / "anchored.json", raw)
    matched = tmp_path / "matched.csv"
    compare_measures(base, overrides=OVERRIDES / "capex.json", audit_csv=matched)
    rows = _lines(matched)
    pv_change = sum(
        float(rows["project", year, "discounted_net_cash", ""]["delta"])
        for year in range(2028, 2056)
    )
    assert float(rows["project", 2028, "capex", ""]["delta"]) == -200_000_000
    assert pv_change == pytest.approx(36_740_740.74074074, abs=1e-6, rel=0)


def test_audit_keeps_missing_forecast_distinct_from_zero(tmp_path):
    prices = {str(year): 25 for year in range(2031, 2055)}
    prices["2031"] = 0
    path, report = _audit(
        tmp_path, capacity_edit(tmp_path, {"price_per_kw_year": prices})
    )
    rows = _lines(path)
    missing = rows["project", 2030, "stream_cash", "capacity-contract"]
    assert missing["alternative_value"] == ""
    assert "alternative:forecast_missing" in missing["delta_unavailable_reason"]
    assert (
        float(
            rows["project", 2031, "stream_cash", "capacity-contract"][
                "alternative_value"
            ]
        )
        == 0
    )
    assert rows["project", 2030, "operating_costs", ""]["alternative_value"] != ""
    assert rows["project", 2030, "discounted_net_cash", ""]["alternative_value"] == ""
    assert report["measures"]["capacity-break-even"]["alternative"] is not None


def test_audit_suppresses_mixed_price_basis(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["financial"]["price_base_year"] = 2025
    raw["financial"]["reporting_price_base_year"] = 2025
    raw["cases"]["ccgt"]["shared_annual_costs"]["dcf_real_price_base_year"] = 2025
    raw["cases"]["ccgt"]["annual_receipts"]["price_base_year"] = 2025
    alternative = save(tmp_path / "other.json", raw)
    path = tmp_path / "audit.csv"
    compare_measures(SAMPLE, compare=alternative, audit_csv=path)
    row = _lines(path)["project", 2030, "net_cash", ""]
    assert row["base_price_period"] == "2026"
    assert row["alternative_price_period"] == "2025"
    assert row["base_value"] and row["alternative_value"]
    assert row["delta"] == ""
    assert row["delta_unavailable_reason"] == "reporting_period_mismatch"


@pytest.mark.parametrize(
    "variant", ["existing", "source", "symlink", "broken_symlink", "race"]
)
def test_audit_never_replaces_an_existing_destination(tmp_path, monkeypatch, variant):
    raw = json.loads(SAMPLE.read_text())
    base = save(tmp_path / "base.json", raw)
    patch = OVERRIDES / "fuel.json"
    output = tmp_path / "audit.csv"
    before = base.read_bytes()
    if variant == "existing":
        output.write_text("keep", encoding="utf-8")
    elif variant == "source":
        output = base
    elif variant in ("symlink", "broken_symlink"):
        output.symlink_to(base if variant == "symlink" else tmp_path / "unwritten")
    else:
        link = os.link

        def race(source, target):
            output.write_text("concurrent", encoding="utf-8")
            link(source, target)

        monkeypatch.setattr(os, "link", race)

    with pytest.raises(FileExistsError):
        compare_measures(base, overrides=patch, audit_csv=output)
    assert base.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))
    if variant in ("existing", "race"):
        assert output.read_text() == ("keep" if variant == "existing" else "concurrent")
    if variant == "broken_symlink":
        assert output.is_symlink() and not (tmp_path / "unwritten").exists()


def test_cli_rejects_comparison_audit_without_comparison(tmp_path):
    output = tmp_path / "audit.csv"
    result = CliRunner().invoke(
        main, ["portfolio", str(SAMPLE), "--audit-csv", str(output)]
    )
    assert result.exit_code == 1
    assert "requires --overrides or --compare" in result.output
    assert not output.exists()


def test_audit_with_no_annual_values_does_not_publish_empty_file(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    for key in ("dcf", "annual_receipts", "shared_annual_costs"):
        del raw["cases"]["ccgt"][key]
    base = save(tmp_path / "plant-only.json", raw)
    output = tmp_path / "empty.csv"
    with pytest.raises(ValueError, match="no annual values to audit"):
        compare_measures(base, compare=base, audit_csv=output)
    assert not output.exists()
