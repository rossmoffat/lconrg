"""Batch parity, provenance and all-or-nothing exports."""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, calculate_portfolio, load_case, load_portfolio
from lconrg.cli import main

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples/portfolio/ten-technologies.json"
GAS = ROOT / "samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json"
DATED = ROOT / "tests/fixtures/pricing/dated-stub.json"


def manifest(tmp_path, cases, **kwargs):
    path = tmp_path / "batch.json"
    path.write_text(json.dumps({"cases": cases, **kwargs}))
    return path


def test_ten_technologies_match_single_case_engine(tmp_path, monkeypatch):
    data = json.loads(SAMPLE.read_text())
    reads = []
    original = Path.read_bytes

    def track(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    members = calculate_portfolio(SAMPLE)
    assert reads == [SAMPLE.parent / data["markets"]["gas"]]
    assert list(members) == list(data["cases"])
    assert len(members) == 10
    for name, raw in data["cases"].items():
        scenario = raw["scenario"]
        if "market" in raw:
            scenario["market_data_csv"] = str(
                SAMPLE.parent / data["markets"][raw["market"]]
            )
        single = {
            "plant": raw["plant"],
            "scenario": scenario,
            "financial": {**data["financial"], **raw.get("financial", {})},
        }
        path = tmp_path / "single.json"
        path.write_text(json.dumps(single))
        case = load_case(path)
        expected = calculate_lcoe(case.plant, case.scenario, case.financial)
        assert members[name].entry.case == case
        result = members[name].result
        pd.testing.assert_frame_equal(
            result.annual_cashflows, expected.annual_cashflows, check_exact=True
        )
        assert result.lcoe_gbp_per_mwh == expected.lcoe_gbp_per_mwh
    assert members["offshore-wind"].finance.rate_source == "plant"
    assert members["biomass"].finance.rate == 0.07
    assert members["biomass"].hurdle_source == "case"
    assert members["offshore-wind"].hurdle_source == "plant"
    assert members["solar"].hurdle_source == "shared"
    assert members["solar"].entry.market_profile is None
    assert set(members["open-cycle"].entry.case.scenario.fuel_price_gbp_per_mwh) == set(
        range(2031, 2046)
    )


def test_cli_outputs(tmp_path):
    csv_path = tmp_path / "all.csv"
    args = ["portfolio", str(SAMPLE)]
    runner = CliRunner()
    output = runner.invoke(main, args + ["--json", "--csv", str(csv_path)])
    assert output.exit_code == 0, output.output
    report = json.loads(output.output)
    assert list(report) == list(load_portfolio(SAMPLE))
    assert report["combined-cycle"]["lcoe_gbp_per_mwh"] == pytest.approx(92.20491267)
    source = report["gas-engine"]["provenance"]
    assert source["market"] == "gas"
    assert source["market_price_base_year"] == 2024
    assert source["load_factor"]["2031"] == 0.16
    assert source["scenario_sources"]["fuel_price_gbp_per_mwh"] == "market"
    assert report["offshore-wind"]["finance"]["rate"] == 0.08
    assert (
        report["biomass"]["provenance"]["financial_sources"]["discount_rate"] == "case"
    )
    df = pd.read_csv(csv_path)
    assert list(df["case"].unique()) == list(report)
    assert df.groupby(
        "case"
    ).discounted_generation_mwh.sum().to_dict() == pytest.approx(
        {k: v["discounted_generation_mwh"] for k, v in report.items()}
    )
    table = runner.invoke(main, args, terminal_width=120)
    assert table.exit_code == 0
    assert "combined-cycle" in table.output and "92.20" in table.output
    held = csv_path.read_bytes()
    assert runner.invoke(main, args + ["--csv", str(csv_path)]).exit_code == 1
    assert csv_path.read_bytes() == held


def test_file_relative_markets_and_precedence(tmp_path):
    base = {"case_file": str(GAS)}
    path = manifest(
        tmp_path,
        {
            "a": base,
            "b": {
                **base,
                "financial": {"discount_rate": 0.09},
                "scenario": {"load_factor": 0.8},
            },
        },
        financial={"discount_rate": 0.04},
    )
    entries = load_portfolio(path)
    assert entries["a"].case.scenario == load_case(GAS).scenario
    assert entries["b"].case.scenario.load_factor == 0.8
    assert entries["b"].scenario_sources["hours_in_year"] == "case_file"
    assert entries["a"].financial_sources["discount_rate"] == "shared"
    results = calculate_portfolio(entries)
    assert results["a"].finance.rate == 0.04
    assert results["b"].finance.rate == 0.09
    assert (
        calculate_portfolio({"direct": entries["a"].case})[
            "direct"
        ].result.lcoe_gbp_per_mwh
        == results["a"].result.lcoe_gbp_per_mwh
    )


def test_common_hurdle_and_dated_exports(tmp_path):
    path = manifest(
        tmp_path,
        {"first": {"case_file": str(DATED)}, "second": {"case_file": str(DATED)}},
        financial={"use_common_discount_rate": True, "discount_rate": 0.05},
    )
    results = calculate_portfolio(path, include_inflation_audit=True)
    assert results["first"].finance.rate == 0.05
    assert results["first"].finance.rate_source == "portfolio"
    audit = tmp_path / "audit.csv"
    out = CliRunner().invoke(
        main, ["portfolio", str(path), "--inflation-audit-csv", str(audit), "--json"]
    )
    assert out.exit_code == 0, out.output
    with audit.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["case"] for row in rows} == {"first", "second"}
    assert len(rows) == 2 * len(results["first"].result.inflation_audit)


@pytest.mark.parametrize(
    ("cases", "reason"),
    [
        ({}, "at least one"),
        ({"=bad": {"case_file": str(GAS)}}, "identifier"),
        ({"bad": {"case_file": str(GAS), "plant": {}}}, "either"),
        ({"bad": {"case_file": str(GAS), "typo": 0}}, "typo"),
        ({"bad": {"case_file": str(GAS), "market": "missing"}}, "Unknown market"),
        (
            {"bad": {"case_file": str(GAS), "scenario": {"fuel_price_gbp_per_mwh": 1}}},
            "JSON and CSV",
        ),
        (
            {
                "bad": {
                    "case_file": str(GAS),
                    "scenario": {"load_factor": {"2030": 0.1, "02030": 0.2}},
                }
            },
            "more than one",
        ),
    ],
)
def test_invalid_manifest(tmp_path, cases, reason):
    with pytest.raises(ValueError, match=reason):
        load_portfolio(manifest(tmp_path, cases))


def test_duplicates_and_no_partial_results(tmp_path):
    path = manifest(
        tmp_path,
        {
            "valid": {"case_file": str(GAS)},
            "broken": {"case_file": str(GAS), "scenario": {"load_factor": 0}},
        },
    )
    csv_path = tmp_path / "results.csv"
    out = CliRunner().invoke(
        main, ["portfolio", str(path), "--json", "--csv", str(csv_path)]
    )
    assert out.exit_code == 1 and "broken" in out.output
    assert not csv_path.exists() and not out.stdout
    path.write_text('{"cases":{"duplicate":{}, "duplicate":{}}}')
    with pytest.raises(ValueError, match="Repeated JSON key"):
        load_portfolio(path)
