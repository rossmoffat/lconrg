"""Exercise the checked-in government samples through the actual readers."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, load_case, load_market_profile
from lconrg.cli import main
from lconrg_app.intake import ImportRequest, UploadedAsset, commit_import, stage_import
from lconrg_app.portfolio import CaseKey, ScenarioId, TechnologyId

ROOT = Path(__file__).resolve().parents[1] / "samples" / "desnz"
CATALOG = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))


def _market_cases():
    return [item for item in CATALOG if "market_csv" in item]


@pytest.mark.parametrize("entry", CATALOG, ids=[item["case"] for item in CATALOG])
def test_desnz_case_runs_and_reconciles_to_source(entry):
    case = load_case(ROOT / entry["case"])
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    assert result.lcoe_gbp_per_mwh > 0
    assert case.financial.price_basis == "real"
    assert case.financial.price_base_year == entry["price_base_year"]
    assert case.plant.start_year == entry["cod"]
    workbook = entry["annex_b_expected"]
    if workbook is None:
        assert entry["source_kind"] == "assumptions_example"
        return
    ledger = result.annual_cashflows
    expected_cost = workbook["discounted_cost_gbp"]
    expected_generation = workbook["discounted_generation_mwh"]
    omitted_cost = 0.0
    if "reconciliation" in entry:
        adjustment = entry["reconciliation"]
        years = adjustment["omitted_fixed_opex_years"]
        omitted_cost = adjustment["omitted_discounted_fixed_opex_gbp"]
        rows = ledger.loc[years]
        assert (rows.generation_mwh > 0).all()
        assert rows.discounted_cost_gbp.sum() == pytest.approx(omitted_cost)
        assert (rows.total_cost_gbp == rows.fixed_opex_gbp).all()
    assert ledger.discounted_generation_mwh.sum() == pytest.approx(
        expected_generation, rel=1e-12
    )
    assert ledger.discounted_cost_gbp.sum() - omitted_cost == pytest.approx(
        expected_cost, rel=1e-12
    )
    assert (
        result.lcoe_gbp_per_mwh - omitted_cost / expected_generation
        == pytest.approx(workbook["lcoe_gbp_per_mwh"], rel=1e-12)
    )


def test_long_csv_round_trips_all_canonical_case_inputs():
    decoded = defaultdict(lambda: defaultdict(dict))
    with (ROOT / "case-inputs.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fields = decoded[row["case"]][row["section"]]
            field, year = row["field"], row["year"]
            value = json.loads(row["value_json"])
            if year:
                profile = fields.setdefault(field, {})
                assert year not in profile
                profile[year] = value
            else:
                assert field not in fields
                fields[field] = value
    assert set(decoded) == {item["case"] for item in CATALOG}
    for name, case in decoded.items():
        assert case == json.loads((ROOT / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("entry", _market_cases(), ids=lambda entry: entry["edition"])
def test_gas_market_csv_and_studio_binding_match_inline_case(entry):
    case = load_case(ROOT / entry["case"])
    path = ROOT / entry["market_csv"]
    market = load_market_profile(
        path, start_year=case.plant.start_year, lifetime_years=case.plant.lifetime_years
    )
    market_case = load_case(ROOT / entry["csv_case"])
    assert (market_case.scenario, market_case.financial) == market.apply(
        case.scenario, case.financial
    )
    assert market_case.scenario == case.scenario
    json_path = ROOT / entry["csv_case"]
    key = CaseKey(TechnologyId(entry["technology"]), ScenarioId(str(entry["edition"])))
    import_plan = stage_import(
        [
            UploadedAsset("case", json_path.name, json_path.read_bytes()),
            UploadedAsset("market", path.name, path.read_bytes()),
        ],
        [ImportRequest(key, "case", "market")],
    )
    assert commit_import(import_plan).case_for(key) == market_case


def test_cli_sample_comparison_and_ledger_export(tmp_path):
    output = tmp_path / "comparison.csv"
    run = CliRunner().invoke(
        main,
        [
            "run",
            str(ROOT / "2025/ccgt_h_class__2025_medium_csv.json"),
            "--compare",
            str(ROOT / "2025/onshore_wind__2025_medium.json"),
            "--csv",
            str(output),
        ],
    )
    assert run.exit_code == 0, run.output
    assert "132.90" in run.output
    assert "58.23" in run.output
    assert "discounted_cost_gbp" in output.read_text(encoding="utf-8")


def test_beis_samples_form_three_technology_by_three_scenario_studio_grid():
    assets, requests = [], []
    for entry in CATALOG:
        if entry["edition"] != 2020:
            continue
        path = ROOT / entry["case"]
        assets.append(UploadedAsset(path.stem, path.name, path.read_bytes()))
        key = CaseKey(
            TechnologyId(entry["technology"]), ScenarioId(f"2020_{entry['scenario']}")
        )
        requests.append(ImportRequest(key, path.stem))
    portfolio = commit_import(stage_import(assets, requests))
    assert len(portfolio.keys()) == 9
    assert len({key.technology_id for key in portfolio.keys()}) == 3
    assert len({key.scenario_id for key in portfolio.keys()}) == 3
