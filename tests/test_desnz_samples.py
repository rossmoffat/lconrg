"""Exercise the checked-in government samples through the actual readers."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, load_case, load_market_profile
from lconrg.cli import main
from lconrg_app.intake import ImportRequest, UploadedAsset, commit_import, stage_import
from lconrg_app.portfolio import CaseKey, ScenarioId, TechnologyId

ROOT = Path(__file__).resolve().parents[1] / "samples" / "desnz"
CASES = [
    (f"2020/{tech}__2020_{band}.json", 2018, 2025)
    for tech in ("onshore_wind", "offshore_wind", "large_scale_solar")
    for band in ("low", "medium", "high")
] + [
    ("2023/offshore_wind__2023_medium.json", 2021, 2025),
    ("2023/ccgt_h_class__2023_medium.json", 2021, 2025),
    ("2025/annex-b/onshore_wind__2025_medium.json", 2024, 2030),
    ("2025/annex-b/ccgt_h_class__2025_medium.json", 2024, 2030),
]
# Cached Annex B totals: (LCOE, discounted output, discounted cost).
ANNEX_B = {
    "2023/offshore_wind__2023_medium.json": (
        43.171139703475575,
        49223137.45325291,
        2125018943.6377623,
    ),
    "2023/ccgt_h_class__2023_medium.json": (
        81.66192801051064,
        81600033.2244082,
        6663616038.826898,
    ),
    "2025/annex-b/onshore_wind__2025_medium.json": (
        57.97028299059251,
        1033537.4127554226,
        59914456.29879667,
    ),
    "2025/annex-b/ccgt_h_class__2025_medium.json": (
        132.90019319708767,
        28669851.416218128,
        3810228792.1471868,
    ),
}


@pytest.mark.parametrize(
    ("filename", "price_year", "cod"), CASES, ids=[case[0] for case in CASES]
)
def test_desnz_case_runs_and_reconciles_to_source(filename, price_year, cod):
    path = ROOT / filename
    technology, scenario = path.stem.split("__")
    key = CaseKey(TechnologyId(technology), ScenarioId(scenario))
    staged = stage_import(
        [UploadedAsset("case", path.name, path.read_bytes())],
        [ImportRequest(key, "case")],
    )
    case = commit_import(staged).case_for(key)
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    assert result.lcoe_gbp_per_mwh > 0
    assert case.financial.price_basis == "real"
    assert case.financial.price_base_year == price_year
    assert case.plant.start_year == cod
    if filename not in ANNEX_B:
        return
    ledger = result.annual_cashflows
    expected_lcoe, expected_generation, expected_cost = ANNEX_B[filename]
    omitted_cost = 0.0
    if filename == "2025/annex-b/onshore_wind__2025_medium.json":
        years = [2062, 2063, 2064]
        # Annex B omits rows AX56:AZ56 from its reported discounted O&M.
        omitted_cost = 265666.60387107014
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
        == pytest.approx(expected_lcoe, rel=1e-12)
    )


def test_every_sample_data_file_is_a_supported_studio_input():
    expected = {filename for filename, _, _ in CASES}
    for edition in (2023, 2025):
        prefix = _edition_folder(edition).relative_to(ROOT).as_posix()
        expected.add(f"{prefix}/market-csv-example/ccgt-market.csv")
        expected.add(f"{prefix}/market-csv-example/ccgt_h_class__{edition}_medium.json")
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.name != "README.md"
        and "2030-portfolio" not in path.parts
    }
    assert actual == expected


def _edition_folder(edition):
    return ROOT / "2025/annex-b" if edition == 2025 else ROOT / str(edition)


@pytest.mark.parametrize("edition", [2023, 2025])
def test_gas_market_csv_and_studio_binding_match_inline_case(edition):
    filename = f"ccgt_h_class__{edition}_medium.json"
    case = load_case(_edition_folder(edition) / filename)
    folder = _edition_folder(edition) / "market-csv-example"
    path = folder / "ccgt-market.csv"
    market = load_market_profile(
        path, start_year=case.plant.start_year, lifetime_years=case.plant.lifetime_years
    )
    json_path = folder / filename
    market_case = load_case(json_path)
    assert (market_case.scenario, market_case.financial) == market.apply(
        case.scenario, case.financial
    )
    assert market_case.scenario == case.scenario
    key = CaseKey(TechnologyId("ccgt_h_class"), ScenarioId(f"{edition}_medium"))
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
            str(
                ROOT / "2025/annex-b/market-csv-example/ccgt_h_class__2025_medium.json"
            ),
            "--compare",
            str(ROOT / "2025/annex-b/onshore_wind__2025_medium.json"),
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
    for filename, _, _ in CASES:
        path = ROOT / filename
        if path.parent.name != "2020":
            continue
        assets.append(UploadedAsset(path.stem, path.name, path.read_bytes()))
        technology, scenario = path.stem.split("__")
        key = CaseKey(TechnologyId(technology), ScenarioId(scenario))
        requests.append(ImportRequest(key, path.stem))
    portfolio = commit_import(stage_import(assets, requests))
    assert len(portfolio.keys()) == 9
    assert len({key.technology_id for key in portfolio.keys()}) == 3
    assert len({key.scenario_id for key in portfolio.keys()}) == 3
