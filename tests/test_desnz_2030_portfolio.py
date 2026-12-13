"""Verify published-source portfolio files through Studio, CLI and Python."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, load_case, load_market_profile
from lconrg.cli import main
from lconrg_app.intake import ImportRequest, UploadedAsset, commit_import, stage_import
from lconrg_app.portfolio import CaseKey, ScenarioId, TechnologyId

ROOT = Path(__file__).resolve().parents[1] / "samples/desnz/2025/2030-portfolio"
MARKET = ROOT / "gas-and-traded-carbon-2024-gbp.csv"
EXPECTED = {
    "fixed-offshore-wind": (103.1558,),
    "large-scale-solar": (60.2045,),
    "onshore-wind": (59.9348,),
    "gas-ccgt": (401.5867, 141.2039, 103.0284),
    "gas-ocgt-300mw": (328.2763, 162.3729, 139.1999),
    "gas-ocgt-760mw": (313.6946, 157.0356, 135.1538),
    "gas-reciprocating-engine": (238.0739, 135.7715, 121.4821),
}
CASES = {
    (tech, band): value
    for tech, costs in EXPECTED.items()
    for band, value in zip(
        ("low-load", "central", "high-load") if len(costs) == 3 else ("central",),
        costs,
        strict=True,
    )
}


def test_full_portfolio_runs_in_studio_with_one_shared_market_csv():
    assets = [UploadedAsset("forecast", MARKET.name, MARKET.read_bytes())]
    requests = []
    cases = {}
    assert {p.name for p in ROOT.iterdir()} == {
        "README.md",
        MARKET.name,
        *(f"{tech}__2030-{band}.json" for tech, band in CASES),
    }
    for tech, band in CASES:
        path = ROOT / f"{tech}__2030-{band}.json"
        tech_id, scenario_id = path.stem.split("__")
        key = CaseKey(TechnologyId(tech_id), ScenarioId(scenario_id))
        assets.append(UploadedAsset(path.stem, path.name, path.read_bytes()))
        binding = "forecast" if tech.startswith("gas-") else None
        requests.append(ImportRequest(key, path.stem, binding))
        cases[key] = load_case(path)
    portfolio = commit_import(stage_import(assets, requests))
    assert len(portfolio.keys()) == 15
    for key, local in cases.items():
        case = portfolio.case_for(key)
        assert case == local
        assert case.plant.start_year == 2030
        assert case.plant.availability == 1
        assert case.financial.price_base_year == 2024
        assert case.financial.discount_rate_basis == "real"
        result = calculate_lcoe(case.plant, case.scenario, case.financial)
        band = str(key.scenario_id).removeprefix("2030-")
        assert result.lcoe_gbp_per_mwh == pytest.approx(
            CASES[(str(key.technology_id), band)], abs=0.0001
        )


def test_sample_conventions_are_explicit_and_operating_years_match():
    market = load_market_profile(MARKET, start_year=2030, lifetime_years=25)
    fuel = market.prices["fuel_price_gbp_per_mwh"]
    carbon = market.prices["carbon_price_gbp_per_tonne"]
    assert market.price_base_year == 2024
    assert fuel[2030] == pytest.approx(0.71 / 0.029307107)
    assert carbon[2030] == pytest.approx(50 * 0.964342)
    assert all(fuel[y] == fuel[2050] for y in range(2051, 2055))
    assert all(carbon[y] == carbon[2050] for y in range(2051, 2055))
    solar = load_case(ROOT / "large-scale-solar__2030-central.json")
    assert solar.scenario.load_factor[2031] == pytest.approx(0.12 * 0.997)
    assert solar.plant.capital_cost_gbp[2030] == pytest.approx(6_420_000)
    engine = load_case(ROOT / "gas-reciprocating-engine__2030-central.json")
    assert engine.plant.fixed_opex_gbp == -420_000
    assert engine.scenario.load_factor == 0.29


def test_cli_reads_the_same_case_without_explicit_csv_binding():
    command = CliRunner().invoke(
        main, ["run", str(ROOT / "gas-ccgt__2030-central.json"), "--json"]
    )
    assert command.exit_code == 0, command.output
    result = json.loads(command.output)["Base"]
    assert result["lcoe_gbp_per_mwh"] == pytest.approx(141.2039, abs=0.0001)
