"""Exercise source-specific plant, market and portfolio financial inputs."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, load_case
from lconrg.cli import main


def _write_case(tmp_path, **changes):
    market = tmp_path / "market.csv"
    market.write_text(
        "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
        "2025,real,2020,20\n2026,real,2020,20\n",
        encoding="utf-8",
    )
    plant = {
        "capacity_mw": 1,
        "efficiency": 1,
        "start_year": 2025,
        "lifetime_years": 2,
        "capital_cost_gbp": {"2025": 100},
        "fixed_opex_gbp": 10,
        "price_base_year": 2022,
        "price_base_year_overrides": {"fixed_opex_gbp": 2023},
        "discount_rate": 0.08,
        "discount_rate_basis": "real",
    }
    finance = {
        "base_year": 2024,
        "price_base_year": 2021,
        "reporting_price_base_year": 2024,
        "inflation_rate": 0.02,
        "discount_rate": 0.06,
        "discount_rate_basis": "real",
        "price_basis_overrides": {"fuel_price_gbp_per_mwh": "nominal"},
    }
    payload = {
        "plant": plant,
        "scenario": {
            "load_factor": 1,
            "hours_in_year": 1,
            "market_data_csv": market.name,
        },
        "financial": finance,
    }
    for section, edits in changes.items():
        payload[section].update(edits)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _calculate(path):
    case = load_case(path)
    return calculate_lcoe(case.plant, case.scenario, case.financial)


def test_prices_keep_their_source_bases_and_discount_to_shared_year(tmp_path):
    path = _write_case(tmp_path)
    result = _calculate(path)
    first = result.annual_cashflows.loc[2025]
    assert first.capital_gbp == pytest.approx(100 * 1.02**3)
    assert first.fixed_opex_gbp == pytest.approx(10 * 1.02**2)
    assert first.fuel_gbp == pytest.approx(20 * 1.02**5)
    assert first.discount_factor == pytest.approx(1 / (1.08 * 1.02))
    assert result.pricing_metadata is not None
    assert result.pricing_metadata.valuation_year == 2024
    assert (
        result.pricing_metadata.input_price_base_years["fuel_price_gbp_per_mwh"] == 2020
    )
    assert result.pricing_metadata.discount_rate_source == "plant"
    cli = CliRunner().invoke(main, ["run", str(path), "--json"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.stdout)["Base"]["pricing_metadata"]["valuation_year"] == 2024


def test_benchmark_uses_common_rate_without_changing_input_dates(tmp_path):
    case = load_case(_write_case(tmp_path))
    alternative = replace(case.plant, discount_rate=0.12)
    plant_result = calculate_lcoe(alternative, case.scenario, case.financial)
    assert plant_result.pricing_metadata.applied_discount_rate == pytest.approx(0.1424)
    common = replace(case.financial, use_common_discount_rate=True)
    common_result = calculate_lcoe(alternative, case.scenario, common)
    assert common_result.pricing_metadata.applied_discount_rate == pytest.approx(0.0812)
    assert common_result.pricing_metadata.discount_rate_source == "portfolio"
    assert common_result.pricing_metadata.valuation_year == 2024
    assert common_result.pricing_metadata.input_price_base_years == (
        plant_result.pricing_metadata.input_price_base_years
    )


def test_nominal_override_does_not_escalate_fixed_om(tmp_path):
    result = _calculate(
        _write_case(
            tmp_path, plant={"price_basis_overrides": {"fixed_opex_gbp": "nominal"}}
        )
    )
    assert result.annual_cashflows.loc[2025, "fixed_opex_gbp"] == pytest.approx(10)
    assert result.annual_cashflows.loc[2025, "capital_gbp"] == pytest.approx(
        100 * 1.02**3
    )
    assert result.pricing_metadata.input_price_base_years["fixed_opex_gbp"] is None


def test_source_aware_real_does_not_silently_mix_price_years(tmp_path):
    with pytest.raises(
        ValueError, match="does not match the real reporting price base"
    ):
        _calculate(_write_case(tmp_path, financial={"inflation_rate": None}))


def test_plant_only_discount_rate_can_be_loaded(tmp_path):
    path = _write_case(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["financial"]["discount_rate"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert _calculate(path).pricing_metadata.discount_rate_source == "plant"


def test_cli_withholds_comparison_change_for_different_valuation_dates(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    base = _write_case(a)
    other = _write_case(b, financial={"base_year": 2023})
    out = CliRunner().invoke(main, ["run", str(base), "--compare", str(other)])
    assert out.exit_code == 0, out.output
    assert "Change not shown" in out.output


def test_legacy_desnz_stays_unchanged():
    root = Path(__file__).resolve().parents[1]
    result = _calculate(
        root / "samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json"
    )
    assert result.pricing_metadata is None
    assert result.lcoe_gbp_per_mwh == pytest.approx(141.2038675831)
