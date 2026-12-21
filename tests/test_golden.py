"""Golden-result regression tests.

These tests fix the outputs of a few representative cases, so that library
upgrades and refactors cannot change results unnoticed. If an expected value
needs to change, the pull request must explain why.

The expected values were generated on Python 3.9 from the lockfile at
commit f49abb3 (master after step 00) with::

    uv run --locked python tests/test_golden.py

That command prints the ``EXPECTED`` mapping below. Paste its output here
only when a change to results has been agreed.
"""

import json
import math

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe
from lconrg.cli import _example, main

REL = 1e-9
ANNUAL_SAMPLE_YEARS = (0, 1, -1)


def _cli_example():
    case = _example()
    return case.plant, case.scenario, case.financial


def _annual_profiles():
    years = range(2030, 2040)
    plant = PlantSpec(
        capacity_mw=450,
        efficiency=0.48,
        start_year=2030,
        lifetime_years=10,
        availability={year: 0.88 + 0.01 * (year % 3) for year in years},
        capital_cost_gbp={2028: 150e6, 2029: 210e6},
        fixed_opex_gbp={year: 9e6 + 1e5 * (year - 2030) for year in years},
        variable_opex_gbp_per_mwh=1.2,
        fuel_carbon_intensity_t_per_mwh=0.184,
    )
    scenario = Scenario(
        load_factor={year: 0.4 + 0.03 * (year - 2030) for year in years},
        fuel_price_gbp_per_mwh={year: 30 - (year - 2030) for year in years},
        carbon_price_gbp_per_tonne={year: 70 + 5 * (year - 2030) for year in years},
        co2_transport_storage_gbp_per_tonne=12,
    )
    return plant, scenario, FinancialAssumptions(base_year=2029, discount_rate=0.075)


def _inflation():
    plant = PlantSpec(
        capacity_mw=800,
        efficiency=0.52,
        start_year=2031,
        lifetime_years=20,
        availability=0.92,
        capital_cost_gbp={2029: 300e6, 2030: 350e6},
        fixed_opex_gbp=15e6,
        variable_opex_gbp_per_mwh=0.8,
        fuel_carbon_intensity_t_per_mwh=0.185,
        carbon_capture_rate=0.9,
    )
    scenario = Scenario(
        load_factor=0.7,
        fuel_price_gbp_per_mwh=28,
        carbon_price_gbp_per_tonne=90,
        co2_transport_storage_gbp_per_tonne=20,
    )
    financial = FinancialAssumptions(
        base_year=2030,
        discount_rate=0.035,
        discount_rate_basis="real",
        inflation_rate=0.025,
        price_base_year=2026,
        price_basis="real",
        price_basis_overrides={"fuel_price_gbp_per_mwh": "nominal"},
    )
    return plant, scenario, financial


def _whole_life():
    plant = PlantSpec(
        capacity_mw=600,
        efficiency=0.5,
        start_year=2030,
        lifetime_years=15,
        availability=0.9,
        capital_cost_gbp={2028: 250e6, 2029: 250e6},
        fixed_opex_gbp=10e6,
        variable_opex_gbp_per_mwh=0.6,
        fuel_carbon_intensity_t_per_mwh=0.185,
        major_maintenance_gbp={2037: 40e6, 2041: 45e6},
        decommissioning_gbp={2045: 30e6, 2046: 20e6},
        residual_value_gbp={2046: 15e6},
    )
    scenario = Scenario(
        load_factor=0.55, fuel_price_gbp_per_mwh=25, carbon_price_gbp_per_tonne=60
    )
    return plant, scenario, FinancialAssumptions(base_year=2029, discount_rate=0.09)


def _sparse_capital():
    plant = PlantSpec(
        capacity_mw=300,
        efficiency=0.4,
        start_year=2032,
        lifetime_years=12,
        availability=0.85,
        capital_cost_gbp={2027: 20e6, 2030: 120e6, 2036: 35e6, 2040: 10e6},
        fixed_opex_gbp=6e6,
        variable_opex_gbp_per_hour=150,
        fuel_carbon_intensity_t_per_mwh=0.2,
        carbon_capture_rate=0.5,
    )
    scenario = Scenario(
        load_factor=0.35,
        fuel_price_gbp_per_mwh=35,
        carbon_price_gbp_per_tonne=80,
        co2_transport_storage_gbp_per_tonne=15,
        hours_in_year=8784,
    )
    return plant, scenario, FinancialAssumptions(base_year=2030, discount_rate=0.06)


def _gas_with_capture_and_hourly_opex():
    # Retains the inputs and comparable goldens of the retired adapter.
    plant = PlantSpec(
        capacity_mw=700,
        efficiency=0.55,
        start_year=2022,
        lifetime_years=5,
        availability=0.91,
        capital_cost_gbp={2020: 100e6, 2021: 100e6},
        fixed_opex_gbp=5e6,
        variable_opex_gbp_per_hour=20,
        fuel_carbon_intensity_t_per_mwh=0.185,
        carbon_capture_rate=0.95,
    )
    scenario = Scenario(
        load_factor=0.6,
        fuel_price_gbp_per_mwh=25,
        carbon_price_gbp_per_tonne=70,
        co2_transport_storage_gbp_per_tonne=15,
    )
    return plant, scenario, FinancialAssumptions(base_year=2022, discount_rate=0.1)


SCENARIO_CASES = {
    "cli_example": _cli_example,
    "annual_profiles": _annual_profiles,
    "inflation": _inflation,
    "whole_life": _whole_life,
    "sparse_capital": _sparse_capital,
    "gas_with_capture_and_hourly_opex": _gas_with_capture_and_hourly_opex,
}


def _scenario_values(name):
    result = calculate_lcoe(*SCENARIO_CASES[name]())
    ledger = result.annual_cashflows
    annual = result.annual_lcoe_gbp_per_mwh.dropna()
    values = {
        "lcoe_gbp_per_mwh": result.lcoe_gbp_per_mwh,
        "annualised_fixed_cost_gbp_per_kw_year": (
            result.annualised_fixed_cost_gbp_per_kw_year
        ),
        "discounted_cost_gbp": ledger.discounted_cost_gbp.sum(),
        "discounted_generation_mwh": ledger.discounted_generation_mwh.sum(),
    }
    for key, value in result.cost_breakdown_gbp_per_mwh.items():
        values[f"breakdown.{key}"] = value
    for position in ANNUAL_SAMPLE_YEARS:
        values[f"annual.{annual.index[position]}"] = annual.iloc[position]
    return {key: float(value) for key, value in values.items()}


def _cli_json(tmp_path):
    runner = CliRunner()
    case = tmp_path / "example.json"
    case.write_text(runner.invoke(main, ["example"]).stdout, encoding="utf-8")
    result = runner.invoke(main, ["run", str(case), "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


# Generated by this module; see the module docstring.
EXPECTED = {
    "cli_example": {
        "lcoe_gbp_per_mwh": 83.46219149700968,
        "annualised_fixed_cost_gbp_per_kw_year": 83.52096344253746,
        "discounted_cost_gbp": 2982931985.63955,
        "discounted_generation_mwh": 35739919.263280116,
        "breakdown.capital_gbp": 13.878039184873034,
        "breakdown.fixed_opex_gbp": 3.5841523121366565,
        "breakdown.variable_opex_gbp": 0.5,
        "breakdown.fuel_gbp": 43.63636363636363,
        "breakdown.carbon_emissions_gbp": 21.863636363636363,
        "breakdown.carbon_transport_storage_gbp": 0.0,
        "annual.2030": 83.46219149700968,
        "annual.2031": 83.46219149700968,
        "annual.2054": 83.46219149700968,
    },
    "annual_profiles": {
        "lcoe_gbp_per_mwh": 124.7452848894866,
        "annualised_fixed_cost_gbp_per_kw_year": 141.059455239851,
        "discounted_cost_gbp": 1555544158.1987922,
        "discounted_generation_mwh": 12469763.162406243,
        "breakdown.capital_gbp": 29.772016931263135,
        "breakdown.fixed_opex_gbp": 5.169270925859367,
        "breakdown.variable_opex_gbp": 1.2,
        "breakdown.fuel_gbp": 53.383296237884586,
        "breakdown.carbon_emissions_gbp": 35.22070079447951,
        "breakdown.carbon_transport_storage_gbp": 0.0,
        "annual.2030": 126.6473086613494,
        "annual.2031": 126.23929896901348,
        "annual.2039": 122.97021846544914,
    },
    "inflation": {
        "lcoe_gbp_per_mwh": 86.94221997388073,
        "annualised_fixed_cost_gbp_per_kw_year": 105.84723054256504,
        "discounted_cost_gbp": 4468811770.069048,
        "discounted_generation_mwh": 51399789.09454547,
        "breakdown.capital_gbp": 14.18426859528069,
        "breakdown.fixed_opex_gbp": 4.5781804500986905,
        "breakdown.variable_opex_gbp": 1.1019746269186028,
        "breakdown.fuel_gbp": 53.84615384615384,
        "breakdown.carbon_emissions_gbp": 4.410547485142965,
        "breakdown.carbon_transport_storage_gbp": 8.821094970285932,
        "annual.2031": 83.5639656109832,
        "annual.2032": 83.95230419022192,
        "annual.2050": 92.86312411322285,
    },
    "whole_life": {
        "lcoe_gbp_per_mwh": 103.69370287903168,
        "annualised_fixed_cost_gbp_per_kw_year": 124.70127697464508,
        "discounted_cost_gbp": 2174628490.044359,
        "discounted_generation_mwh": 20971654.301720377,
        "breakdown.capital_gbp": 24.914581963004107,
        "breakdown.fixed_opex_gbp": 3.8436111495472223,
        "breakdown.variable_opex_gbp": 0.6,
        "breakdown.fuel_gbp": 50.00000000000001,
        "breakdown.carbon_emissions_gbp": 22.200000000000003,
        "breakdown.carbon_transport_storage_gbp": 0.0,
        "breakdown.major_maintenance_gbp": 1.720117702570432,
        "breakdown.decommissioning_gbp": 0.5806674209032413,
        "breakdown.residual_value_gbp": -0.16527535699333246,
        "annual.2030": 101.97358517646124,
        "annual.2031": 101.97358517646124,
        "annual.2044": 101.97358517646124,
    },
    "sparse_capital": {
        "lcoe_gbp_per_mwh": 147.47742750617553,
        "annualised_fixed_cost_gbp_per_kw_year": 93.36434265623814,
        "discounted_cost_gbp": 914457288.4764959,
        "discounted_generation_mwh": 6200659.341160554,
        "breakdown.capital_gbp": 28.074092948308678,
        "breakdown.fixed_opex_gbp": 7.653334557866864,
        "breakdown.variable_opex_gbp": 0.5,
        "breakdown.fuel_gbp": 87.5,
        "breakdown.carbon_emissions_gbp": 20.0,
        "breakdown.carbon_transport_storage_gbp": 3.7499999999999996,
        "annual.2032": 147.47742750617553,
        "annual.2033": 147.47742750617553,
        "annual.2043": 147.47742750617553,
    },
    "gas_with_capture_and_hourly_opex": {
        "lcoe_gbp_per_mwh": 69.49304936300548,
        "annualised_fixed_cost_gbp_per_kw_year": 86.28210138128077,
        "discounted_cost_gbp": 970193139.3451128,
        "discounted_generation_mwh": 13961009.744689569,
        "breakdown.capital_gbp": 16.546081137710463,
        "breakdown.fixed_opex_gbp": 1.4933967967236068,
        "breakdown.variable_opex_gbp": 0.028571428571428564,
        "breakdown.fuel_gbp": 45.45454545454545,
        "breakdown.carbon_emissions_gbp": 1.177272727272728,
        "breakdown.carbon_transport_storage_gbp": 4.793181818181817,
        "annual.2022": 69.4930493630055,
        "annual.2023": 69.4930493630055,
        "annual.2026": 69.4930493630055,
    },
    "cli_json": {
        "Base": {
            "lcoe_gbp_per_mwh": 83.46219149700968,
            "discounted_generation_mwh": 35739919.263280116,
            "annualised_fixed_cost_gbp_per_kw_year": 83.52096344253746,
            "cost_breakdown_gbp_per_mwh": {
                "capital_gbp": 13.878039184873034,
                "fixed_opex_gbp": 3.5841523121366565,
                "variable_opex_gbp": 0.5,
                "fuel_gbp": 43.63636363636363,
                "carbon_emissions_gbp": 21.863636363636363,
                "carbon_transport_storage_gbp": 0.0,
            },
        }
    },
}


@pytest.mark.parametrize("name", list(SCENARIO_CASES))
def test_scenario_results_match_golden_values(name):
    actual = _scenario_values(name)
    expected = EXPECTED[name]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, rel=REL, abs=1e-12), key


def test_cli_json_output_matches_golden_values(tmp_path):
    actual = _cli_json(tmp_path)
    expected = EXPECTED["cli_json"]
    assert actual.keys() == expected.keys()
    base, golden = actual["Base"], expected["Base"]
    assert base.keys() == golden.keys() | {"market_price_bases"}
    assert base["cost_breakdown_gbp_per_mwh"].keys() == (
        golden["cost_breakdown_gbp_per_mwh"].keys()
    )
    for key, value in golden.items():
        if isinstance(value, dict):
            for item, amount in value.items():
                assert base[key][item] == pytest.approx(amount, rel=REL), item
        else:
            assert base[key] == pytest.approx(value, rel=REL), key


def _generate():  # pragma: no cover
    import tempfile
    from pathlib import Path

    expected = {name: _scenario_values(name) for name in SCENARIO_CASES}
    with tempfile.TemporaryDirectory() as directory:
        expected["cli_json"] = _cli_json(Path(directory))
    assert all(
        math.isfinite(value)
        for group in expected.values()
        if isinstance(group, dict)
        for value in group.values()
        if isinstance(value, float)
    )
    return expected


def test_cashflow_components_with_shaped_load_and_prices():
    plant = PlantSpec(
        capacity_mw=700,
        efficiency=0.55,
        start_year=2022,
        lifetime_years=3,
        availability=0.91,
        capital_cost_gbp={2020: 100e6, 2021: 100e6},
        fixed_opex_gbp=5e6,
        variable_opex_gbp_per_hour=20,
        fuel_carbon_intensity_t_per_mwh=0.185,
        carbon_capture_rate=0.95,
    )
    scenario = Scenario(
        load_factor={2022: 0.5, 2023: 0.6, 2024: 0.7},
        fuel_price_gbp_per_mwh={2022: 20.0, 2023: 22.0, 2024: 24.0},
        carbon_price_gbp_per_tonne={2022: 10.0, 2023: 12.0, 2024: 14.0},
        co2_transport_storage_gbp_per_tonne=5.0,
    )
    result = calculate_lcoe(plant, scenario, FinancialAssumptions(2022, 0.1))
    ledger = result.annual_cashflows
    assert ledger.index.tolist() == [2020, 2021, 2022, 2023, 2024]
    assert ledger.capital_gbp.tolist() == [100e6, 100e6, 0, 0, 0]
    assert ledger.loc[2020:2021, "generation_mwh"].tolist() == [0, 0]
    expected = {
        "generation_mwh": [2790060, 3348072, 3906084],
        "fixed_opex_gbp": [5e6, 5e6, 5e6],
        "variable_opex_gbp": [79716, 95659.2, 111602.4],
        "fuel_gbp": [101456727.273, 133922880, 170447301.818],
        "carbon_emissions_gbp": [469237.364, 675701.804, 919705.233],
        "carbon_transport_storage_gbp": [4457754.955, 5349305.945, 6240856.936],
    }
    for column, values in expected.items():
        assert ledger.loc[2022:, column].tolist() == pytest.approx(values, rel=REL)


def test_annualised_capacity_cost_with_pre_operation_capex():
    plant = PlantSpec(
        capacity_mw=300,
        efficiency=0.33,
        start_year=2024,
        lifetime_years=25,
        availability=0.91,
        capital_cost_gbp={2021: 80e6, 2022: 80e6},
        fixed_opex_gbp=16e6,
        variable_opex_gbp_per_hour=750,
    )
    result = calculate_lcoe(plant, Scenario(0.5), FinancialAssumptions(2021, 0.08))
    assert result.annualised_fixed_cost_gbp_per_kw_year == pytest.approx(
        109.45066913662433, rel=REL
    )


def test_cli_json_still_accepts_hourly_variable_opex(tmp_path):
    runner = CliRunner()
    payload = json.loads(runner.invoke(main, ["example"]).stdout)
    del payload["plant"]["variable_opex_gbp_per_mwh"]
    payload["plant"]["variable_opex_gbp_per_hour"] = 350
    case = tmp_path / "hourly-opex.json"
    case.write_text(json.dumps(payload), encoding="utf-8")

    output = runner.invoke(main, ["run", str(case), "--json"])
    assert output.exit_code == 0, output.output
    actual = json.loads(output.stdout)["Base"]
    expected = EXPECTED["cli_json"]["Base"]
    assert actual["lcoe_gbp_per_mwh"] == pytest.approx(expected["lcoe_gbp_per_mwh"])
    assert actual["cost_breakdown_gbp_per_mwh"] == pytest.approx(
        expected["cost_breakdown_gbp_per_mwh"]
    )


if __name__ == "__main__":  # pragma: no cover
    import pprint

    pd.set_option("display.precision", 17)
    pprint.pprint(_generate(), sort_dicts=False, width=88)
