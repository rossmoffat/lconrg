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
import warnings
from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe
from lconrg.cli import _example, main
from lconrg.lconrg import Plant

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


SCENARIO_CASES = {
    "cli_example": _cli_example,
    "annual_profiles": _annual_profiles,
    "inflation": _inflation,
    "whole_life": _whole_life,
    "sparse_capital": _sparse_capital,
}


def _legacy_plant():
    return Plant(
        fuel="gas",
        hhv_eff=0.55,
        availability=0.91,
        cod_date=date(2022, 1, 1),
        lifetime=5,
        net_capacity_mw=700,
        capital_cost={date(2020, 1, 1): 100000, date(2021, 1, 1): 100000},
        fixed_opex_kgbp=5000.0,
        variable_opex_gbp_hr=20.0,
        cost_base_date=date(2022, 1, 1),
        discount_rate=0.1,
        fuel_carbon_intensity=0.185,
        carbon_capture_rate=0.95,
    )


LEGACY_ARGS = (0.6, 25.0, 70.0, 15.0)


def _scenario_values(name):
    result = calculate_lcoe(*SCENARIO_CASES[name]())
    ledger = result.annual_cashflows
    annual = result.annual_lcoe_gbp_per_mwh.dropna()
    values = {
        "lcoe_gbp_per_mwh": result.lcoe_gbp_per_mwh,
        "annualized_fixed_cost_gbp_per_kw_year": (
            result.annualized_fixed_cost_gbp_per_kw_year
        ),
        "discounted_cost_gbp": ledger.discounted_cost_gbp.sum(),
        "discounted_generation_mwh": ledger.discounted_generation_mwh.sum(),
    }
    for key, value in result.cost_breakdown_gbp_per_mwh.items():
        values[f"breakdown.{key}"] = value
    for position in ANNUAL_SAMPLE_YEARS:
        values[f"annual.{annual.index[position]}"] = annual.iloc[position]
    return {key: float(value) for key, value in values.items()}


def _legacy_values():
    plant = _legacy_plant()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = plant.calculate_lcoe(*LEGACY_ARGS)
        annual = plant.calculate_annual_lcoe(*LEGACY_ARGS).dropna()
    values = {f"lcoe.{key}": value for key, value in result._asdict().items()}
    for position in ANNUAL_SAMPLE_YEARS:
        values[f"annual.{annual.index[position].year}"] = annual.iloc[position]
    return {key: float(value) for key, value in values.items()}


def _cli_json(tmp_path):
    runner = CliRunner()
    case = tmp_path / "example.json"
    case.write_text(runner.invoke(main, ["example"]).stdout, encoding="utf-8")
    result = runner.invoke(main, ["run", str(case), "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


# Generated by this module; see the module docstring.
EXPECTED = {'cli_example': {'lcoe_gbp_per_mwh': 83.46219149700968,
                 'annualized_fixed_cost_gbp_per_kw_year': 83.52096344253746,
                 'discounted_cost_gbp': 2982931985.63955,
                 'discounted_generation_mwh': 35739919.263280116,
                 'breakdown.capital_gbp': 13.878039184873034,
                 'breakdown.fixed_opex_gbp': 3.5841523121366565,
                 'breakdown.variable_opex_gbp': 0.5,
                 'breakdown.fuel_gbp': 43.63636363636363,
                 'breakdown.carbon_emissions_gbp': 21.863636363636363,
                 'breakdown.carbon_transport_storage_gbp': 0.0,
                 'annual.2030': 83.46219149700968,
                 'annual.2031': 83.46219149700968,
                 'annual.2054': 83.46219149700968},
 'annual_profiles': {'lcoe_gbp_per_mwh': 124.7452848894866,
                     'annualized_fixed_cost_gbp_per_kw_year': 141.059455239851,
                     'discounted_cost_gbp': 1555544158.1987922,
                     'discounted_generation_mwh': 12469763.162406243,
                     'breakdown.capital_gbp': 29.772016931263135,
                     'breakdown.fixed_opex_gbp': 5.169270925859367,
                     'breakdown.variable_opex_gbp': 1.2,
                     'breakdown.fuel_gbp': 53.383296237884586,
                     'breakdown.carbon_emissions_gbp': 35.22070079447951,
                     'breakdown.carbon_transport_storage_gbp': 0.0,
                     'annual.2030': 126.6473086613494,
                     'annual.2031': 126.23929896901348,
                     'annual.2039': 122.97021846544914},
 'inflation': {'lcoe_gbp_per_mwh': 86.94221997388073,
               'annualized_fixed_cost_gbp_per_kw_year': 105.84723054256504,
               'discounted_cost_gbp': 4468811770.069048,
               'discounted_generation_mwh': 51399789.09454547,
               'breakdown.capital_gbp': 14.18426859528069,
               'breakdown.fixed_opex_gbp': 4.5781804500986905,
               'breakdown.variable_opex_gbp': 1.1019746269186028,
               'breakdown.fuel_gbp': 53.84615384615384,
               'breakdown.carbon_emissions_gbp': 4.410547485142965,
               'breakdown.carbon_transport_storage_gbp': 8.821094970285932,
               'annual.2031': 83.5639656109832,
               'annual.2032': 83.95230419022192,
               'annual.2050': 92.86312411322285},
 'whole_life': {'lcoe_gbp_per_mwh': 103.69370287903168,
                'annualized_fixed_cost_gbp_per_kw_year': 124.70127697464508,
                'discounted_cost_gbp': 2174628490.044359,
                'discounted_generation_mwh': 20971654.301720377,
                'breakdown.capital_gbp': 24.914581963004107,
                'breakdown.fixed_opex_gbp': 3.8436111495472223,
                'breakdown.variable_opex_gbp': 0.6,
                'breakdown.fuel_gbp': 50.00000000000001,
                'breakdown.carbon_emissions_gbp': 22.200000000000003,
                'breakdown.carbon_transport_storage_gbp': 0.0,
                'breakdown.major_maintenance_gbp': 1.720117702570432,
                'breakdown.decommissioning_gbp': 0.5806674209032413,
                'breakdown.residual_value_gbp': -0.16527535699333246,
                'annual.2030': 101.97358517646124,
                'annual.2031': 101.97358517646124,
                'annual.2044': 101.97358517646124},
 'sparse_capital': {'lcoe_gbp_per_mwh': 147.47742750617553,
                    'annualized_fixed_cost_gbp_per_kw_year': 93.36434265623814,
                    'discounted_cost_gbp': 914457288.4764959,
                    'discounted_generation_mwh': 6200659.341160554,
                    'breakdown.capital_gbp': 28.074092948308678,
                    'breakdown.fixed_opex_gbp': 7.653334557866864,
                    'breakdown.variable_opex_gbp': 0.5,
                    'breakdown.fuel_gbp': 87.5,
                    'breakdown.carbon_emissions_gbp': 20.0,
                    'breakdown.carbon_transport_storage_gbp': 3.7499999999999996,
                    'annual.2032': 147.47742750617553,
                    'annual.2033': 147.47742750617553,
                    'annual.2043': 147.47742750617553},
 'legacy_plant': {'lcoe.lcoe_gbp_mwh': 69.49304936300548,
                  'lcoe.srmc_gbp_mwh': 51.45357142857143,
                  'lcoe.lrmc_gbp_mwh': 18.039477934434068,
                  'lcoe.capital_gbp_mwh': 16.546081137710463,
                  'lcoe.fixed_opex_gbp_mwh': 1.4933967967236068,
                  'lcoe.variable_opex_gbp_mwh': 0.028571428571428564,
                  'lcoe.fuel_gbp_mwh': 45.45454545454545,
                  'lcoe.carbon_emissions_gbp_mwh': 1.177272727272728,
                  'lcoe.carbon_storage_gbp_mwh': 4.793181818181817,
                  'lcoe.lcoe_gbp_kw': 332.38247538128076,
                  'lcoe.srmc_gbp_kw': 246.100374,
                  'lcoe.lrmc_gbp_kw': 86.28210138128077,
                  'lcoe.capital_gbp_kw': 79.13924423842363,
                  'lcoe.fixed_opex_gbp_kw': 7.142857142857142,
                  'lcoe.variable_opex_gbp_kw': 0.13665599999999997,
                  'lcoe.fuel_gbp_kw': 217.40727272727273,
                  'lcoe.carbon_emissions_gbp_kw': 5.630848363636367,
                  'lcoe.carbon_storage_gbp_kw': 22.925596909090903,
                  'annual.2022': 69.4930493630055,
                  'annual.2023': 69.4930493630055,
                  'annual.2026': 69.4930493630055},
 'cli_json': {'Base': {'lcoe_gbp_per_mwh': 83.46219149700968,
                       'discounted_generation_mwh': 35739919.263280116,
                       'annualized_fixed_cost_gbp_per_kw_year': 83.52096344253746,
                       'cost_breakdown_gbp_per_mwh': {'capital_gbp': 13.878039184873034,
                                                      'fixed_opex_gbp': 3.5841523121366565,
                                                      'variable_opex_gbp': 0.5,
                                                      'fuel_gbp': 43.63636363636363,
                                                      'carbon_emissions_gbp': 21.863636363636363,
                                                      'carbon_transport_storage_gbp': 0.0}}}}


@pytest.mark.parametrize("name", list(SCENARIO_CASES))
def test_scenario_results_match_golden_values(name):
    actual = _scenario_values(name)
    expected = EXPECTED[name]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, rel=REL, abs=1e-12), key


def test_legacy_plant_results_match_golden_values():
    actual = _legacy_values()
    expected = EXPECTED["legacy_plant"]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, rel=REL, abs=1e-12), key


def test_cli_json_output_matches_golden_values(tmp_path):
    actual = _cli_json(tmp_path)
    expected = EXPECTED["cli_json"]
    assert actual.keys() == expected.keys()
    base, golden = actual["Base"], expected["Base"]
    assert base.keys() == golden.keys()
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
    expected["legacy_plant"] = _legacy_values()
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


if __name__ == "__main__":  # pragma: no cover
    import pprint

    pd.set_option("display.precision", 17)
    pprint.pprint(_generate(), sort_dicts=False, width=88)
