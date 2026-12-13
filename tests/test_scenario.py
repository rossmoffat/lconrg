"""Regression tests for annual scenario cashflows."""

from datetime import date

import pandas as pd
import pytest

from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe
from lconrg.lconrg import Plant
from lconrg.scenario import negative_prices

# The legacy Plant API is deprecated; these tests still cover its behaviour.
pytestmark = pytest.mark.filterwarnings(
    "ignore:(Plant|present_value_factor) is deprecated:DeprecationWarning"
)


def test_discounted_ledger_matches_hand_calculation():
    plant = PlantSpec(
        capacity_mw=1,
        efficiency=0.5,
        start_year=2030,
        lifetime_years=2,
        capital_cost_gbp={2031: 100, 2028: 100},
        fixed_opex_gbp=50,
        variable_opex_gbp_per_hour=1,
        fuel_carbon_intensity_t_per_mwh=0.2,
        carbon_capture_rate=0.5,
    )
    scenario = Scenario(
        load_factor=pd.Series([0.5, 1.0], index=[2031, 2030]),
        fuel_price_gbp_per_mwh=10,
        carbon_price_gbp_per_tonne=5,
        co2_transport_storage_gbp_per_tonne=2,
        hours_in_year=100,
    )
    result = calculate_lcoe(plant, scenario, FinancialAssumptions(2029, 0.1))
    ledger = result.annual_cashflows
    assert ledger.index.tolist() == [2028, 2029, 2030, 2031]
    assert ledger.capital_gbp.tolist() == [100, 0, 0, 100]
    assert ledger.generation_mwh.tolist() == [0, 0, 100, 50]
    assert ledger.loc[2030, "carbon_emissions_gbp"] == pytest.approx(100)
    assert ledger.loc[2030, "carbon_transport_storage_gbp"] == pytest.approx(40)
    cost = 100 * 1.1 + 2290 / 1.1 + 1270 / 1.1**2
    generation = 100 / 1.1 + 50 / 1.1**2
    assert ledger.discounted_cost_gbp.sum() == pytest.approx(cost)
    assert result.lcoe_gbp_per_mwh == pytest.approx(cost / generation)
    assert result.cost_breakdown_gbp_per_mwh.sum() == pytest.approx(
        result.lcoe_gbp_per_mwh
    )
    assert result.annual_lcoe_gbp_per_mwh.loc[[2028, 2029]].isna().all()
    annual_weighted = (
        result.annual_lcoe_gbp_per_mwh * ledger.discounted_generation_mwh
    ).sum()
    assert annual_weighted / generation == pytest.approx(result.lcoe_gbp_per_mwh)


@pytest.mark.parametrize(
    ("load_factor", "message"),
    [
        ({2030: 0.5}, "missing years: 2031"),
        (pd.Series([0.5, 0.6], index=[2030, 2030]), "more than one value for 2030"),
        (0, "generation must be positive"),
    ],
)
def test_invalid_scenarios(load_factor, message):
    with pytest.raises(ValueError, match=message):
        calculate_lcoe(
            PlantSpec(1, 0.5, 2030, 2),
            Scenario(load_factor),
            FinancialAssumptions(2030, 0),
        )


def test_plant_adapter_preserves_units_and_discounts_long_lifetimes():
    plant = Plant(
        fuel="gas",
        hhv_eff=0.5,
        availability=1.0,
        cod_date=date(2030, 1, 1),
        lifetime=51,
        net_capacity_mw=1,
        capital_cost={date(2028, 1, 1): 20},
        fixed_opex_kgbp=1,
        variable_opex_gbp_hr=0,
        cost_base_date=date(2030, 1, 1),
        discount_rate=0.1,
        fuel_carbon_intensity=0,
        carbon_capture_rate=0,
    )
    ledger = plant.calculate_scenario(Scenario(1, hours_in_year=100)).annual_cashflows
    assert ledger.loc[2028, "discounted_cost_gbp"] == pytest.approx(24_200)
    assert ledger.loc[2080, "discounted_generation_mwh"] == pytest.approx(100 / 1.1**50)
    assert ledger.loc[2030, "fixed_opex_gbp"] == 1000


def test_idle_year_costs_reconcile_with_lifetime_lcoe():
    plant = PlantSpec(1, 0.5, 2030, 2, fixed_opex_gbp=100)
    result = calculate_lcoe(
        plant,
        Scenario(load_factor={2030: 1, 2031: 0}, hours_in_year=100),
        FinancialAssumptions(2030, 0.1),
    )
    assert pd.isna(result.annual_lcoe_gbp_per_mwh.loc[2031])
    assert result.annual_lcoe_gbp_per_mwh.loc[2030] == pytest.approx(
        (100 + 100 / 1.1) / 100
    )
    assert result.annual_lcoe_gbp_per_mwh.loc[2030] == pytest.approx(
        result.lcoe_gbp_per_mwh
    )


def test_reference_lcoe_and_capacity_cost():
    """Check the ledger against the hand calculation in issue #21."""
    result = calculate_lcoe(
        PlantSpec(
            1, 0.5, 2030, 2, capital_cost_gbp={2028: 90, 2030: 10}, fixed_opex_gbp=20
        ),
        Scenario({2030: 1, 2031: 0}, fuel_price_gbp_per_mwh=2, hours_in_year=100),
        FinancialAssumptions(2029, 0.1),
    )
    ledger = result.annual_cashflows
    assert list(ledger.index) == [2028, 2029, 2030, 2031]
    assert list(ledger.total_cost_gbp) == [90, 0, 430, 20]
    assert list(ledger.generation_mwh) == [0, 0, 100, 0]
    assert list(ledger.discount_factor) == pytest.approx([1.1, 1, 1 / 1.1, 1 / 1.21])
    discounted_energy = 100 / 1.1
    expected = (99 + 430 / 1.1 + 20 / 1.21) / discounted_energy
    assert result.lcoe_gbp_per_mwh == pytest.approx(expected)
    assert result.cost_breakdown_gbp_per_mwh.sum() == pytest.approx(expected)
    assert result.annual_lcoe_gbp_per_mwh.loc[2030] == pytest.approx(expected)
    assert pd.isna(result.annual_lcoe_gbp_per_mwh.loc[2031])
    fixed_cost = (99 + 30 / 1.1 + 20 / 1.21) / (1000 / 1.1 + 1000 / 1.21)
    assert result.annualised_fixed_cost_gbp_per_kw_year == pytest.approx(fixed_cost)


def test_variable_opex_is_charged_per_generated_mwh():
    plant = PlantSpec(
        2,
        0.5,
        2030,
        2,
        availability=0.8,
        variable_opex_gbp_per_mwh={2030: 10, 2031: 20},
    )
    scenario = Scenario({2030: 0.5, 2031: 0}, hours_in_year=1000)
    result = calculate_lcoe(plant, scenario, FinancialAssumptions(2030, 0))

    # At 50% load factor the plant runs for 400 available hours at 2 MW.
    assert result.annual_cashflows.generation_mwh.tolist() == [800, 0]
    assert result.annual_cashflows.variable_opex_gbp.tolist() == [8000, 0]
    assert result.cost_breakdown_gbp_per_mwh["variable_opex_gbp"] == pytest.approx(10)

    legacy = PlantSpec(2, 0.5, 2030, 2, availability=0.8, variable_opex_gbp_per_hour=20)
    legacy_result = calculate_lcoe(legacy, scenario, FinancialAssumptions(2030, 0))
    assert legacy_result.annual_cashflows.variable_opex_gbp.tolist() == [8000, 0]


def test_legacy_ledger_matches_reference_with_shuffled_forecast():
    plant = Plant(
        "gas",
        0.5,
        1.0,
        date(2030, 1, 1),
        2,
        1,
        {date(2030, 1, 1): 0.01, date(2028, 1, 1): 0.09},
        0.02,
        0,
        date(2029, 1, 1),
        0.1,
        0,
        0,
    )
    load = pd.Series([0, 1], index=[2031, 2030])
    fuel = pd.Series([9, 2, 2], index=[2040, 2031, 2030])
    expected = (99 + 430 / 1.1 + 20 / 1.21) / (100 / 1.1)
    result = plant.calculate_lcoe(load, fuel, 0, 0, 100)
    assert result.lcoe_gbp_mwh == pytest.approx(expected)
    assert plant.calculate_annual_lcoe(load, fuel, 0, 0, 100).iloc[-2] == pytest.approx(
        expected
    )
    with pytest.raises(ValueError, match="missing years: 2031"):
        plant.calculate_lcoe(load, fuel.drop(2031), 0, 0, 100)
    with pytest.raises(ValueError, match="more than one value for 2030"):
        plant.calculate_lcoe(load, pd.concat([fuel, fuel.loc[[2030]]]), 0, 0, 100)


def test_nominal_lcoe_with_real_and_nominal_inputs():
    plant = PlantSpec(1, 1, 2030, 2, capital_cost_gbp={2030: 10}, fixed_opex_gbp=100)
    finance = FinancialAssumptions(
        2030,
        0.05,
        inflation_rate=0.1,
        price_base_year=2030,
        discount_rate_basis="real",
        price_basis_overrides={
            "capital_cost_gbp": "nominal",
            "fuel_price_gbp_per_mwh": "nominal",
        },
    )
    scenario = Scenario(1, fuel_price_gbp_per_mwh={2030: 2, 2031: 3}, hours_in_year=100)
    result = calculate_lcoe(plant, scenario, finance)
    assert result.annual_cashflows.fixed_opex_gbp.tolist() == pytest.approx([100, 110])
    assert result.annual_cashflows.fuel_gbp.tolist() == pytest.approx([200, 300])
    expected = (310 + 410 / 1.155) / (100 + 100 / 1.155)
    assert result.lcoe_gbp_per_mwh == pytest.approx(expected)
    from dataclasses import replace

    annual = replace(plant, fixed_opex_gbp={2030: 100, 2031: 100})
    assert calculate_lcoe(annual, scenario, finance).lcoe_gbp_per_mwh == pytest.approx(
        expected
    )


def test_whole_life_costs_reconcile_after_generation_ends():
    result = calculate_lcoe(
        PlantSpec(
            1,
            1,
            2030,
            2,
            major_maintenance_gbp={2031: 30},
            decommissioning_gbp={2033: 133.1},
            residual_value_gbp={2033: 66.55},
        ),
        Scenario(1, hours_in_year=100),
        FinancialAssumptions(2030, 0.1),
    )
    ledger = result.annual_cashflows
    assert ledger.loc[2033, "generation_mwh"] == 0
    assert ledger.loc[2033, "residual_value_gbp"] == -66.55
    assert ledger.loc[2033, "discounted_cost_gbp"] == pytest.approx(50)
    assert pd.isna(result.annual_lcoe_gbp_per_mwh.loc[2033])
    expected = (30 / 1.1 + 50) / (100 + 100 / 1.1)
    assert result.lcoe_gbp_per_mwh == pytest.approx(expected)
    assert result.cost_breakdown_gbp_per_mwh.sum() == pytest.approx(expected)
    weighted_annual = (
        result.annual_lcoe_gbp_per_mwh * ledger.discounted_generation_mwh
    ).sum()
    assert weighted_annual / ledger.discounted_generation_mwh.sum() == pytest.approx(
        expected
    )


def test_negative_prices_checks_scalars_mappings_and_series():
    assert negative_prices(Scenario(load_factor=0.5, fuel_price_gbp_per_mwh=10)) == []
    scenario = Scenario(
        load_factor=0.5,
        fuel_price_gbp_per_mwh=-1.0,
        carbon_price_gbp_per_tonne={2030: 5.0, 2031: -2.0},
        co2_transport_storage_gbp_per_tonne=pd.Series([1.0, -0.5], index=[2030, 2031]),
    )
    assert negative_prices(scenario) == [
        "fuel_price_gbp_per_mwh",
        "carbon_price_gbp_per_tonne",
        "co2_transport_storage_gbp_per_tonne",
    ]


@pytest.mark.parametrize(
    ("lifetime", "spending", "message"),
    [
        (1001, {}, "Lifetime of 1,001 years.*lifetime_years"),
        (2, {"capital_cost_gbp": {1029: 1}}, "Ledger spans 1029 to 2031"),
        (2, {"major_maintenance_gbp": {3030: 1}}, "Ledger spans 2030 to 3030"),
        (2, {"decommissioning_gbp": {3030: 1}}, "Ledger spans 2030 to 3030"),
        (2, {"residual_value_gbp": {3030: 1}}, "Ledger spans 2030 to 3030"),
        (
            2,
            {"capital_cost_gbp": {1530: 1}, "decommissioning_gbp": {2530: 1}},
            "Ledger spans 1530 to 2530",
        ),
    ],
)
def test_overlong_ledger_is_rejected_before_allocating_years(
    lifetime, spending, message, monkeypatch
):
    def unexpected_year_index(*args, **kwargs):
        pytest.fail("RangeIndex was constructed before validating the combined span.")

    monkeypatch.setattr("lconrg.scenario.pd.RangeIndex", unexpected_year_index)
    with pytest.raises(ValueError, match=message):
        calculate_lcoe(
            PlantSpec(1, 1, 2030, lifetime, **spending),
            Scenario(1),
            FinancialAssumptions(2030, 0),
        )


def test_ledger_span_limit_is_inclusive_and_relative():
    result = calculate_lcoe(
        PlantSpec(
            1,
            1,
            3000,
            2,
            capital_cost_gbp={2998: 1},
            decommissioning_gbp={3997: 2},
        ),
        Scenario(1),
        FinancialAssumptions(3000, 0),
    )
    ledger = result.annual_cashflows
    assert len(ledger.index) == 1000
    assert ledger.loc[2998, "capital_gbp"] == 1
    assert ledger.loc[3997, "decommissioning_gbp"] == 2
    assert ledger.loc[3997, "generation_mwh"] == 0


@pytest.mark.parametrize(
    "field", ["major_maintenance_gbp", "decommissioning_gbp", "residual_value_gbp"]
)
def test_malformed_lifecycle_schedule_has_named_api_error(field):
    with pytest.raises(ValueError, match=f"{field} must be a year-to-amount object"):
        calculate_lcoe(
            PlantSpec(1, 1, 2030, 2, **{field: 1000}),
            Scenario(1),
            FinancialAssumptions(2030, 0),
        )
