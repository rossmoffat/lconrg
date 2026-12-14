"""Contract tests for the headless Studio portfolio adapter."""

from dataclasses import replace

import pandas as pd
import pytest

from lconrg import Case
from lconrg_app.evaluation import InvalidCase, MissingCase, ValidCase, evaluate_case
from lconrg_app.portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from studio_tests.studio_cases import synthetic_ccgt

CCGT = TechnologyId("ccgt")
REFERENCE = CaseKey(CCGT, ScenarioId("reference"))


@pytest.mark.parametrize(
    ("gas_multiplier", "load_factor", "lcoe", "pv_cost", "pv_mwh"),
    [
        (1.0, 0.60, 86.79049231032488, 3_101_885_187.991345, 35_739_919.263280116),
        (1.25, 0.60, 98.53165842274461, 3_521_513_516.905987, 35_739_919.263280116),
        (1.25, 0.48, 102.89720629699703, 2_942_030_276.377402, 28_591_935.410624094),
    ],
    ids=["reference", "gas-plus-25-percent", "gas-plus-25-and-lower-load"],
)
def test_studio_replay(gas_multiplier, load_factor, lcoe, pv_cost, pv_mwh):
    case = synthetic_ccgt(gas_multiplier=gas_multiplier, load_factor=load_factor)
    evaluated = evaluate_case(Portfolio({REFERENCE: case}), REFERENCE)
    assert isinstance(evaluated, ValidCase)
    assert evaluated.key == REFERENCE
    assert evaluated.status == "valid"
    result = evaluated.result
    ledger = result.annual_cashflows
    discounted_cost = ledger["discounted_cost_gbp"].sum()
    discounted_generation = ledger["discounted_generation_mwh"].sum()
    assert discounted_cost == pytest.approx(pv_cost, rel=1e-9)
    assert discounted_generation == pytest.approx(pv_mwh, rel=1e-9)
    assert result.lcoe_gbp_per_mwh == pytest.approx(lcoe, rel=1e-9)
    assert result.lcoe_gbp_per_mwh == pytest.approx(
        discounted_cost / discounted_generation, rel=1e-12
    )
    components = result.cost_breakdown_gbp_per_mwh
    assert components.sum() == pytest.approx(lcoe, rel=1e-9)
    component_pv = ledger[components.index].mul(ledger["discount_factor"], axis=0).sum()
    pd.testing.assert_series_equal(
        components, component_pv / discounted_generation, rtol=1e-12, atol=1e-12
    )
    assert pd.isna(result.annual_lcoe_gbp_per_mwh.loc[2028])


def test_only_explicit_pairs_are_evaluated_by_stable_id():
    alternative = CaseKey(CCGT, ScenarioId("high-gas"))
    second_tech = TechnologyId("second-ccgt")
    second_reference = CaseKey(second_tech, REFERENCE.scenario_id)
    missing_key = CaseKey(second_tech, alternative.scenario_id)
    base = synthetic_ccgt()
    shock = synthetic_ccgt(gas_multiplier=1.25)
    book = Portfolio({REFERENCE: base, alternative: shock, second_reference: base})
    assert book.keys() == (REFERENCE, alternative, second_reference)
    same_key = CaseKey(TechnologyId("ccgt"), ScenarioId("high-gas"))
    result = evaluate_case(book, same_key)
    assert isinstance(result, ValidCase)
    assert result.result.lcoe_gbp_per_mwh == pytest.approx(98.53165842274461)
    assert book.case_for(missing_key) is None
    missing = evaluate_case(book, missing_key)
    assert isinstance(missing, MissingCase)
    assert missing.key == missing_key
    assert missing.status == "missing"
    assert not hasattr(missing, "result")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"load_factor": 0.0}, "generation"),
        ({"fuel_price_gbp_per_mwh": {2030: 28.0}}, "missing"),
    ],
)
def test_invalid_inputs_have_no_numeric_result(changes, reason):
    base = synthetic_ccgt()
    invalid_case = replace(base, scenario=replace(base.scenario, **changes))
    evaluated = evaluate_case(Portfolio({REFERENCE: invalid_case}), REFERENCE)
    assert isinstance(evaluated, InvalidCase)
    assert evaluated.key == REFERENCE
    assert evaluated.status == "invalid"
    assert reason in evaluated.error.lower()
    assert not hasattr(evaluated, "result")


def test_effective_inputs_are_detached_at_ingest_and_on_read():
    base = synthetic_ccgt()
    fuel = base.scenario.fuel_price_gbp_per_mwh
    capital = base.plant.capital_cost_gbp
    assert isinstance(fuel, dict)
    assert isinstance(capital, dict)
    source_profile = pd.Series(fuel)
    source: dict[CaseKey, Case] = {
        REFERENCE: replace(
            base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=source_profile)
        ),
    }
    book = Portfolio(source)
    source.clear()
    source_profile.loc[2030] = 1000.0
    capital[2028] = 0.0
    readback = book.case_for(REFERENCE)
    assert readback is not None
    read_capital = readback.plant.capital_cost_gbp
    assert isinstance(read_capital, dict)
    assert read_capital[2028] == 200e6
    read_capital[2028] = 42.0
    evaluated = evaluate_case(book, REFERENCE)
    assert isinstance(evaluated, ValidCase)
    assert evaluated.result.lcoe_gbp_per_mwh == pytest.approx(86.79049231032488)
    effective = evaluated.effective_inputs
    effective_fuel = effective.scenario.fuel_price_gbp_per_mwh
    assert isinstance(effective_fuel, pd.Series)
    assert effective_fuel[2030] == 28.0
    effective_fuel[2030] = 77.0
    reread_fuel = evaluated.effective_inputs.scenario.fuel_price_gbp_per_mwh
    assert isinstance(reread_fuel, pd.Series)
    assert reread_fuel[2030] == 28.0
    original = evaluate_case(book, REFERENCE)
    assert isinstance(original, ValidCase)
    assert original.result.lcoe_gbp_per_mwh == evaluated.result.lcoe_gbp_per_mwh
