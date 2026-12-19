"""Exercise the annual ledger independently of LCOE."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lconrg import (
    FinancialAssumptions,
    PlantSpec,
    Scenario,
    calculate_annual_cashflows,
    calculate_lcoe,
    load_case,
)


@pytest.mark.parametrize(
    ("load_factor", "operating_cost", "expected_pv", "generation"),
    [(0, 100, 1400, 0), (0.5, 1200, 2500, 100)],
)
def test_annual_cashflows_keep_post_operating_costs(
    load_factor, operating_cost, expected_pv, generation
):
    plant = PlantSpec(
        capacity_mw=2,
        efficiency=0.5,
        start_year=2030,
        lifetime_years=1,
        capital_cost_gbp={2029: 1000},
        fixed_opex_gbp=100,
        variable_opex_gbp_per_mwh=5,
        decommissioning_gbp={2031: 330},
        residual_value_gbp={2031: 110},
    )
    scenario = Scenario(
        load_factor=load_factor, hours_in_year=100, fuel_price_gbp_per_mwh=3
    )
    financial = FinancialAssumptions(base_year=2030, discount_rate=0.1)
    ledger = calculate_annual_cashflows(plant, scenario, financial)

    assert ledger.index.tolist() == [2029, 2030, 2031]
    assert ledger.generation_mwh.tolist() == [0, generation, 0]
    assert ledger.decommissioning_gbp.tolist() == [0, 0, 330]
    assert ledger.residual_value_gbp.tolist() == [0, 0, -110]
    assert ledger.total_cost_gbp.tolist() == [1000, operating_cost, 220]
    assert ledger.discounted_cost_gbp.tolist() == pytest.approx(
        [1100, operating_cost, 200], rel=1e-12, abs=1e-12
    )
    assert ledger.discounted_cost_gbp.sum() == pytest.approx(
        expected_pv, rel=1e-12, abs=1e-12
    )
    if generation == 0:
        with pytest.raises(
            ValueError,
            match=r"^Lifetime discounted generation must be positive and finite\.$",
        ):
            calculate_lcoe(plant, scenario, financial)
    else:
        result = calculate_lcoe(plant, scenario, financial)
        pd.testing.assert_frame_equal(ledger, result.annual_cashflows, check_exact=True)
        assert result.lcoe_gbp_per_mwh == pytest.approx(25, rel=1e-12, abs=1e-12)


def test_dated_cashflows_match_lcoe_and_preserve_idle_calendar():
    case = load_case(Path(__file__).parent / "fixtures" / "pricing" / "dated-stub.json")
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    ledger = calculate_annual_cashflows(case.plant, case.scenario, case.financial)
    pd.testing.assert_frame_equal(ledger, result.annual_cashflows, check_exact=True)

    idle = calculate_annual_cashflows(
        case.plant, replace(case.scenario, load_factor=0), case.financial
    )
    assert idle.generation_mwh.eq(0).all()
    for column in (
        "period_fraction",
        "payment_date_ordinal",
        "discount_factor",
        "capital_gbp",
        "fixed_opex_gbp",
        "decommissioning_gbp",
        "residual_value_gbp",
    ):
        pd.testing.assert_series_equal(idle[column], ledger[column], check_exact=True)


def test_annual_cashflows_rejects_overflow():
    plant = PlantSpec(
        capacity_mw=1e308, efficiency=1, start_year=2030, lifetime_years=1
    )
    scenario = Scenario(load_factor=1, hours_in_year=100)
    financial = FinancialAssumptions(base_year=2030, discount_rate=0)
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="ledger values outside"):
            calculate_annual_cashflows(plant, scenario, financial)
