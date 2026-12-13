"""Verify pricing attribution against real Workspace commits and native metrics."""

from dataclasses import replace
from decimal import Decimal

import pytest

from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.focus_attribution import cost_attribution, display_delta
from lconrg_app.focus_examples import (
    CCGT,
    ENGINES,
    REFERENCE,
    STARTING_PAIR,
    WIND,
    example_portfolio,
)
from lconrg_app.focus_metrics import focus_metrics
from lconrg_app.portfolio import CaseKey, Portfolio
from lconrg_app.revisions import LoadEdit, LoadYearEdit, PriceShift, Revision, Workspace


def _workspace():
    return Workspace(example_portfolio(), fuelled_technologies={CCGT, ENGINES})


def _case(revision: Revision, key: CaseKey = STARTING_PAIR) -> ValidCase:
    result = revision.cases[key]
    assert isinstance(result, ValidCase)
    return result


def _bridge(workspace, key=STARTING_PAIR, year=None):
    return cost_attribution(
        _case(workspace.pricing_baseline, key), _case(workspace.current, key), year
    )


def _pennies(value):
    return int(Decimal(str(value)) * 100)


def test_multidriver_bridge_is_pricing_based_and_engine_reconciled():
    ws = _workspace()
    # Deliberately edit in the reverse of the attribution order.
    assert ws.apply(LoadEdit(STARTING_PAIR, 0.48))
    assert ws.apply(PriceShift(REFERENCE, "carbon", 1.12))
    assert ws.apply(PriceShift(REFERENCE, "gas", 1.25))
    base, work = _case(ws.pricing_baseline), _case(ws.current)
    result = _bridge(ws)
    assert result is not None
    expected_labels = ["Gas price", "Carbon price", "Load factor"]
    for metric in ("lcoe", "srmc", "fixed"):
        bridge = getattr(result, metric)
        assert bridge is not None
        assert [driver.label for driver in bridge.drivers] == expected_labels
        assert sum(_pennies(d.delta) for d in bridge.drivers) == _pennies(bridge.delta)
        assert _pennies(bridge.working) - _pennies(bridge.baseline) == _pennies(
            bridge.delta
        )
        reference = getattr(focus_metrics(base), metric)
        active = getattr(focus_metrics(work), metric)
        assert bridge.delta == display_delta(active, reference)
    assert result.lcoe.baseline == 86.79
    assert result.lcoe.drivers[0].delta == 11.74
    assert result.lcoe.drivers[1].delta > 0
    assert result.lcoe.drivers[2].delta > 0
    assert result.fixed.delta == 0


def test_market_drivers_affect_eligible_cases_but_load_only_selected():
    ws = _workspace()
    assert ws.apply(PriceShift(REFERENCE, "gas", 1.25))
    assert ws.apply(PriceShift(REFERENCE, "carbon", 0.75))
    assert ws.apply(LoadEdit(STARTING_PAIR, 0.48))
    engines = _bridge(ws, CaseKey(ENGINES, REFERENCE))
    wind = _bridge(ws, CaseKey(WIND, REFERENCE))
    assert [d.label for d in engines.lcoe.drivers] == ["Gas price", "Carbon price"]
    assert engines.lcoe.drivers[1].delta < 0
    assert wind.lcoe.drivers == ()
    assert wind.lcoe.delta == 0


def test_rebase_and_undo_choose_the_correct_anchor_not_last_edit():
    ws = _workspace()
    assert ws.apply(PriceShift(REFERENCE, "gas", 1.25))
    original = _bridge(ws)
    assert original.lcoe.delta == 11.74
    ws.rebase()
    assert _bridge(ws).lcoe.delta == 0
    assert ws.apply(LoadEdit(STARTING_PAIR, 0.48))
    loaded = _bridge(ws)
    assert loaded.lcoe.baseline == 98.53
    assert [d.label for d in loaded.lcoe.drivers] == ["Load factor"]
    assert ws.undo()
    assert _bridge(ws).lcoe.delta == 0
    assert ws.undo()
    assert _bridge(ws) == original


def test_srmc_uses_selected_delivery_or_weighted_first_six_years():
    ws = _workspace()
    assert ws.apply(PriceShift(REFERENCE, "gas", 1.25))
    assert ws.apply(LoadYearEdit(STARTING_PAIR, 2030, 0.10))
    delivery = _bridge(ws, year=2030)
    period = _bridge(ws)
    assert delivery.srmc.drivers[-1].label == "Load factor"
    assert delivery.srmc.drivers[-1].delta == 0
    assert period.srmc.drivers[-1].delta < 0
    assert delivery.srmc.delta != period.srmc.delta
    assert _bridge(ws, year=2055).srmc is None
    assert ws.apply(LoadYearEdit(STARTING_PAIR, 2030, 0.0))
    assert _bridge(ws, year=2030).srmc is None


def test_other_effective_changes_are_not_misattributed_to_known_drivers():
    ws = _workspace()
    pricing = _case(ws.pricing_baseline)
    inputs = pricing.effective_inputs
    changed = replace(
        inputs,
        plant=replace(inputs.plant, fixed_opex_gbp=10_000_000.0),
        scenario=replace(inputs.scenario, carbon_price_gbp_per_tonne=75.0),
    )
    result = evaluate_case(Portfolio({STARTING_PAIR: changed}), STARTING_PAIR)
    bridge = cost_attribution(pricing, result)
    assert [d.label for d in bridge.lcoe.drivers] == [
        "Carbon price",
        "Other assumptions",
    ]
    assert bridge.fixed.drivers[-1].label == "Other assumptions"
    assert bridge.fixed.delta < 0
    assert sum(_pennies(d.delta) for d in bridge.fixed.drivers) == _pennies(
        bridge.fixed.delta
    )
    assert (
        cost_attribution(pricing, replace(result, key=CaseKey(WIND, REFERENCE))) is None
    )
    incompatible = replace(
        changed, financial=replace(changed.financial, price_base_year=2030)
    )
    other_basis = evaluate_case(Portfolio({STARTING_PAIR: incompatible}), STARTING_PAIR)
    assert cost_attribution(pricing, other_basis) is None


@pytest.mark.parametrize(
    ("baseline", "working", "delta"),
    [(1.004, 1.006, 0.01), (1.006, 1.004, -0.01), (-2.675, -2.674, 0.0)],
)
def test_display_delta_subtracts_the_visible_endpoints(baseline, working, delta):
    assert display_delta(working, baseline) == delta
