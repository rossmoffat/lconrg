from dataclasses import replace
from datetime import timedelta
from fractions import Fraction

import pytest

from docs.examples.dispatch.hybrid_dispatch import (
    START,
    financed_inputs,
    hindsight,
    precomputed,
    reference,
    rolling,
)
from lconrg import (
    BatteryMaintenance,
    BatteryState,
    DispatchSolve,
    HybridFlow,
    optimise_dispatch,
    replay_simulation_draw,
    settle_hybrid_dispatch,
    settle_hybrid_schedule,
    simulate,
)


def test_precomputed_export_eligibility_and_monthly_cash():
    result = precomputed(80)
    assert result.mode == "precomputed"
    jan_in, jan_idle, feb_out, feb_idle = result.intervals[22:26]
    assert [row.export_mwh for row in result.intervals[22:26]] == [2, 2, 0.5, 0]
    assert [row.direct_export_mwh for row in result.intervals[22:26]] == [2, 2, 0, 0]
    assert [row.end_state.stored_mwh for row in result.intervals[22:26]] == [
        0.8,
        0.8,
        0,
        0,
    ]
    assert [row.curtailed_mwh for row in result.intervals[22:26]] == [0, 0, 0, 0]
    assert jan_in.battery.charge_conversion_loss_mwh == pytest.approx(0.2)
    assert feb_out.battery.discharge_conversion_loss_mwh == pytest.approx(0.3)
    lines = [line for row in result.power.intervals for line in row.lines]
    assert (
        sum(line.amount for line in lines if line.component == "cfd_difference") == 120
    )
    assert (
        sum(
            line.amount
            for line in lines
            if line.component in ("cfd_sale", "merchant_sale")
        )
        == 90
    )
    assert [row.energy_mwh for row in result.power.months] == [4, 0.5]
    assert [month.operating_cash for month in result.months] == [200, 10]


def test_schedule_charging_reduces_curtailment_and_delayed_cash_is_separate():
    intervals, plant, initial, _, prices, terms = reference(80)
    extra = {intervals[22].start: BatteryMaintenance(augment_mwh=1, cost=7)}
    plant = replace(plant, battery=replace(plant.battery, maintenance=extra))
    feb = intervals[24].start.date()
    prices = (
        *prices[:22],
        *(replace(row, payment_date=feb) for row in prices[22:24]),
        *prices[24:],
    )
    result = settle_hybrid_schedule(
        plant, initial, intervals, [HybridFlow()] * 48, prices, terms
    )
    assert result.intervals[22].curtailed_mwh == 1
    assert result.intervals[22].end_state.capacity_mwh == 2
    assert [month.accrued_revenue for month in result.power.months] == [200, 0]
    assert [month.settled_power_cash for month in result.months] == [120, 80]
    assert [month.operating_cash for month in result.months] == [113, 80]


@pytest.mark.parametrize(
    ("index", "flow", "error"),
    [
        (0, HybridFlow(charge_mwh=1), "surplus or headroom"),
        (22, HybridFlow(discharge_mwh=0.5), "surplus or headroom"),
        (24, HybridFlow(discharge_mwh=0.5), "cell bounds"),
        (24, HybridFlow(discharge_mwh=5e-7), "cell bounds"),
        (22, HybridFlow(charge_mwh=1), "terminal energy"),
    ],
)
def test_reject_infeasible_schedule(index, flow, error):
    intervals, plant, initial, _, prices, terms = reference(80)
    flows = [HybridFlow()] * 48
    flows[index] = flow
    with pytest.raises(ValueError, match=error):
        settle_hybrid_schedule(plant, initial, intervals, flows, prices, terms)


def test_roundoff_at_empty_battery_does_not_create_paid_energy():
    intervals, plant, initial, _, prices, terms = reference(80)
    flows = [HybridFlow(discharge_mwh=5e-10)] * 48
    result = settle_hybrid_schedule(plant, initial, intervals, flows, prices, terms)
    assert all(row.battery.export_mwh == 0 for row in result.intervals)
    assert sum(row.energy_mwh for row in result.power.months) == 4


def test_rolling_revision_after_commitment_and_hindsight():
    pytest.importorskip("scipy")
    early = rolling(80)
    on_cutoff = rolling(80, revision=START + timedelta(hours=24))
    late = rolling(80, revision=START + timedelta(hours=24, minutes=15))
    perfect = hindsight(80)
    assert early == on_cutoff
    assert early.mode == late.mode == "rolling"
    assert perfect.mode == "perfect_foresight"
    assert early.intervals[23].end_state.stored_mwh == pytest.approx(0.8)
    assert early.intervals[24].battery.export_mwh == 0
    assert early.intervals[25].battery.export_mwh == pytest.approx(0.5)
    assert late.intervals[24].battery.export_mwh == pytest.approx(0.5)
    for result, february in ((early, 40), (perfect, 40), (late, 10)):
        assert [m.operating_cash for m in result.months] == pytest.approx(
            [200, february]
        )
        assert sum(m.energy_mwh for m in result.power.months) == pytest.approx(4.5)


def test_incomplete_or_mismatched_dispatch_is_not_settled():
    intervals, plant, initial, forecasts, prices, terms = reference(80)
    failure = optimise_dispatch(
        intervals,
        forecasts,
        horizon=2,
        initial_state=initial,
        model=plant,
        solver=lambda _: DispatchSolve("limit", "synthetic time limit"),
    )
    with pytest.raises(ValueError, match="Cannot settle failed"):
        settle_hybrid_dispatch(plant, initial, failure, prices, terms)

    pytest.importorskip("scipy")
    result = optimise_dispatch(
        intervals, forecasts, horizon=2, initial_state=initial, model=plant
    )
    with pytest.raises(ValueError, match="differ from the committed dispatch"):
        settle_hybrid_dispatch(plant, BatteryState(0, 2), result, prices, terms)
    changed = replace(
        plant, renewable_mwh=dict(plant.renewable_mwh) | {intervals[23].start: 1}
    )
    with pytest.raises(ValueError, match="differ from the committed dispatch"):
        settle_hybrid_dispatch(changed, initial, result, prices, terms)


def test_financed_replay_on_matched_price_paths():
    pytest.importorskip("scipy")
    inputs = financed_inputs()
    results = simulate(inputs, seed=181, draws_per_path=2)
    fixed = simulate(financed_inputs(approximate=True), seed=181, draws_per_path=2)
    assert results.failed_weight == fixed.failed_weight == 0
    assert results.economic_default_weight == Fraction(2, 5)
    assert fixed.economic_default_weight == 1
    assert simulate(inputs, seed=181, draws_per_path=2, workers=2) == results
    for draw in results.draws:
        assert (
            replay_simulation_draw(
                inputs, results, path_id=draw.path_id, draw_index=draw.draw_index
            )
            == draw
        )
    with pytest.raises(ValueError, match="manifest|scenario"):
        replay_simulation_draw(
            financed_inputs(approximate=True), results, path_id="spike", draw_index=1
        )
