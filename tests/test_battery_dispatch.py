from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("scipy")

from lconrg import (  # noqa: E402
    Battery,
    BatteryMaintenance,
    BatteryReserve,
    BatteryState,
    DispatchForecast,
    DispatchInterval,
    DispatchSolve,
    optimise_dispatch,
    perfect_foresight_dispatch,
    solve_highs,
)

START = datetime(2030, 1, 1, tzinfo=UTC)


def intervals(count, hours=1):
    return tuple(
        DispatchInterval(
            START + i * timedelta(hours=hours),
            START + (i + 1) * timedelta(hours=hours),
            START + i * timedelta(hours=hours),
        )
        for i in range(count)
    )


def forecasts(delivery, prices, cutoff=START):
    return tuple(
        DispatchForecast(row.start, cutoff, {"power_price_per_mwh": price})
        for row, price in zip(delivery, prices, strict=True)
    )


def hindsight(delivery, prices, model, opening):
    return perfect_foresight_dispatch(
        delivery,
        {
            period.start: {"power_price_per_mwh": price}
            for period, price in zip(delivery, prices, strict=True)
        },
        initial_state=opening,
        model=model,
    )


@pytest.mark.parametrize(
    ("second_forecast", "second_outturn", "carried", "cash", "benchmark"),
    [(6, 30, 0, 0, 20), (6, 80, 0, 0, 70), (30, 20, 1, 10, 10)],
)
def test_cutoff_and_actual_settlement(
    second_forecast, second_outturn, carried, cash, benchmark
):
    delivery = intervals(2)
    prices = (10, second_outturn)
    battery = Battery(1, 1, 1, 1, terminal_energy_mwh=0)
    opening = BatteryState(0, 1)
    result = optimise_dispatch(
        delivery,
        forecasts(delivery, (10, second_forecast))
        + forecasts(delivery[1:], (second_outturn,), delivery[1].decision_at),
        horizon=2,
        initial_state=opening,
        model=battery,
    )
    assert result.mode == "rolling"
    assert result.termination == "optimal"
    assert result.steps[0].end_state.stored_mwh == pytest.approx(carried)
    assert result.steps[1].end_state.stored_mwh == pytest.approx(0)
    assert sum(
        step.action.margin(power_price_per_mwh=price)
        for step, price in zip(result.steps, prices, strict=True)
    ) == pytest.approx(cash)
    backtest = hindsight(delivery, prices, battery, opening)
    assert backtest.mode == "perfect_foresight"
    assert sum(
        step.action.margin(power_price_per_mwh=price)
        for step, price in zip(backtest.steps, prices, strict=True)
    ) == pytest.approx(benchmark)


@pytest.mark.parametrize(
    ("value", "exported", "stored", "cash"), [(20, 0.3, 0.4, 4), (40, 0, 0.8, -8)]
)
def test_half_hour_asymmetric_efficiency_and_terminal(value, exported, stored, cash):
    delivery = intervals(2, hours=0.5)
    battery = Battery(2, 0.6, 0.8, 0.75, terminal_value_per_mwh=value)
    result = hindsight(delivery, (8, 40), battery, BatteryState(0, 1))
    first, last = result.steps
    assert first.action.import_mwh == pytest.approx(1)
    assert first.action.charge_conversion_loss_mwh == pytest.approx(0.2)
    assert first.end_state.stored_mwh == pytest.approx(0.8)
    assert last.action.export_mwh == pytest.approx(exported)
    assert last.action.discharge_conversion_loss_mwh == pytest.approx(exported / 3)
    assert last.end_state.stored_mwh == pytest.approx(stored)
    assert first.action.margin(power_price_per_mwh=8) + last.action.margin(
        power_price_per_mwh=40
    ) == pytest.approx(cash)
    assert battery.terminal_value(last.end_state) == pytest.approx(stored * value)


def test_rolling_capacity_events_and_conservation():
    delivery = intervals(3)
    first, second, last = (row.start for row in delivery)
    maintenance = {
        first: BatteryMaintenance(augment_mwh=0.5, cost=7),
        last: BatteryMaintenance(replacement_capacity_mwh=2, cost=11),
    }
    battery = Battery(
        1.5,
        1.5,
        0.8,
        0.8,
        hourly_energy_retention=0.9,
        calendar_fade_mwh_per_hour=0.1,
        cycle_fade_mwh_per_cell_mwh=0.1,
        terminal_energy_mwh=0.8,
        terminal_value_per_mwh=5,
        maintenance=maintenance,
        reserve={
            first: BatteryReserve(-0.5, 0.5, 6),
            second: BatteryReserve(0.4, 0.5, 10),
        },
    )
    maintenance.clear()
    opening = BatteryState(0.5, 1.5)
    prices = (-10, 40, -4)
    result = optimise_dispatch(
        delivery,
        forecasts(delivery, prices),
        horizon=2,
        initial_state=opening,
        model=battery,
    )
    assert result.termination == "optimal"
    states = (opening, *(step.end_state for step in result.steps))
    assert [state.stored_mwh for state in states[1:]] == pytest.approx(
        [1.25, 0.25, 0.8]
    )
    assert [state.capacity_mwh for state in states[1:]] == pytest.approx(
        [1.82, 1.6325, 1.82]
    )
    actions = tuple(step.action for step in result.steps)
    assert [action.import_mwh for action in actions] == pytest.approx([1, 0, 1])
    assert [action.export_mwh for action in actions] == pytest.approx([0, 0.7, 0])
    assert [action.standing_loss_mwh for action in actions] == pytest.approx(
        [0.05, 0.125, 0]
    )
    assert [action.reserve_cash for action in actions] == pytest.approx([3, 4, 0])
    assert actions[0].augmentation_cost == 7
    assert actions[2].replacement_cost == 11
    assert actions[2].replacement_energy_loss_mwh == pytest.approx(0.25)
    assert actions[2].retired_capacity_mwh == pytest.approx(1.6325)
    for before, after, action in zip(states[:-1], states[1:], actions, strict=True):
        assert after.stored_mwh == pytest.approx(
            before.stored_mwh
            + action.import_mwh
            - action.export_mwh
            - action.charge_conversion_loss_mwh
            - action.discharge_conversion_loss_mwh
            - action.standing_loss_mwh
            - action.replacement_energy_loss_mwh
        )
        assert after.capacity_mwh == pytest.approx(
            before.capacity_mwh
            + action.added_capacity_mwh
            - action.retired_capacity_mwh
            - action.calendar_capacity_loss_mwh
            - action.cycling_capacity_loss_mwh
        )
    assert sum(
        action.margin(power_price_per_mwh=price)
        for action, price in zip(actions, prices, strict=True)
    ) == pytest.approx(31)
    assert battery.terminal_value(states[-1]) == pytest.approx(4)


def test_down_reserve_accounts_for_headroom_and_activated_wear():
    delivery = intervals(1)
    battery = Battery(
        2,
        2,
        0.8,
        0.75,
        cycle_fade_mwh_per_cell_mwh=0.25,
        reserve={START: BatteryReserve(-0.5, 0.5)},
    )
    negative = hindsight(delivery, (-20,), battery, BatteryState(0, 1))
    (step,) = negative.steps
    assert step.action.import_mwh == pytest.approx(0.75)
    assert step.end_state.stored_mwh == pytest.approx(0.6)
    assert step.end_state.capacity_mwh == pytest.approx(0.85)
    assert step.action.reserve_mw == -0.5
    positive = hindsight(delivery, (20,), battery, BatteryState(0.4, 1))
    assert positive.steps[0].action.export_mwh == 0


def test_negative_tariff_cannot_profit_from_simultaneous_import_and_export():
    battery = Battery(1, 1, 0.8, 0.75, terminal_energy_mwh=0)
    result = hindsight(intervals(1), (-20,), battery, BatteryState(0, 1))
    (step,) = result.steps
    assert step.action.import_mwh == step.action.export_mwh == 0


def test_impossible_commitments_and_failed_solver_keep_the_committed_prefix():
    delivery = intervals(2)
    prices = (10, 20)
    battery = Battery(1, 1, 1, 1, reserve={delivery[1].start: BatteryReserve(2, 1)})
    result = optimise_dispatch(
        delivery,
        forecasts(delivery, prices),
        horizon=1,
        initial_state=BatteryState(0, 1),
        model=battery,
    )
    assert result.termination == "infeasible"
    assert len(result.steps) == 1

    def limited(problem):
        return (
            DispatchSolve("limit", "test limit")
            if problem.variables[2].profit == -20
            else solve_highs(problem)
        )

    result = optimise_dispatch(
        delivery,
        forecasts(delivery, prices),
        horizon=1,
        initial_state=BatteryState(0, 1),
        model=Battery(1, 1, 1, 1),
        solver=limited,
    )
    assert result.termination == "limit"
    assert len(result.steps) == 1
    assert result.attempts[-1].message == "test limit"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"charge_efficiency": True},
        {"discharge_efficiency": 0.0},
        {"calendar_fade_mwh_per_hour": -0.1},
        {"cycle_fade_mwh_per_cell_mwh": 1.1},
        {"terminal_value_per_mwh": float("inf")},
    ],
)
def test_reject_invalid_physics(kwargs):
    terms = dict(
        import_limit_mw=1,
        export_limit_mw=1,
        charge_efficiency=1,
        discharge_efficiency=1,
    )
    with pytest.raises(ValueError):
        Battery(**(terms | kwargs))


def test_reject_unknown_market_field_and_overlong_reserve_and_discontinuity():
    delivery = intervals(1)
    with pytest.raises(ValueError, match="power_price"):
        optimise_dispatch(
            delivery,
            [DispatchForecast(START, START, {"unknown": 0})],
            horizon=1,
            initial_state=BatteryState(0, 1),
            model=Battery(1, 1, 1, 1),
        )
    with pytest.raises(ValueError, match="activation"):
        hindsight(
            delivery,
            (0,),
            Battery(1, 1, 1, 1, reserve={START: BatteryReserve(1, 2)}),
            BatteryState(0, 1),
        )
    with pytest.raises(ValueError, match="contiguous"):
        hindsight(
            delivery,
            (0,),
            Battery(1, 1, 1, 1),
            BatteryState(0, 1, START - timedelta(hours=1)),
        )


def test_rounded_mode_must_remain_feasible():
    def near_integer(_problem):
        return DispatchSolve(
            "optimal", "fractional mode", (0, 1, 0.0009, 0.0009, 0.9999991, 1, 0, 1)
        )

    result = optimise_dispatch(
        intervals(1),
        forecasts(intervals(1), (-100,)),
        horizon=1,
        initial_state=BatteryState(0, 1),
        model=Battery(1000, 1000, 1, 1, terminal_energy_mwh=0),
        solver=near_integer,
    )
    assert result.termination == "solver_error"
    assert result.steps == ()


def test_misaligned_event_rejected_within_the_window():
    battery = Battery(
        1, 1, 1, 1, reserve={START + timedelta(minutes=30): BatteryReserve(1, 0.5)}
    )
    with pytest.raises(ValueError, match="align"):
        hindsight(intervals(1), (0,), battery, BatteryState(1, 1))
