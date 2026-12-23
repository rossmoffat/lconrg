"""Public thermal model through the rolling and hindsight APIs."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from lconrg import (
    DispatchForecast,
    DispatchInterval,
    ThermalState,
    ThermalUnit,
    optimise_dispatch,
    perfect_foresight_dispatch,
)

HOUR = timedelta(hours=1)
OFF = ThermalState(False, 0, HOUR)


def _timeline(count, duration=HOUR):
    origin = datetime(2028, 1, 1, tzinfo=UTC)
    return tuple(
        DispatchInterval(
            origin + index * duration,
            origin + (index + 1) * duration,
            origin + index * duration,
        )
        for index in range(count)
    )


def _market(price, available=1, fuel=0, carbon=0):
    return dict(
        power_price_per_mwh=price,
        fuel_price_per_mwh=fuel,
        carbon_price_per_t=carbon,
        available_mw=available,
    )


def _forecasts(periods, market):
    return [
        DispatchForecast(interval.start, periods[0].decision_at, values)
        for interval, values in zip(periods, market, strict=True)
    ]


@pytest.fixture(autouse=True)
def _requires_optional_solver():
    pytest.importorskip("scipy")


@pytest.mark.parametrize(
    "startup, schedule, margin", [(40, [1, 1, 0], 10), (60, [0, 0, 0], 0)]
)
def test_enumerated_commitment(startup, schedule, margin):
    periods = _timeline(3)
    market = [_market(100), _market(10), _market(200, 0)]
    unit = ThermalUnit(((1, 0),), 0, 30, startup, minimum_on=2 * HOUR)
    hindsight = perfect_foresight_dispatch(
        periods,
        {row.start: values for row, values in zip(periods, market, strict=True)},
        initial_state=OFF,
        model=unit,
    )
    rolling = optimise_dispatch(
        periods, _forecasts(periods, market), horizon=3, initial_state=OFF, model=unit
    )
    assert rolling.mode == "rolling"
    assert hindsight.mode == "perfect_foresight"
    for result in (rolling, hindsight):
        assert result.termination == "optimal"
        assert [row.action.output_mw for row in result.steps] == schedule
        assert sum(
            row.action.margin(
                power_price_per_mwh=values["power_price_per_mwh"],
                fuel_price_per_mwh=0,
                carbon_price_per_t=0,
            )
            for row, values in zip(result.steps, market, strict=True)
        ) == pytest.approx(margin, abs=1e-8)


def test_elapsed_and_outage_survive_a_one_interval_window():
    periods = _timeline(5, HOUR / 2)
    unit = ThermalUnit(((1, 0),), 0, 30, minimum_on=2 * HOUR)
    market = [_market(100), *[_market(0)] * 3, _market(0, 0)]
    forecasts = _forecasts(periods, market)
    first = optimise_dispatch(
        periods[:1], forecasts, horizon=1, initial_state=OFF, model=unit
    )
    carry = first.steps[-1].end_state
    assert carry == ThermalState(True, 1, HOUR / 2, periods[0].end)
    second = optimise_dispatch(
        periods[1:], forecasts, horizon=1, initial_state=carry, model=unit
    )
    assert [row.action.output_mw for row in second.steps] == [1, 1, 1, 0]
    assert second.steps[-1].action.shutdown
    with pytest.raises(ValueError, match="contiguous"):
        optimise_dispatch(
            periods[2:], forecasts, horizon=1, initial_state=carry, model=unit
        )
    market[1] = _market(0, 0)
    failed = optimise_dispatch(
        periods, _forecasts(periods, market), horizon=1, initial_state=OFF, model=unit
    )
    assert failed.termination == "infeasible"
    assert failed.steps == first.steps


def test_minimum_off_applies_until_elapsed_boundary():
    periods = _timeline(5, HOUR / 2)
    unit = ThermalUnit(((1, 0),), 0, minimum_off=2 * HOUR)
    prices = [_market(-100), *[_market(100)] * 4]
    result = optimise_dispatch(
        periods,
        _forecasts(periods, prices),
        horizon=1,
        initial_state=ThermalState(True, 1, HOUR),
        model=unit,
    )
    assert [row.action.output_mw for row in result.steps] == [0, 0, 0, 0, 1]


def test_carried_off_with_nonconvex_fuel_curve_is_feasible():
    periods = _timeline(2)
    unit = ThermalUnit(((1, 4), (2, 9), (4, 11)), 0, minimum_off=HOUR)
    market = [_market(0, 4), _market(100, 4, 40)]
    result = perfect_foresight_dispatch(
        periods,
        {row.start: values for row, values in zip(periods, market, strict=True)},
        initial_state=ThermalState(False, 0, HOUR / 2),
        model=unit,
    )
    assert result.termination == "optimal"
    assert [row.action.output_mw for row in result.steps] == [0, 0]


def test_startup_upper_bound_retains_economic_optimum():
    periods = _timeline(1, 1.5 * HOUR)
    unit = ThermalUnit(
        ((1, 1), (4, 10)),
        0.4,
        variable_cost_per_mwh=11,
        startup_cost=5,
        startup_max_mw=2,
    )
    market = _market(119, 4, 13, 56)
    result = perfect_foresight_dispatch(
        periods, {periods[0].start: market}, initial_state=OFF, model=unit
    )
    assert result.termination == "optimal"
    action = result.steps[0].action
    assert action.output_mw == pytest.approx(2, abs=1e-8)
    assert action.margin(
        power_price_per_mwh=119, fuel_price_per_mwh=13, carbon_price_per_t=56
    ) == pytest.approx(106.6, abs=1e-8)


def test_fuel_segments_and_carbon_audit():
    periods = _timeline(1, HOUR / 2)
    unit = ThermalUnit(((1, 3), (2, 5), (4, 11)), 0.2, 4)
    result = perfect_foresight_dispatch(
        periods,
        {periods[0].start: _market(56, 4, 10, 50)},
        initial_state=OFF,
        model=unit,
    )
    action = result.steps[0].action
    assert (
        action.output_mw,
        action.generation_mwh,
        action.fuel_mwh,
        action.emissions_t,
    ) == pytest.approx((2, 1, 2.5, 0.5), abs=1e-8)
    assert action.margin(
        power_price_per_mwh=56, fuel_price_per_mwh=10, carbon_price_per_t=50
    ) == pytest.approx(2, abs=1e-8)


def test_late_availability_and_price_only_change_hindsight_before_publication():
    periods = _timeline(2)
    unit = ThermalUnit(((1, 0),), 0, 30, minimum_on=2 * HOUR)
    market = [_market(90), _market(20, 0)]
    outturn = _market(200)
    forecasts = _forecasts(periods, market)
    forecasts.append(
        DispatchForecast(periods[1].start, periods[1].decision_at, outturn)
    )
    result = optimise_dispatch(
        periods, forecasts, horizon=2, initial_state=OFF, model=unit
    )
    hindsight = perfect_foresight_dispatch(
        periods,
        {periods[0].start: market[0], periods[1].start: outturn},
        initial_state=OFF,
        model=unit,
    )
    assert [row.action.output_mw for row in result.steps] == [0, 1]
    assert [row.action.output_mw for row in hindsight.steps] == [1, 1]
    assert result.steps[-1].end_state.elapsed == HOUR


def test_startup_ramps_and_shutdown_cap():
    periods = _timeline(5, HOUR / 2)
    unit = ThermalUnit(
        ((1, 0), (5, 0)),
        0,
        ramp_up_mw_per_hour=2,
        ramp_down_mw_per_hour=4,
        startup_max_mw=2,
        shutdown_max_mw=1,
    )
    market = [_market(70, 5)] * 4 + [_market(70, 0)]
    result = optimise_dispatch(
        periods, _forecasts(periods, market), horizon=5, initial_state=OFF, model=unit
    )
    assert [row.action.output_mw for row in result.steps] == pytest.approx(
        [2, 3, 3, 1, 0]
    )
    assert result.steps[0].action.startup
    assert result.steps[-1].action.shutdown
    assert sum(row.action.generation_mwh for row in result.steps) == pytest.approx(4.5)
    impossible = replace(unit, shutdown_max_mw=0.5, minimum_on=3 * HOUR)
    fail = optimise_dispatch(
        periods,
        _forecasts(periods, market),
        horizon=5,
        initial_state=ThermalState(True, 2, HOUR),
        model=impossible,
    )
    assert fail.termination == "infeasible"
    assert not fail.steps
