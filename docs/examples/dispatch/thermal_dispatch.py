"""Check the three-period thermal commitment reference on an installed wheel."""

from datetime import UTC, datetime, timedelta

from lconrg import (
    DispatchForecast,
    DispatchInterval,
    ThermalState,
    ThermalUnit,
    optimise_dispatch,
    perfect_foresight_dispatch,
)

hour = timedelta(hours=1)
origin = datetime(2028, 1, 1, tzinfo=UTC)
intervals = tuple(
    DispatchInterval(origin + i * hour, origin + (i + 1) * hour, origin + i * hour)
    for i in range(3)
)
market = {
    interval.start: {
        "power_price_per_mwh": price,
        "fuel_price_per_mwh": 10.0,
        "carbon_price_per_t": 20.0,
        "available_mw": availability,
    }
    for interval, price, availability in zip(
        intervals, (100.0, 10.0, 200.0), (1.0, 1.0, 0.0), strict=True
    )
}
forecasts = tuple(DispatchForecast(start, origin, row) for start, row in market.items())
opening = ThermalState(on=False, output_mw=0, elapsed=hour)
for start_cost, expected_schedule, expected_margin in (
    (40.0, (1.0, 1.0, 0.0), 10.0),
    (60.0, (0.0, 0.0, 0.0), 0.0),
):
    # Each online hour consumes 2 MWh fuel and emits 0.5 t: £20 + £10.
    unit = ThermalUnit(
        fuel_curve=((1.0, 2.0),),
        emissions_t_per_fuel_mwh=0.25,
        startup_cost=start_cost,
        minimum_on=2 * hour,
    )
    rolling = optimise_dispatch(
        intervals, forecasts, horizon=3, initial_state=opening, model=unit
    )
    hindsight = perfect_foresight_dispatch(
        intervals, market, initial_state=opening, model=unit
    )
    for result in (rolling, hindsight):
        if result.termination != "optimal":
            raise RuntimeError(result.attempts[-1].message)
        schedule = tuple(step.action.output_mw for step in result.steps)
        margin = sum(
            step.action.margin(
                power_price_per_mwh=market[step.interval.start]["power_price_per_mwh"],
                fuel_price_per_mwh=market[step.interval.start]["fuel_price_per_mwh"],
                carbon_price_per_t=market[step.interval.start]["carbon_price_per_t"],
            )
            for step in result.steps
        )
        if any(
            abs(actual - expected) > 1e-8
            for actual, expected in zip(schedule, expected_schedule, strict=True)
        ):
            raise ValueError(f"Unexpected schedule: {schedule}")
        if abs(margin - expected_margin) > 1e-8:
            raise ValueError(f"Unexpected margin: {margin}")
        print(result.mode, start_cost, schedule, margin)
