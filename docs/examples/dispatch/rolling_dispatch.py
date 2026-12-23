"""Check forecast timing with a synthetic two-period dispatch model."""

from datetime import UTC, datetime, timedelta
from math import isclose

from lconrg import (
    DispatchConstraint,
    DispatchForecast,
    DispatchInterval,
    DispatchProblem,
    DispatchResult,
    DispatchVariable,
    DispatchWindow,
    optimise_dispatch,
    perfect_foresight_dispatch,
)


class TestStore:
    """Represent a lossless 1 MWh store only for this reference."""

    def formulate(self, window: DispatchWindow, state: float) -> DispatchProblem:
        """Use charge, discharge, end energy and binary charge mode per period."""
        variables = []
        rows = []
        for index, (interval, forecast) in enumerate(
            zip(window.intervals, window.market, strict=True)
        ):
            offset = 4 * index
            charge, discharge, inventory, charging = range(offset, offset + 4)
            quantity = interval.hours  # 1 MW multiplied by elapsed hours.
            price = forecast["power"]
            end_limit = (
                0.0
                if window.reaches_end and index == len(window.intervals) - 1
                else 1.0
            )
            variables.extend(
                (
                    DispatchVariable(-price, upper=quantity),
                    DispatchVariable(price, upper=quantity),
                    DispatchVariable(0.0, upper=end_limit),
                    DispatchVariable(0.0, upper=1.0, integer=True),
                )
            )

            energy = ((charge, -1.0), (discharge, 1.0), (inventory, 1.0))
            if index == 0:
                rows.append(DispatchConstraint(energy, state, state))
            else:
                rows.append(DispatchConstraint((*energy, (inventory - 4, -1.0)), 0, 0))
            rows.append(
                DispatchConstraint(((charge, 1), (charging, -quantity)), upper=0)
            )
            rows.append(
                DispatchConstraint(
                    ((discharge, 1), (charging, quantity)), upper=quantity
                )
            )
        return DispatchProblem(tuple(variables), tuple(rows))

    def apply(
        self,
        interval: DispatchInterval,
        state: float,
        values: tuple[float, ...],
        position: int,
    ) -> tuple[float, float]:
        """Return signed net export in MWh and carry the ending energy in MWh."""
        charge, discharge, inventory, _ = values[4 * position : 4 * (position + 1)]
        return discharge - charge, inventory


def reference_run(
    initial_forecast: float,
    second_outturn: float,
    interval_minutes: int = 60,
    initial_state: float = 0.0,
) -> tuple[DispatchResult[float, float], DispatchResult[float, float], float, float]:
    """Run rolling and hindsight on the same timeline, then settle both at outturns."""
    first = datetime(2028, 2, 29, 12, tzinfo=UTC)
    duration = timedelta(minutes=interval_minutes)
    second = first + duration
    periods = (
        DispatchInterval(first, second, first - timedelta(minutes=5)),
        DispatchInterval(second, second + duration, second - timedelta(minutes=5)),
    )
    early = first - timedelta(minutes=10)
    revision = first
    forecasts = (
        DispatchForecast(first, early, {"power": 10}),
        DispatchForecast(second, early, {"power": initial_forecast}),
        DispatchForecast(second, revision, {"power": second_outturn}),
    )
    outturn = {first: {"power": 10.0}, second: {"power": second_outturn}}
    model = TestStore()
    rolling = optimise_dispatch(
        periods, forecasts, horizon=2, initial_state=initial_state, model=model
    )
    hindsight = perfect_foresight_dispatch(
        periods, outturn, initial_state=initial_state, model=model
    )
    realised_cash = [
        sum(step.action * outturn[step.interval.start]["power"] for step in run.steps)
        for run in (rolling, hindsight)
    ]
    return rolling, hindsight, realised_cash[0], realised_cash[1]


def main() -> None:
    """Check the independent reference values at absolute tolerance 1e-8."""
    for outlook, outturn, minutes, actions, expected_cash, expected_hindsight in (
        (6.0, 30.0, 60, (0.0, 0.0), 0.0, 20.0),
        (6.0, 80.0, 60, (0.0, 0.0), 0.0, 70.0),
        (30.0, 20.0, 60, (-1.0, 1.0), 10.0, 10.0),
        (30.0, 20.0, 30, (-0.5, 0.5), 5.0, 5.0),
    ):
        rolling, hindsight, cash, hindsight_cash = reference_run(
            outlook, outturn, minutes
        )
        if rolling.mode != "rolling" or hindsight.mode != "perfect_foresight":
            raise AssertionError("Dispatch runs have incorrect labels")
        if rolling.termination != "optimal" or hindsight.termination != "optimal":
            raise AssertionError("Dispatch failed to find the reference optima")
        observed = (
            *(step.action for step in rolling.steps),
            rolling.steps[0].end_state,
            rolling.steps[1].end_state,
            cash,
            hindsight_cash,
        )
        expected = (*actions, -actions[0], 0.0, expected_cash, expected_hindsight)
        for actual, value in zip(observed, expected, strict=True):
            if not isclose(actual, value, abs_tol=1e-8, rel_tol=0):
                raise AssertionError(f"Expected {value}, got {actual}")
        print(
            f"{minutes} min, forecast {outlook:g}, outturn {outturn:g} "
            f"| rolling GBP {cash:g} | perfect foresight GBP {hindsight_cash:g}"
        )
    rolling, hindsight, _, _ = reference_run(6, 30, 15, initial_state=1.0)
    for result in (rolling, hindsight):
        if result.termination != "infeasible" or result.steps:
            raise AssertionError("An infeasible dispatch must not apply an action")


if __name__ == "__main__":
    main()
