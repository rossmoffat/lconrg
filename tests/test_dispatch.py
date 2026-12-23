from datetime import UTC, datetime, timedelta, timezone
from math import inf

import pytest

from lconrg import (
    DispatchConstraint,
    DispatchForecast,
    DispatchInterval,
    DispatchProblem,
    DispatchSolve,
    DispatchVariable,
    optimise_dispatch,
    perfect_foresight_dispatch,
    solve_highs,
)


class RecordingModel:
    def __init__(self):
        self.windows = []
        self.applied = []

    def formulate(self, window, state):
        self.windows.append((window, state))
        price = window.market[0]["power"]
        return DispatchProblem((DispatchVariable(1, price, price),))

    def apply(self, interval, state, values, position):
        self.applied.append((interval, position))
        return values[0], state + values[0]


def fixed_value(problem):
    return DispatchSolve("optimal", "fixed", (problem.variables[0].lower,))


@pytest.fixture
def intervals():
    start = datetime(2028, 2, 29, 12, tzinfo=UTC)
    return tuple(
        DispatchInterval(
            instant,
            instant + timedelta(minutes=30),
            instant - timedelta(minutes=10),
        )
        for instant in (
            start,
            start + timedelta(minutes=30),
            start + timedelta(hours=2),
        )
    )


def test_replanning_uses_one_as_of_cutoff_and_carried_state(intervals):
    first, second, third = intervals
    local_zone = timezone(timedelta(hours=1))
    exact_cutoff = first.decision_at.astimezone(local_zone)
    prices = {"power": 5}
    snapshot = DispatchForecast(second.start, exact_cutoff, prices)
    prices["power"] = 1000
    forecasts = (
        DispatchForecast(first.start, exact_cutoff, {"power": -2}),
        DispatchForecast(second.start, second.decision_at, {"power": 100}),
        snapshot,
        DispatchForecast(second.start, exact_cutoff - timedelta(days=1), {"power": 3}),
        DispatchForecast(third.start, second.decision_at, {"power": 12}),
    )
    model = RecordingModel()
    result = optimise_dispatch(
        intervals,
        forecasts,
        horizon=2,
        initial_state=7,
        model=model,
        solver=fixed_value,
    )
    assert result.mode == "rolling"
    assert result.termination == "optimal"
    assert [step.action for step in result.steps] == [-2, 100, 12]
    assert [step.end_state for step in result.steps] == [5, 105, 117]
    assert [state for _, state in model.windows] == [7, 5, 105]
    assert [[row["power"] for row in window.market] for window, _ in model.windows] == [
        [-2, 5],
        [100, 12],
        [12],
    ]
    assert [window.reaches_end for window, _ in model.windows] == [False, True, True]
    assert [attempt.periods for attempt in result.attempts] == [2, 2, 1]
    assert model.applied == [(first, 0), (second, 0), (third, 0)]


def test_benchmark_solves_once_and_labels_hindsight(intervals):
    model = RecordingModel()
    result = perfect_foresight_dispatch(
        intervals,
        {
            row.start: {"power": price}
            for row, price in zip(intervals, [-2, 4, 7], strict=True)
        },
        initial_state=9,
        model=model,
        solver=fixed_value,
    )
    assert result.mode == "perfect_foresight"
    assert [step.end_state for step in result.steps] == [7, 5, 3]
    assert len(result.attempts) == len(model.windows) == 1
    assert model.applied == list(zip(intervals, range(3), strict=True))
    assert [row["power"] for row in model.windows[0][0].market] == [-2, 4, 7]


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (DispatchSolve("limit", "time budget", (2,), 1), "limit"),
        (
            DispatchSolve("infeasible", "constraint conflict", status_code=2),
            "infeasible",
        ),
        (DispatchSolve("unbounded", "missing capacity", status_code=3), "unbounded"),
        (
            DispatchSolve("solver_error", "backend terminated", status_code=4),
            "solver_error",
        ),
        (DispatchSolve("optimal", "wrong bounds", (3,), 0), "solver_error"),
        (DispatchSolve("optimal", "empty vector", (), 0), "solver_error"),
    ],
)
def test_failure_keeps_committed_prefix_and_never_applies_incumbent(
    intervals, failure, expected
):
    forecasts = tuple(
        DispatchForecast(row.start, row.decision_at, {"power": 2}) for row in intervals
    )
    model = RecordingModel()
    answers = iter((DispatchSolve("optimal", "done", (2,), 0), failure))
    result = optimise_dispatch(
        intervals,
        forecasts,
        horizon=1,
        initial_state=0,
        model=model,
        solver=lambda problem: next(answers),
    )
    assert result.termination == expected
    assert len(result.steps) == 1
    assert model.applied == [(intervals[0], 0)]
    assert result.steps[0].end_state == 2
    assert len(result.attempts) == 2
    attempt = result.attempts[-1]
    assert attempt.start == intervals[1].start
    assert attempt.status_code == failure.status_code
    assert attempt.message


def test_forecast_required_inside_horizon_and_at_cutoff(intervals):
    first, second, _ = intervals
    forecasts = (
        DispatchForecast(first.start, first.decision_at, {"power": 5}),
        DispatchForecast(second.start, second.decision_at, {"power": 8}),
    )
    model = RecordingModel()
    with pytest.raises(ValueError, match="No dispatch forecast"):
        optimise_dispatch(
            intervals,
            forecasts,
            horizon=2,
            initial_state=0,
            model=model,
            solver=fixed_value,
        )
    assert model.windows == []
    with pytest.raises(ValueError, match="Duplicate dispatch forecast"):
        optimise_dispatch(
            intervals,
            (*forecasts, forecasts[1]),
            horizon=1,
            initial_state=0,
            model=model,
            solver=fixed_value,
        )


@pytest.mark.parametrize("horizon", [0, True, 1.5])
def test_rejects_invalid_horizon(intervals, horizon):
    with pytest.raises(ValueError, match="positive integer"):
        optimise_dispatch(
            intervals, (), horizon=horizon, initial_state=0, model=RecordingModel()
        )


def test_invalid_delivery_and_elapsed_time(intervals):
    first, second, _ = intervals
    with pytest.raises(ValueError, match="timezone-aware"):
        DispatchInterval(first.start.replace(tzinfo=None), first.end, first.decision_at)
    with pytest.raises(ValueError, match="decision_at <= start < end"):
        DispatchInterval(first.start, first.end, first.end)
    with pytest.raises(ValueError, match="Delivery may not overlap"):
        optimise_dispatch(
            (second, first), (), horizon=1, initial_state=0, model=RecordingModel()
        )
    assert first.hours == 0.5
    with pytest.raises(ValueError, match="exactly one market row"):
        perfect_foresight_dispatch(
            intervals, {}, initial_state=0, model=RecordingModel()
        )


def test_rejects_invalid_linear_inputs():
    with pytest.raises(ValueError, match="finite"):
        DispatchVariable(inf)
    with pytest.raises(ValueError, match="Invalid dispatch bounds"):
        DispatchVariable(1, 2, 1)
    with pytest.raises(ValueError, match="Duplicate variable index"):
        DispatchConstraint(((0, 1), (0, 2)))
    with pytest.raises(ValueError, match="unknown variable"):
        DispatchProblem((DispatchVariable(1),), (DispatchConstraint(((1, 2),)),))


@pytest.mark.parametrize(
    ("row", "variable", "number", "message"),
    [
        ((), DispatchVariable(1, upper=1, integer=True), 0.5, "integrality"),
        (
            (DispatchConstraint(((0, 1),), upper=0.4),),
            DispatchVariable(1),
            1,
            "constraint",
        ),
    ],
)
def test_validates_backend_solution(intervals, row, variable, number, message):
    class Model(RecordingModel):
        def formulate(self, window, state):
            return DispatchProblem((variable,), row)

    first = intervals[0]
    result = optimise_dispatch(
        (first,),
        (DispatchForecast(first.start, first.decision_at, {"power": 2}),),
        horizon=1,
        initial_state=0,
        model=Model(),
        solver=lambda problem: DispatchSolve("optimal", "done", (number,)),
    )
    assert result.termination == "solver_error"
    assert message in result.attempts[0].message
    assert result.steps == ()


def test_highs_solver_status_and_profit_sign():
    pytest.importorskip("scipy")
    problem = DispatchProblem(
        (DispatchVariable(2, upper=1, integer=True), DispatchVariable(1, upper=1)),
        (DispatchConstraint(((0, 1), (1, 1)), upper=1),),
    )
    optimal = solve_highs(problem)
    assert optimal.termination == "optimal"
    assert optimal.status_code == 0
    assert optimal.values == pytest.approx((1, 0))
    infeasible = solve_highs(
        DispatchProblem(problem.variables, (DispatchConstraint((), lower=1),))
    )
    assert infeasible.termination == "infeasible"
    assert infeasible.status_code == 2
    assert infeasible.values is None
    unbounded = solve_highs(DispatchProblem((DispatchVariable(1),)))
    assert unbounded.termination == "unbounded"
    assert unbounded.status_code == 3
    assert unbounded.values is None


def test_highs_node_limit_is_distinct_from_backend_error():
    pytest.importorskip("scipy")
    # A five-node odd cycle has a fractional relaxation, so needs branching.
    problem = DispatchProblem(
        tuple(DispatchVariable(1, 0, 1, True) for _ in range(5)),
        tuple(
            DispatchConstraint(((i, 1), ((i + 1) % 5, 1)), upper=1) for i in range(5)
        ),
    )
    limited = solve_highs(problem, node_limit=0)
    assert limited.termination == "limit"
    assert limited.status_code is not None
    assert "limit" in limited.message.lower()
    assert limited.values is None


def test_highs_model_error_does_not_report_infeasibility():
    pytest.importorskip("scipy")
    # x=0 is feasible. HiGHS rejects the large coefficient before optimization.
    problem = DispatchProblem(
        (DispatchVariable(1, upper=1),),
        (DispatchConstraint(((0, 1e16),), upper=0.1),),
    )
    result = solve_highs(problem)
    assert result.termination == "solver_error"
    assert result.status_code is not None
    assert "model error" in result.message.lower()
    assert result.values is None
    with pytest.raises(ValueError, match="non-negative 32-bit integer"):
        solve_highs(problem, node_limit=2**32)
