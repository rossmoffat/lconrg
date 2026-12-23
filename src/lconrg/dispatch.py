"""Rolling dispatch with point-in-time forecasts and a pluggable linear solver."""

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from math import fsum, inf, isfinite, isnan
from numbers import Real
from types import MappingProxyType
from typing import Generic, Literal, Protocol, TypeVar

_State = TypeVar("_State")
_Action = TypeVar("_Action")
_Action_co = TypeVar("_Action_co", covariant=True)
DispatchTermination = Literal[
    "optimal", "limit", "infeasible", "unbounded", "solver_error"
]
_TERMINATIONS = frozenset(
    ("optimal", "limit", "infeasible", "unbounded", "solver_error")
)
_FEASIBILITY_TOLERANCE = 1e-6


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Dispatch timestamps must be timezone-aware datetimes")
    return value.astimezone(UTC)


def _number(value: float, *, allow_infinite: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Dispatch values must be real numbers")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("Dispatch value exceeds floating-point range") from exc
    if isnan(value) or (not allow_infinite and not isfinite(value)):
        raise ValueError("Dispatch values must be finite unless used as open bounds")
    return value


def _bounds(lower: float, upper: float) -> tuple[float, float]:
    lower = _number(lower, allow_infinite=True)
    upper = _number(upper, allow_infinite=True)
    if lower > upper or lower == inf or upper == -inf:
        raise ValueError("Invalid dispatch bounds")
    return lower, upper


def _market_values(values: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("Dispatch market values must be a non-empty mapping")
    if any(not isinstance(key, str) or not key.strip() for key in values):
        raise ValueError("Dispatch market fields must have non-empty string names")
    return MappingProxyType({key: _number(value) for key, value in values.items()})


@dataclass(frozen=True)
class DispatchInterval:
    """Delivery start and end, and the decision cutoff, all normalized to UTC."""

    start: datetime
    end: datetime
    decision_at: datetime

    def __post_init__(self) -> None:
        """Validate and normalize timestamps."""
        for field in ("start", "end", "decision_at"):
            object.__setattr__(self, field, _utc(getattr(self, field)))
        if not self.decision_at <= self.start < self.end:
            raise ValueError("Dispatch requires decision_at <= start < end")

    @property
    def hours(self) -> float:
        """Return the delivery duration in elapsed hours."""
        return (self.end - self.start).total_seconds() / 3600


@dataclass(frozen=True)
class DispatchForecast:
    """One complete forecast row for a delivery start and publication instant."""

    delivery_start: datetime
    published_at: datetime
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        """Snapshot the forecast so later mutations cannot change a vintage."""
        object.__setattr__(self, "delivery_start", _utc(self.delivery_start))
        object.__setattr__(self, "published_at", _utc(self.published_at))
        object.__setattr__(self, "values", _market_values(self.values))


@dataclass(frozen=True)
class DispatchWindow:
    """Delivery periods and corresponding market inputs passed to the model."""

    intervals: tuple[DispatchInterval, ...]
    market: tuple[Mapping[str, float], ...]
    reaches_end: bool


@dataclass(frozen=True)
class DispatchVariable:
    """One linear profit coefficient, variable bounds and an integer flag."""

    profit: float
    lower: float = 0.0
    upper: float = inf
    integer: bool = False

    def __post_init__(self) -> None:
        """Validate one variable."""
        lower, upper = _bounds(self.lower, self.upper)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "profit", _number(self.profit))
        if not isinstance(self.integer, bool):
            raise ValueError("Dispatch variable integer flag must be boolean")


@dataclass(frozen=True)
class DispatchConstraint:
    """Sparse linear row with (variable index, coefficient) pairs and bounds."""

    terms: tuple[tuple[int, float], ...]
    lower: float = -inf
    upper: float = inf

    def __post_init__(self) -> None:
        """Validate the sparse row and snapshot its terms."""
        lower, upper = _bounds(self.lower, self.upper)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        terms = tuple((index, _number(value)) for index, value in self.terms)
        if any(type(index) is not int or index < 0 for index, _ in terms):
            raise ValueError("Dispatch variable indices must be non-negative integers")
        if len({index for index, _ in terms}) != len(terms):
            raise ValueError("Duplicate variable index in dispatch constraint")
        object.__setattr__(self, "terms", terms)


@dataclass(frozen=True)
class DispatchProblem:
    """A sparse mixed-integer linear maximization problem for one window.

    The local HiGHS adapter uses ``presolve`` to control model preprocessing.
    """

    variables: tuple[DispatchVariable, ...]
    constraints: tuple[DispatchConstraint, ...] = ()
    presolve: bool = True

    def __post_init__(self) -> None:
        """Snapshot and check the variable and constraint collections."""
        if not isinstance(self.presolve, bool):
            raise ValueError("Dispatch presolve flag must be boolean")
        variables = tuple(self.variables)
        constraints = tuple(self.constraints)
        if not variables or any(not isinstance(v, DispatchVariable) for v in variables):
            raise ValueError("A dispatch problem requires DispatchVariable entries")
        for row in constraints:
            if not isinstance(row, DispatchConstraint):
                raise ValueError("A dispatch constraint must be a DispatchConstraint")
            if any(index >= len(variables) for index, _ in row.terms):
                raise ValueError("Dispatch constraint refers to an unknown variable")
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "constraints", constraints)

    def _check_solution(self, values: tuple[float, ...]) -> tuple[float, ...]:
        if len(values) != len(self.variables):
            raise ValueError("wrong number of decision variables")
        tolerance = _FEASIBILITY_TOLERANCE
        for value, variable in zip(values, self.variables, strict=True):
            if not variable.lower - tolerance <= value <= variable.upper + tolerance:
                raise ValueError("decision vector violates variable bounds")
            if variable.integer and abs(value - round(value)) > tolerance:
                raise ValueError("decision vector violates integrality")
        rounded = tuple(
            float(round(value)) if variable.integer else value
            for value, variable in zip(values, self.variables, strict=True)
        )
        self._check_rows(values)
        if rounded != values:
            for value, variable in zip(rounded, self.variables, strict=True):
                if (
                    not variable.lower - tolerance
                    <= value
                    <= variable.upper + tolerance
                ):
                    raise ValueError("Rounded decision vector violates variable bounds")
            self._check_rows(rounded)
        return rounded

    def _check_rows(self, values: tuple[float, ...]) -> None:
        tolerance = _FEASIBILITY_TOLERANCE
        for row in self.constraints:
            activity = fsum(value * values[index] for index, value in row.terms)
            if not isfinite(activity) or not (
                row.lower - tolerance <= activity <= row.upper + tolerance
            ):
                raise ValueError("decision vector violates constraint bounds")


@dataclass(frozen=True)
class DispatchSolve:
    """Backend outcome; only an optimal solve may supply values for application."""

    termination: DispatchTermination
    message: str
    values: tuple[float, ...] | None = None
    status_code: int | None = None

    def __post_init__(self) -> None:
        """Validate the backend outcome and snapshot any decision vector."""
        if self.termination not in _TERMINATIONS:
            raise ValueError("Unknown dispatch termination")
        if self.termination == "optimal":
            if self.values is None:
                raise ValueError("An optimal dispatch solve requires a decision vector")
            object.__setattr__(self, "values", tuple(map(_number, self.values)))
        else:
            object.__setattr__(self, "values", None)


DispatchSolver = Callable[[DispatchProblem], DispatchSolve]


class DispatchModel(Protocol[_State, _Action_co]):
    """Supply asset physics and decode executable actions and resulting state."""

    def formulate(self, window: DispatchWindow, state: _State) -> DispatchProblem:
        """Build the window's problem from the given beginning state."""
        ...

    def apply(
        self,
        interval: DispatchInterval,
        state: _State,
        values: tuple[float, ...],
        position: int,
    ) -> tuple[_Action_co, _State]:
        """Decode the action at the window position and return the carried state."""
        ...


@dataclass(frozen=True)
class DispatchStep(Generic[_State, _Action]):
    """One committed interval action and the state carried after it."""

    interval: DispatchInterval
    action: _Action
    end_state: _State


@dataclass(frozen=True)
class DispatchAttempt:
    """Outcome of the solve beginning at one delivery interval."""

    start: datetime
    periods: int
    termination: DispatchTermination
    message: str
    status_code: int | None


@dataclass(frozen=True)
class DispatchResult(Generic[_State, _Action]):
    """Committed prefix with individual solver outcomes and an explicit mode."""

    mode: Literal["rolling", "perfect_foresight"]
    steps: tuple[DispatchStep[_State, _Action], ...]
    attempts: tuple[DispatchAttempt, ...]

    @property
    def termination(self) -> DispatchTermination:
        """Return the final solve's termination."""
        return self.attempts[-1].termination


def solve_highs(
    problem: DispatchProblem,
    *,
    time_limit: float | None = None,
    node_limit: int | None = None,
) -> DispatchSolve:
    """Maximize with the optional SciPy HiGHS backend.

    Limits apply to each solve. A non-optimal incumbent is discarded.
    """
    from ._dispatch_highs import solve

    return solve(problem, time_limit, node_limit)


def _timeline(intervals: Sequence[DispatchInterval]) -> tuple[DispatchInterval, ...]:
    periods = tuple(intervals)
    if not periods or any(not isinstance(row, DispatchInterval) for row in periods):
        raise ValueError("Dispatch requires a non-empty timeline of DispatchInterval")
    for previous, current in zip(periods, periods[1:], strict=False):
        if current.start < previous.end or current.decision_at <= previous.decision_at:
            raise ValueError("Delivery may not overlap and decisions must increase")
    return periods


class _ForecastBook:
    def __init__(self, forecasts: Sequence[DispatchForecast]) -> None:
        self.rows: dict[datetime, list[DispatchForecast]] = {}
        seen: set[tuple[datetime, datetime]] = set()
        for row in forecasts:
            if not isinstance(row, DispatchForecast):
                raise ValueError("Expected DispatchForecast entries")
            key = (row.delivery_start, row.published_at)
            if key in seen:
                raise ValueError(f"Duplicate dispatch forecast for {key}")
            seen.add(key)
            self.rows.setdefault(row.delivery_start, []).append(row)
        for versions in self.rows.values():
            versions.sort(key=lambda row: row.published_at)

    def as_of(self, start: datetime, cutoff: datetime) -> Mapping[str, float]:
        rows = self.rows.get(start, [])
        count = bisect_right(rows, cutoff, key=lambda row: row.published_at)
        if not count:
            raise ValueError(f"No dispatch forecast for {start} published by {cutoff}")
        return rows[count - 1].values


def _solve_window(
    problem: DispatchProblem, solver: DispatchSolver, window: DispatchWindow
) -> tuple[DispatchAttempt, tuple[float, ...] | None]:
    outcome = solver(problem)
    if not isinstance(outcome, DispatchSolve):
        raise TypeError("Dispatch solver must return a DispatchSolve")
    if outcome.values is not None:
        try:
            values = problem._check_solution(outcome.values)
            if values != outcome.values:
                outcome = replace(outcome, values=values)
        except (ValueError, OverflowError) as exc:
            outcome = replace(
                outcome, termination="solver_error", message=str(exc), values=None
            )
    return (
        DispatchAttempt(
            window.intervals[0].start,
            len(window.intervals),
            outcome.termination,
            outcome.message,
            outcome.status_code,
        ),
        outcome.values,
    )


def optimise_dispatch(
    intervals: Sequence[DispatchInterval],
    forecasts: Sequence[DispatchForecast],
    *,
    horizon: int,
    initial_state: _State,
    model: DispatchModel[_State, _Action],
    solver: DispatchSolver = solve_highs,
) -> DispatchResult[_State, _Action]:
    """Replan each interval and commit only the first action from each solve.

    The horizon counts delivery intervals including the one being decided. All
    rows in a window use its first decision's publication cutoff, inclusively.
    The asset model carries the state from the action it commits. A failed solve
    returns the committed prefix and stops.
    """
    periods = _timeline(intervals)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Dispatch horizon must be a positive integer")
    book = _ForecastBook(forecasts)
    steps: list[DispatchStep[_State, _Action]] = []
    attempts = []
    state = initial_state
    for index, interval in enumerate(periods):
        stop = min(index + horizon, len(periods))
        delivery = periods[index:stop]
        market = tuple(book.as_of(row.start, interval.decision_at) for row in delivery)
        window = DispatchWindow(delivery, market, stop == len(periods))
        attempt, values = _solve_window(model.formulate(window, state), solver, window)
        attempts.append(attempt)
        if values is None:
            break
        action, state = model.apply(interval, state, values, 0)
        steps.append(DispatchStep(interval, action, state))
    return DispatchResult("rolling", tuple(steps), tuple(attempts))


def perfect_foresight_dispatch(
    intervals: Sequence[DispatchInterval],
    realised: Mapping[datetime, Mapping[str, float]],
    *,
    initial_state: _State,
    model: DispatchModel[_State, _Action],
    solver: DispatchSolver = solve_highs,
) -> DispatchResult[_State, _Action]:
    """Run a separately labelled retrospective benchmark on the full timeline.

    Realised market inputs have no publication cutoff in this benchmark.
    """
    periods = _timeline(intervals)
    outturn = {_utc(start): _market_values(row) for start, row in realised.items()}
    if len(outturn) != len(realised) or set(outturn) != {
        interval.start for interval in periods
    }:
        raise ValueError(
            "Perfect foresight requires exactly one market row per interval"
        )
    window = DispatchWindow(periods, tuple(outturn[row.start] for row in periods), True)
    state = initial_state
    attempt, values = _solve_window(model.formulate(window, state), solver, window)
    steps: list[DispatchStep[_State, _Action]] = []
    if values is not None:
        for position, interval in enumerate(periods):
            action, state = model.apply(interval, state, values, position)
            steps.append(DispatchStep(interval, action, state))
    return DispatchResult("perfect_foresight", tuple(steps), (attempt,))
