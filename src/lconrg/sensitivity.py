"""One-way and two-way sensitivity of annual project NPV."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import isfinite
from typing import Literal, TypeAlias, get_args

from ._ledger import _dated_values
from .dcf import DCFProject, calculate_dcf
from .fx import _finite

Schedule: TypeAlias = Literal[
    "revenue",
    "operating_costs",
    "capex",
    "major_maintenance",
    "decommissioning",
    "residual_value",
]


@dataclass(frozen=True, slots=True)
class DCFSensitivityAxis:
    """One annual cash-flow schedule and the factors to test on it.

    Attributes
    ----------
    schedule : str
        One of ``revenue``, ``operating_costs``, ``capex``,
        ``major_maintenance``, ``decommissioning`` or ``residual_value``.
    factors : sequence of float
        Nonempty sequence of finite, nonnegative schedule multipliers.
        A factor of 1.1 applies 110% of every scheduled amount. Zero
        keeps the schedule's years and sets its amounts to zero.
    """

    schedule: Schedule
    factors: Sequence[float]


@dataclass(frozen=True, slots=True)
class DCFSensitivityPoint:
    """Factors and the annual DCF result they produce.

    Attributes
    ----------
    factors : tuple of float
        Applied factors in argument order. A switching value has one factor.
    npv : float
        Resulting NPV in major units of the project currency, using
        the project's price basis, discount rate and valuation year.
    """

    factors: tuple[float, ...]
    npv: float


def _schedule(project: DCFProject, name: Schedule) -> dict[int, float]:
    if name not in get_args(Schedule):
        raise ValueError(f"Unknown DCF sensitivity schedule: {name!r}.")
    return _dated_values(getattr(project, name), name)


def _factor(value: float) -> float:
    value = _finite(value, "Sensitivity factor")
    if value < 0:
        raise ValueError("Sensitivity factors must be nonnegative.")
    return value


def _scaled(schedule: dict[int, float], factor: float) -> dict[int, float]:
    amounts = {}
    for year, amount in schedule.items():
        scaled = amount * factor
        if not isfinite(scaled) or (scaled == 0 and amount != 0 and factor != 0):
            raise ValueError(
                f"The scaled cash flow for {year} is outside numeric range."
            )
        amounts[year] = scaled
    return amounts


def _evaluate(project: DCFProject, changes: dict[Schedule, dict[int, float]]) -> float:
    # Mypy treats dynamic kwargs as potentially updating every dataclass field.
    # Schedule keys can only name the cash-flow fields.
    changed = replace(project, **changes)  # type: ignore[arg-type]
    return calculate_dcf(changed).npv


def calculate_dcf_sensitivity(
    project: DCFProject,
    first: DCFSensitivityAxis,
    second: DCFSensitivityAxis | None = None,
) -> tuple[DCFSensitivityPoint, ...]:
    """Evaluate one schedule or a Cartesian grid of two distinct schedules.

    Each point starts from the same project. The annual timing, discount
    assumptions and schedules outside the selected axes stay fixed.

    Parameters
    ----------
    project : DCFProject
        Base annual DCF schedules and valuation settings.
    first : DCFSensitivityAxis
        First schedule and its factors. This is the outer axis of a grid.
    second : DCFSensitivityAxis or None, optional
        A distinct second schedule for a two-way grid. Omit for one-way.

    Returns
    -------
    tuple of DCFSensitivityPoint
        One point per factor or factor pair in supplied order. In a
        two-way sweep the second factor varies fastest.

    Raises
    ------
    ValueError
        If the base DCF, axes or factors are invalid, or a scaled cash
        flow or resulting valuation exceeds the supported numeric range.
    """
    axes = (first,) if second is None else (first, second)
    if second is not None and second.schedule == first.schedule:
        raise ValueError("Sensitivity axes must use distinct schedules.")
    schedules = [_schedule(project, axis.schedule) for axis in axes]
    factors = [tuple(_factor(value) for value in axis.factors) for axis in axes]
    if any(not values for values in factors):
        raise ValueError("Each sensitivity axis must include at least one factor.")
    calculate_dcf(project)
    points = []
    for point in product(*factors):
        changes = {
            axis.schedule: _scaled(schedule, factor)
            for axis, schedule, factor in zip(axes, schedules, point, strict=True)
        }
        points.append(DCFSensitivityPoint(point, _evaluate(project, changes)))
    return tuple(points)


def calculate_dcf_switching_value(
    project: DCFProject,
    schedule: Schedule,
    *,
    lower_factor: float,
    upper_factor: float,
    npv_tolerance: float = 1e-8,
) -> DCFSensitivityPoint:
    """Find a scale factor that gives zero NPV within an explicit bracket.

    With the rest of the project fixed, scaling one cash schedule changes
    NPV by a constant amount per unit of factor. This result is a schedule
    multiplier. Keep its baseline cash schedule with the result.

    Parameters
    ----------
    project : DCFProject
        Base annual DCF schedules and valuation settings.
    schedule : str
        One cash schedule, using the names accepted by DCFSensitivityAxis.
    lower_factor : float
        Finite nonnegative inclusive lower bound.
    upper_factor : float
        Finite inclusive upper bound greater than the lower bound.
    npv_tolerance : float, optional
        Positive finite absolute NPV tolerance in project currency major
        units. Defaults to 1e-8.

    Returns
    -------
    DCFSensitivityPoint
        One factor and the remaining NPV within the requested tolerance.
        An endpoint can satisfy the tolerance.

    Raises
    ------
    ValueError
        If inputs are invalid, endpoints have indistinguishable NPVs,
        neither endpoint meets tolerance and the bounds miss a crossing,
        or no representable factor meets the tolerance.
    """
    amounts = _schedule(project, schedule)
    lower, upper = _factor(lower_factor), _factor(upper_factor)
    tolerance = _finite(npv_tolerance, "NPV tolerance")
    if lower >= upper or tolerance <= 0:
        raise ValueError(
            "Supply increasing factor bounds and a positive NPV tolerance."
        )
    calculate_dcf(project)

    def evaluate(factor: float) -> float:
        return _evaluate(project, {schedule: _scaled(amounts, factor)})

    return _bracketed_switch(evaluate, lower, upper, tolerance)


def _bracketed_switch(
    evaluate: Callable[[float], float], lower: float, upper: float, tolerance: float
) -> DCFSensitivityPoint:
    low_npv, high_npv = evaluate(lower), evaluate(upper)
    if low_npv == high_npv:
        raise ValueError("The endpoints do not identify a unique NPV crossing.")
    endpoint = min(((lower, low_npv), (upper, high_npv)), key=lambda pair: abs(pair[1]))
    factor, residual = endpoint
    if abs(residual) <= tolerance:
        return DCFSensitivityPoint((factor,), residual)
    if (low_npv < 0) == (high_npv < 0):
        raise ValueError("The factor bounds do not bracket a zero-NPV crossing.")

    while True:
        middle = lower + (upper - lower) / 2
        if middle in (lower, upper):
            raise ValueError("No representable factor met the NPV tolerance.")
        npv = evaluate(middle)
        if abs(npv) <= tolerance:
            return DCFSensitivityPoint((middle,), npv)
        if (npv < 0) == (low_npv < 0):
            lower = middle
        else:
            upper = middle
