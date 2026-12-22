"""Size a single fixed-rate facility from annual cash available for debt service."""

from collections.abc import Callable, Iterable, Mapping, Set
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import islice
from typing import Literal

from .fx import _finite

_Status = Literal["converged", "infeasible", "non_converged"]
_Constraint = Literal["target_dscr", "minimum_dscr", "cash_interest", "gearing"]


@dataclass(frozen=True, slots=True)
class DebtSizingAdjustment:
    """Signed changes to base CFADS from eligible tax and reserve cash movements."""

    tax_cash: float = 0.0
    reserve_cash: float = 0.0


@dataclass(frozen=True, slots=True)
class DebtSizingPeriod:
    """Service capacity and contractual service for one end-of-year payment."""

    year: int
    base_cfads: float
    adjustment: DebtSizingAdjustment
    cfads: float
    service_limit: float
    discount_factor: float
    opening_capacity: float
    opening_debt: float
    interest: float
    principal: float
    service: float
    closing_debt: float
    dscr: float | None


@dataclass(frozen=True, slots=True)
class DebtSizingResult:
    """Debt capacity, active initial-debt limits and the last trial's audit."""

    status: _Status
    candidate_debt: float
    unconstrained_pv: float
    cash_interest_capacity: float
    gearing_limit: float
    effective_dscr: float
    limiting_constraints: tuple[_Constraint, ...]
    periods: tuple[DebtSizingPeriod, ...]
    iterations: int
    feedback_residuals: tuple[DebtSizingAdjustment, ...] = ()
    max_feedback_residual: float = 0.0

    @property
    def converged(self) -> bool:
        """Return whether cash feedback settled, including at zero capacity."""
        return self.status != "non_converged"

    @property
    def debt(self) -> float | None:
        """Return a positive funded amount only for a successful sizing."""
        return self.candidate_debt if self.status == "converged" else None


@dataclass(frozen=True, slots=True)
class _Terms:
    rate: Fraction
    target_dscr: Fraction
    minimum_dscr: Fraction
    gearing_limit: Fraction

    @property
    def dscr(self) -> Fraction:
        return max(self.target_dscr, self.minimum_dscr)


def _fraction(value: float, label: str) -> Fraction:
    return Fraction(str(_finite(value, label)))


def _reported(value: Fraction) -> float:
    try:
        amount = float(value)
    except OverflowError as exc:
        raise ValueError("Debt sizing output exceeds finite numeric range.") from exc
    if value and not amount:
        raise ValueError("Debt sizing output is below finite numeric precision.")
    return amount


def _terms(
    annual_rate: float,
    target_dscr: float,
    minimum_dscr: float,
    eligible_cost: float,
    gearing_cap: float,
) -> _Terms:
    rate = _fraction(annual_rate, "Annual rate")
    target = _fraction(target_dscr, "Target DSCR")
    minimum = _fraction(minimum_dscr, "Minimum DSCR")
    cost = _fraction(eligible_cost, "Eligible cost")
    gearing = _fraction(gearing_cap, "Gearing cap")
    if rate < 0 or cost < 0:
        raise ValueError("Annual rate and eligible cost must be nonnegative.")
    if target < 1 or minimum < 1:
        raise ValueError("Target and minimum DSCR must be at least one.")
    if not 0 <= gearing <= 1:
        raise ValueError("Gearing cap must be between zero and one.")
    return _Terms(rate, target, minimum, cost * gearing)


def _backward_capacity(
    service_limits: tuple[Fraction, ...], rate: Fraction
) -> tuple[list[Fraction], list[Fraction]]:
    # Terminal capacity is zero. Each earlier balance must be serviceable
    # this year and leave a balance that the remaining periods can repay.
    present_values = [Fraction()] * (len(service_limits) + 1)
    capacities = present_values.copy()
    for index in range(len(service_limits) - 1, -1, -1):
        service = service_limits[index]
        present_values[index] = (service + present_values[index + 1]) / (1 + rate)
        capacity = (service + capacities[index + 1]) / (1 + rate)
        capacities[index] = min(capacity, service / rate) if rate else capacity
    return present_values, capacities


def _binding(
    terms: _Terms,
    debt: Fraction,
    pv: Fraction,
    capacity: Fraction,
    interest_at_limit: bool,
) -> tuple[_Constraint, ...]:
    active: list[_Constraint] = []
    if debt == pv:
        if terms.target_dscr == terms.dscr:
            active.append("target_dscr")
        if terms.minimum_dscr == terms.dscr:
            active.append("minimum_dscr")
    if debt == capacity and (capacity < pv or interest_at_limit):
        active.append("cash_interest")
    if debt == terms.gearing_limit:
        active.append("gearing")
    return tuple(active)


@dataclass(frozen=True, slots=True)
class _Cash:
    base: Fraction
    tax: Fraction = Fraction()
    reserve: Fraction = Fraction()

    @property
    def cfads(self) -> Fraction:
        return self.base + self.tax + self.reserve


def _trial(cash: tuple[_Cash, ...], terms: _Terms, iteration: int) -> DebtSizingResult:
    service_limits = tuple(max(Fraction(), row.cfads / terms.dscr) for row in cash)
    pvs, capacities = _backward_capacity(service_limits, terms.rate)
    debt = opening = min(capacities[0], terms.gearing_limit)
    discount = Fraction(1)
    periods = []
    interest_at_limit = False
    for index, (row, limit) in enumerate(zip(cash, service_limits, strict=True)):
        interest = opening * terms.rate
        interest_at_limit |= 0 < interest == limit
        # Follow proportional service where feasible. Clip the resulting
        # closing balance to the interval that meets this and later limits.
        proportional = opening * pvs[index + 1] / pvs[index] if pvs[index] else opening
        closing = max(
            opening + interest - limit,
            min(proportional, opening, capacities[index + 1]),
        )
        principal = opening - closing
        service = principal + interest
        discount /= 1 + terms.rate
        periods.append(
            DebtSizingPeriod(
                year=index + 1,
                base_cfads=_reported(row.base),
                adjustment=DebtSizingAdjustment(
                    _reported(row.tax), _reported(row.reserve)
                ),
                cfads=_reported(row.cfads),
                service_limit=_reported(limit),
                discount_factor=_reported(discount),
                opening_capacity=_reported(capacities[index]),
                opening_debt=_reported(opening),
                interest=_reported(interest),
                principal=_reported(principal),
                service=_reported(service),
                closing_debt=_reported(closing),
                dscr=_reported(row.cfads / service) if service else None,
            )
        )
        opening = closing
    return DebtSizingResult(
        status="converged" if debt else "infeasible",
        candidate_debt=_reported(debt),
        unconstrained_pv=_reported(pvs[0]),
        cash_interest_capacity=_reported(capacities[0]),
        gearing_limit=_reported(terms.gearing_limit),
        effective_dscr=_reported(terms.dscr),
        limiting_constraints=_binding(
            terms, debt, pvs[0], capacities[0], interest_at_limit
        ),
        periods=tuple(periods),
        iterations=iteration,
    )


def _positive_integer(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer.")


def _cash_path(cfads: Iterable[float], tenor: int) -> tuple[_Cash, ...]:
    if isinstance(cfads, (Mapping, Set, str, bytes)):
        raise ValueError("CFADS must be ordered by loan year.")
    cash = tuple(_Cash(_fraction(x, "CFADS")) for x in islice(cfads, tenor))
    if len(cash) != tenor:
        raise ValueError("Provide CFADS for every year of the tenor.")
    return cash


def _apply_feedback(
    cash: tuple[_Cash, ...], feedback: Iterable[DebtSizingAdjustment]
) -> tuple[tuple[_Cash, ...], tuple[tuple[Fraction, Fraction], ...]]:
    if isinstance(feedback, (Mapping, Set, str, bytes)):
        raise ValueError("Feedback must be ordered by loan year.")
    adjustments = tuple(islice(feedback, len(cash) + 1))
    if len(adjustments) != len(cash) or any(
        not isinstance(row, DebtSizingAdjustment) for row in adjustments
    ):
        raise ValueError("Provide one DebtSizingAdjustment for every loan year.")
    revised = tuple(
        _Cash(
            row.base,
            _fraction(adjustment.tax_cash, "Tax cash adjustment"),
            _fraction(adjustment.reserve_cash, "Reserve cash adjustment"),
        )
        for row, adjustment in zip(cash, adjustments, strict=True)
    )
    residuals = tuple(
        (after.tax - before.tax, after.reserve - before.reserve)
        for before, after in zip(cash, revised, strict=True)
    )
    return revised, residuals


def size_debt(
    cfads: Iterable[float],
    *,
    annual_rate: float,
    target_dscr: float,
    minimum_dscr: float,
    eligible_cost: float,
    gearing_cap: float,
    tenor: int,
    feedback: Callable[[tuple[DebtSizingPeriod, ...]], Iterable[DebtSizingAdjustment]]
    | None = None,
    max_iterations: int = 50,
    tolerance: float = 1e-8,
) -> DebtSizingResult:
    """Size one fully amortising fixed-rate facility at the start of year one.

    Provide signed annual CFADS and eligible cost in the same currency and
    units. The first ``tenor`` cash amounts are used in order. Debt service
    is at each year end. The annual rate and gearing cap are decimal ratios.
    The higher of target and minimum DSCR sets the period service limit.

    Optional feedback returns one signed tax and reserve cash adjustment
    per year relative to base CFADS, evaluated from the current trial.
    Iteration starts at zero adjustments and stops when every component's
    absolute residual is within tolerance (in cash units) or the iteration
    budget is exhausted. The final audit reflects the applied adjustments
    and reports the remaining signed residuals from the feedback function.
    """
    _positive_integer(tenor, "Tenor")
    _positive_integer(max_iterations, "Maximum iterations")
    threshold = _fraction(tolerance, "Feedback tolerance")
    if threshold < 0:
        raise ValueError("Feedback tolerance must be nonnegative.")
    terms = _terms(annual_rate, target_dscr, minimum_dscr, eligible_cost, gearing_cap)
    cash = _cash_path(cfads, tenor)
    for iteration in range(1, max_iterations + 1):
        result = _trial(cash, terms, iteration)
        if feedback is None:
            return result
        cash, residuals = _apply_feedback(cash, feedback(result.periods))
        largest = max(abs(value) for pair in residuals for value in pair)
        if largest <= threshold or iteration == max_iterations:
            return replace(
                result,
                status=result.status if largest <= threshold else "non_converged",
                feedback_residuals=tuple(
                    DebtSizingAdjustment(_reported(tax), _reported(reserve))
                    for tax, reserve in residuals
                ),
                max_feedback_residual=_reported(largest),
            )
    raise AssertionError("Positive iteration budget did not produce a trial.")
