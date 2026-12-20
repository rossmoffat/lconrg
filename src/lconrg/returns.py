"""Pre-tax project return measures for periodic or dated net cash flows."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from math import exp, expm1, fsum, isfinite, log, log1p, ulp
from typing import Literal, TypeGuard

from .dated import act_365f
from .fx import _finite

CashTime = int | date
Schedule = Mapping[int, float] | Mapping[date, float]
_IRRStatus = Literal["unique", "multiple", "no_root", "all_rates", "indeterminate"]
# The residual is measured relative to the sum of absolute discounted cash.
_STATIONARY_TOLERANCE = 1e-13
_MAX_SIGN_CHANGES = 32
_MAX_OBSERVATIONS = 1000


@dataclass(frozen=True, slots=True)
class IRRResult:
    """Rates supported by the root calculation, with a diagnostic status.

    Attributes
    ----------
    status : str
        ``unique`` for one resolved rate, ``multiple`` for several resolved
        rates, ``no_root`` when no rate solves zero NPV, or ``all_rates``
        when all cash amounts are zero. ``indeterminate`` means the
        calculation could not reliably resolve all roots.
    roots : tuple of float
        Resolved effective annual fractions above -1, in ascending order.
        An indeterminate result may list some crossings, so even a single
        entry does not establish uniqueness. Use ``rate`` for a unique IRR.
    """

    status: _IRRStatus
    roots: tuple[float, ...] = ()

    @property
    def rate(self) -> float | None:
        """Return the effective annual rate when it is uniquely resolved."""
        return self.roots[0] if self.status == "unique" else None


@dataclass(frozen=True, slots=True)
class ProjectReturns:
    """Present value, IRR diagnostics and first cash recoveries.

    Attributes
    ----------
    npv : float
        Present value of all signed cash at the valuation year or date,
        in the currency and price basis of the input.
    irr : IRRResult
        Effective annual rate diagnostics from the amount and timing of
        the cash flows. The supplied hurdle is used for the NPV and
        discounted payback calculations.
    simple_payback : int, datetime.date or None
        First supplied year or date when cumulative undiscounted cash
        recovers to zero or above after an earlier deficit.
    discounted_payback : int, datetime.date or None
        First supplied year or date when cumulative cash, discounted to
        the specified valuation, recovers after a deficit.
    levelised_margin : float or None
        NPV divided by discounted net MWh, in input currency per net MWh.
        None when generation is omitted or has zero discounted volume.

    Notes
    -----
    Both paybacks report observations without interpolation. None means
    no prior deficit or no recovery within the supplied cash schedule.
    A later deficit does not change the first reported recovery.
    """

    npv: float
    irr: IRRResult
    simple_payback: CashTime | None
    discounted_payback: CashTime | None
    levelised_margin: float | None


# Terms are (elapsed time, log absolute coefficient, sign).
_Term = tuple[float, float, int]


def _years(start: CashTime, end: CashTime) -> float:
    if isinstance(start, date) and isinstance(end, date):
        return act_365f(start, end)
    if isinstance(start, int) and isinstance(end, int):
        return float(end - start)
    raise ValueError("Use either calendar years or dates throughout.")


def _valid_time(value: object) -> TypeGuard[CashTime]:
    return type(value) is date or (type(value) is int and 1 <= value <= 9999)


def _schedule(values: Schedule, origin: CashTime, label: str) -> dict[CashTime, float]:
    clean = {}
    for when, value in values.items():
        if not _valid_time(when) or type(when) is not type(origin):
            raise ValueError(f"{label} must use the same year or date convention.")
        clean[when] = _finite(value, label)
    return clean


def _weight(value: float, exponent: float) -> float:
    if not value:
        return 0.0
    amount = value * exp(exponent)
    if not isfinite(amount) or amount == 0:
        raise ValueError("Discounted amounts exceed the supported numeric range.")
    return amount


def _first_recovery(
    times: list[CashTime], flows: list[float], *, tolerance: float = 0.0
) -> CashTime | None:
    had_deficit = False
    roundoff = 0.0
    for index, (when, flow) in enumerate(zip(times, flows, strict=True)):
        roundoff += tolerance * abs(flow)
        balance = fsum(flows[: index + 1])
        if had_deficit and balance >= -roundoff:
            return when
        had_deficit |= balance < -roundoff
    return None


def _residual(terms: list[_Term], point: float) -> float:
    # Remove a common exponential before evaluating, then divide by total
    # absolute weight. Neither extreme rates nor large cash units can overflow.
    origin = terms[0 if point >= 0 else -1][0]
    powers = [magnitude - (when - origin) * point for when, magnitude, _ in terms]
    peak = max(powers)
    weights = [exp(power - peak) for power in powers]
    return fsum(
        weight * term[2] for weight, term in zip(weights, terms, strict=True)
    ) / fsum(weights)


def _limits(terms: list[_Term]) -> tuple[float, float]:
    # Outside these bounds the extreme term outweighs all other terms combined.
    count = log(len(terms))
    first, first_magnitude, _ = terms[0]
    last, last_magnitude, _ = terms[-1]
    lower = min(
        (last_magnitude - magnitude - count) / (last - when)
        for when, magnitude, _ in terms[:-1]
    )
    upper = max(
        (magnitude - first_magnitude + count) / (when - first)
        for when, magnitude, _ in terms[1:]
    )
    return min(-1.0, lower), max(1.0, upper)


def _crossing(terms: list[_Term], left: float, right: float, sign: float) -> float:
    for _ in range(128):
        middle = left + (right - left) / 2
        if middle == left or middle == right:
            break
        value = _residual(terms, middle)
        if value == 0:
            return middle
        if (value > 0) == (sign > 0):
            left = middle
        else:
            right = middle
    return left + (right - left) / 2


def _roots(terms: list[_Term]) -> tuple[list[float], bool]:
    changes = [
        right[0]
        for left, right in zip(terms[:-1], terms[1:], strict=True)
        if left[2] != right[2]
    ]
    if not changes:
        return [], False

    lower, upper = _limits(terms)
    if len(changes) == 1:
        # The generalized rule of signs bounds this series by one real root
        # in log-rate space. Its two tails have opposite signs.
        return [_crossing(terms, lower, upper, terms[-1][2])], False

    # Multiplying by exp(anchor * point) preserves roots. Choosing an anchor
    # at a sign change reduces the derivative's sign changes by at least one.
    anchor = changes[0]
    derivative = [
        (when, magnitude + log(abs(anchor - when)), sign if when < anchor else -sign)
        for when, magnitude, sign in terms
        if when != anchor
    ]
    stationary, uncertain = _roots(derivative)
    interior = [point for point in stationary if lower < point < upper]
    points = [lower, *interior, upper]
    values = [
        float(terms[-1][2]),
        *(_residual(terms, p) for p in interior),
        float(terms[0][2]),
    ]
    roots = []
    for i, (left, right) in enumerate(zip(points[:-1], points[1:], strict=True)):
        before, after = values[i], values[i + 1]
        if min(abs(before), abs(after)) <= _STATIONARY_TOLERANCE:
            # A near-zero extremum may be a tangent or two unresolved roots.
            uncertain = True
        elif (before > 0) != (after > 0):
            roots.append(_crossing(terms, left, right, before))
    return roots, uncertain


def _irr(times: list[CashTime], flows: list[float]) -> IRRResult:
    if not any(flows):
        return IRRResult("all_rates")
    # Use exact day offsets inside the dated root solver. Annualise only the
    # final log rate, so differences between distant payment days stay exact.
    dated = isinstance(times[0], date)
    positions = [when.toordinal() if isinstance(when, date) else when for when in times]
    origin = next(
        position for position, flow in zip(positions, flows, strict=True) if flow
    )
    terms = [
        (float(position - origin), log(abs(amount)), 1 if amount > 0 else -1)
        for position, amount in zip(positions, flows, strict=True)
        if amount
    ]
    changes = sum(
        left[2] != right[2] for left, right in zip(terms[:-1], terms[1:], strict=True)
    )
    if changes > _MAX_SIGN_CHANGES:
        return IRRResult("indeterminate")

    logs, uncertain = _roots(terms)
    scale = 365 if dated else 1
    rates = []
    for point in logs:
        try:
            rate = expm1(scale * point)
        except OverflowError:
            uncertain = True
            continue
        if (
            rate <= -1
            or not isfinite(rate)
            or rate in rates
            or abs(_residual(terms, log1p(rate) / scale)) > _STATIONARY_TOLERANCE
        ):
            uncertain = True
        else:
            rates.append(rate)
    if uncertain:
        return IRRResult("indeterminate", tuple(rates))
    if not rates:
        return IRRResult("no_root")
    return IRRResult("unique" if len(rates) == 1 else "multiple", tuple(rates))


def calculate_returns(
    cash_flows: Schedule,
    *,
    discount_rate: float,
    valuation: CashTime | None = None,
    net_generation: Schedule | None = None,
) -> ProjectReturns:
    """Report project returns from signed net cash in one currency and price basis.

    Use integer years for periodic compounding or exact dates for
    ACT/365F, actual days divided by 365. Aggregate payments sharing a
    year or date before passing the schedule. Gaps keep their elapsed
    time and contribute no cash. Use one real price base with a real
    hurdle, or payment-period money with a nominal hurdle.

    Parameters
    ----------
    cash_flows : mapping
        Signed net cash by integer calendar year (1 to 9999) or exact
        ``datetime.date`` without a time of day. Supply 1 to 1,000
        observations using one timing convention.
    discount_rate : float
        Effective annual hurdle as a finite fraction greater than -1.
    valuation : int, datetime.date or None, optional
        Year or date to which cash and generation are discounted. Uses
        the same timing convention as cash and defaults to the earliest
        observation, regardless of input order.
    net_generation : mapping or None, optional
        Nonnegative net MWh at the cash observations. Include a zero
        cash entry for a generation-only observation. Missing generation
        entries contribute zero. Defaults to None.

    Returns
    -------
    ProjectReturns
        NPV, diagnostic IRR, first simple and discounted paybacks, and
        levelised margin when discounted output is positive.

    Raises
    ------
    ValueError
        If the input timing, amounts or rate are invalid, or the result
        exceeds the supported numeric range.
    """
    if not cash_flows or len(cash_flows) > _MAX_OBSERVATIONS:
        raise ValueError(
            f"Specify between 1 and {_MAX_OBSERVATIONS} cash observations."
        )
    first_key = next(iter(cash_flows))
    origin = first_key if valuation is None else valuation
    if not _valid_time(origin):
        raise ValueError("Use calendar years 1 to 9999 or exact dates for timing.")
    rate = _finite(discount_rate, "Discount rate")
    if rate <= -1:
        raise ValueError("Discount rate must be greater than -100%.")

    cash = _schedule(cash_flows, origin, "Cash flows")
    generation = _schedule(net_generation or {}, origin, "Net generation")
    if generation.keys() - cash.keys() or any(v < 0 for v in generation.values()):
        raise ValueError(
            "Net generation must be nonnegative and match cash observations."
        )
    times = sorted(
        cash, key=lambda when: when.toordinal() if isinstance(when, date) else when
    )
    if valuation is None:
        origin = times[0]
    flows = [cash[when] for when in times]
    exponents = [-_years(origin, when) * log1p(rate) for when in times]
    try:
        discounted = [
            _weight(cash[t], p) for t, p in zip(times, exponents, strict=True)
        ]
        output = fsum(
            _weight(generation.get(t, 0.0), p)
            for t, p in zip(times, exponents, strict=True)
        )
        npv = fsum(discounted)
        margin = npv / output if output else None
        if margin is not None and not isfinite(margin):
            raise ValueError("Levelised margin exceeds the supported numeric range.")
        simple = _first_recovery(times, flows)
        discounted_payback = _first_recovery(times, discounted, tolerance=8 * ulp(1.0))
    except OverflowError as exc:
        raise ValueError("Amounts exceed the supported numeric range.") from exc
    return ProjectReturns(npv, _irr(times, flows), simple, discounted_payback, margin)
