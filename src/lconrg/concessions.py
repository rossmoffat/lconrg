"""Settle availability and throughput concessions on dated service periods."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from ._settlement import _payment_date, _total
from .dated import _finite, _require_date, monthly_periods
from .fx import _require_currency

_Component = Literal[
    "capacity_payment",
    "availability_deduction",
    "tariff",
    "take_or_pay",
    "delivery_penalty",
]


@dataclass(frozen=True, slots=True)
class ConcessionTerms:
    """Identify one concession, its terms source, nominal currency and unit labels."""

    contract_id: str
    source: str
    currency: str
    capacity_unit: str
    volume_unit: str


@dataclass(frozen=True, slots=True)
class ConcessionPeriod:
    """Supply service quantities, nominal rates and local dates for one period.

    The window includes start_date and excludes end_date. Capacity rates apply
    once per unit of capacity for this period. Minimum relief is a separately
    resolved contract input expressed in volume units. Caps are period amounts
    in major currency units. A missing cap leaves its charge uncapped.
    """

    start_date: date
    end_date: date
    payment_date: date
    contracted_capacity: float
    available_capacity: float
    delivered_volume: float
    capacity_rate: float = 0.0
    deduction_rate: float = 0.0
    deduction_cap: float | None = None
    tariff_rate: float = 0.0
    minimum_volume: float = 0.0
    minimum_relief_volume: float = 0.0
    delivery_target: float = 0.0
    penalty_rate: float = 0.0
    penalty_cap: float | None = None


@dataclass(frozen=True, slots=True)
class ConcessionCashLine:
    """Signed cash amount, with the uncapped amount and its quantity and rate."""

    component: _Component
    quantity: float
    unit: str
    rate: float
    uncapped_amount: float
    amount: float


@dataclass(frozen=True, slots=True)
class ConcessionPeriodSettlement:
    """Period inputs, accrued components and total cash due on the payment date."""

    period: ConcessionPeriod
    accrual_date: date
    effective_minimum_volume: float
    lines: tuple[ConcessionCashLine, ...]
    net_amount: float


@dataclass(frozen=True, slots=True)
class MonthlyConcessionCash:
    """Delivered volume, accrual and cash in one calendar month."""

    month: date
    delivered_volume: float
    accrued_amount: float
    cash_amount: float


@dataclass(frozen=True, slots=True)
class ConcessionSettlement:
    """The concession's period audit and monthly cash in one nominal currency."""

    terms: ConcessionTerms
    periods: tuple[ConcessionPeriodSettlement, ...]
    months: tuple[MonthlyConcessionCash, ...]


def _nonnegative(value: float, label: str) -> float:
    number = _finite(value, label)
    if number < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return number


def _line(
    component: _Component,
    quantity: float,
    unit: str,
    rate: float,
    cap: float | None = None,
) -> ConcessionCashLine:
    uncapped = _finite(quantity * rate, f"{component} amount")
    amount = uncapped if cap is None else max(uncapped, -cap)
    return ConcessionCashLine(component, quantity, unit, rate, uncapped, amount)


def _quantities(
    period: ConcessionPeriod,
) -> tuple[float, float, float, float, float]:
    contracted = _nonnegative(period.contracted_capacity, "Contracted capacity")
    available = _nonnegative(period.available_capacity, "Available capacity")
    if available > contracted:
        raise ValueError("Available capacity cannot exceed contracted capacity.")

    delivered = _nonnegative(period.delivered_volume, "Delivered volume")
    minimum = _nonnegative(period.minimum_volume, "Minimum volume")
    relief = _nonnegative(period.minimum_relief_volume, "Minimum relief volume")
    if relief > minimum:
        raise ValueError("Minimum relief volume cannot exceed minimum volume.")

    target = _nonnegative(period.delivery_target, "Delivery target")
    return contracted, contracted - available, delivered, minimum - relief, target


def _settle_period(
    terms: ConcessionTerms, period: ConcessionPeriod
) -> ConcessionPeriodSettlement:
    _require_date(period.start_date, "Period start")
    _require_date(period.end_date, "Period exclusive end")
    if period.end_date <= period.start_date:
        raise ValueError("Period exclusive end must be after its start.")
    accrual = period.end_date - timedelta(days=1)
    _payment_date(period.payment_date, accrual)

    contracted, unavailable, delivered, minimum, target = _quantities(period)
    tariff = _nonnegative(period.tariff_rate, "Tariff rate")
    deduction_cap = (
        None
        if period.deduction_cap is None
        else _nonnegative(period.deduction_cap, "Deduction cap")
    )
    penalty_cap = (
        None
        if period.penalty_cap is None
        else _nonnegative(period.penalty_cap, "Penalty cap")
    )
    lines = (
        _line(
            "capacity_payment",
            contracted,
            terms.capacity_unit,
            _nonnegative(period.capacity_rate, "Capacity rate"),
        ),
        _line(
            "availability_deduction",
            unavailable,
            terms.capacity_unit,
            -_nonnegative(period.deduction_rate, "Deduction rate"),
            deduction_cap,
        ),
        _line("tariff", delivered, terms.volume_unit, tariff),
        _line("take_or_pay", max(minimum - delivered, 0.0), terms.volume_unit, tariff),
        _line(
            "delivery_penalty",
            max(target - delivered, 0.0),
            terms.volume_unit,
            -_nonnegative(period.penalty_rate, "Penalty rate"),
            penalty_cap,
        ),
    )
    return ConcessionPeriodSettlement(
        period, accrual, minimum, lines, _total(line.amount for line in lines)
    )


def _monthly_cash(
    rows: tuple[ConcessionPeriodSettlement, ...],
) -> tuple[MonthlyConcessionCash, ...]:
    delivered: defaultdict[date, list[float]] = defaultdict(list)
    accrued: defaultdict[date, list[float]] = defaultdict(list)
    paid: defaultdict[date, list[float]] = defaultdict(list)
    for row in rows:
        accrual_month = row.accrual_date.replace(day=1)
        payment_month = row.period.payment_date.replace(day=1)
        delivered[accrual_month].append(float(row.period.delivered_volume))
        accrued[accrual_month].append(row.net_amount)
        paid[payment_month].append(row.net_amount)
    return tuple(
        MonthlyConcessionCash(
            month.start,
            _total(delivered[month.start]),
            _total(accrued[month.start]),
            _total(paid[month.start]),
        )
        for month in monthly_periods(
            rows[0].period.start_date.replace(day=1), max(paid)
        )
    )


def settle_concession(
    terms: ConcessionTerms, periods: Iterable[ConcessionPeriod]
) -> ConcessionSettlement:
    """Accrue on the last service day and post signed cash on the payment date.

    Periods must be nonempty, contiguous and supplied in chronological order.
    All quantities, rates, relief and optional charge caps are nonnegative.
    The tariff applies to actual delivery and separately to any shortfall
    against the relieved minimum. Deductions and penalties use independently
    measured shortfalls and their own caps. The net receipt may be negative.
    """
    _require_currency(terms.currency)
    for label in ("contract_id", "source", "capacity_unit", "volume_unit"):
        value = getattr(terms, label)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a nonempty string.")

    rows: list[ConcessionPeriodSettlement] = []
    for period in periods:
        row = _settle_period(terms, period)
        if rows and rows[-1].period.end_date != period.start_date:
            raise ValueError("Concession periods must be ordered and contiguous.")
        rows.append(row)
    if not rows:
        raise ValueError("Provide at least one concession period.")

    settled = tuple(rows)
    return ConcessionSettlement(terms, settled, _monthly_cash(settled))
