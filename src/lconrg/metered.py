"""Validate metered generation and reconcile interval revenue to monthly cash."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import fsum, isfinite
from typing import Literal
from zoneinfo import ZoneInfo

from .dated import _finite, _require_date, monthly_periods

_CALENDARS = {"GB": "Europe/London", "IE": "Europe/Dublin"}
_RESOLUTIONS = (15, 30, 60)


@dataclass(frozen=True, slots=True)
class MeteredInterval:
    """A half-open UTC observation with energy, price and scheduled payment date.

    Energy is in the declared input unit. Price is in nominal major currency
    units per MWh. Payment date is a supplied local calendar date.
    """

    start_utc: datetime
    end_utc: datetime
    energy: float
    price_per_mwh: float
    payment_date: date


@dataclass(frozen=True, slots=True)
class _MeteredObservation:
    start_utc: datetime
    end_utc: datetime
    accrual_date: date
    payment_date: date
    energy_mwh: float
    price_per_mwh: float


@dataclass(frozen=True, slots=True)
class IntervalSettlement:
    """Revenue and dated payment for one observed interval."""

    start_utc: datetime
    end_utc: datetime
    accrual_date: date
    payment_date: date
    energy_mwh: float
    price_per_mwh: float
    revenue: float


@dataclass(frozen=True, slots=True)
class MonthlyMeteredCash:
    """Local calendar month with accrued generation, revenue and signed cash."""

    month_start: date
    energy_mwh: float
    accrued_revenue: float
    settled_cash: float


@dataclass(frozen=True, slots=True)
class MeteredSettlement:
    """Interval audit trail and monthly totals in one nominal currency."""

    calendar: Literal["GB", "IE"]
    currency: Literal["GBP", "EUR"]
    intervals: tuple[IntervalSettlement, ...]
    months: tuple[MonthlyMeteredCash, ...]


def _utc(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be a UTC-aware datetime with zero offset.")
    return value.astimezone(UTC)


def _resolution(interval_minutes: int, pricing_resolution_minutes: int) -> timedelta:
    for value in (interval_minutes, pricing_resolution_minutes):
        if type(value) is not int or value not in _RESOLUTIONS:
            raise ValueError(
                "Interval and pricing resolutions must be 15, 30 or 60 minutes."
            )
    if pricing_resolution_minutes % interval_minutes:
        raise ValueError("Meter resolution is inadequate for the supplied price rule.")
    return timedelta(minutes=interval_minutes)


def _grid_observations(
    observations: Iterable[MeteredInterval],
    start: datetime,
    stop: datetime,
    duration: timedelta,
    zone: ZoneInfo,
    units_per_mwh: int,
) -> Iterable[_MeteredObservation]:
    expected = start
    for row in observations:
        if not isinstance(row, MeteredInterval):
            raise ValueError("Each observation must be a MeteredInterval.")
        begin = _utc(row.start_utc, "Interval start")
        end = _utc(row.end_utc, "Interval end")
        if begin != expected:
            problem = (
                "Missing observation" if begin > expected else "Duplicate or overlap"
            )
            raise ValueError(f"{problem} at UTC boundary {expected.isoformat()}.")
        if end - begin != duration or end > stop:
            raise ValueError(
                "Interval end must match the declared UTC grid and coverage."
            )
        _require_date(row.payment_date, "Payment date")
        energy = _finite(row.energy, "Metered energy")
        if energy < 0:
            raise ValueError("Metered generation must be nonnegative.")
        energy_mwh = energy / units_per_mwh
        price = _finite(row.price_per_mwh, "Interval price per MWh")
        yield _MeteredObservation(
            begin,
            end,
            begin.astimezone(zone).date(),
            row.payment_date,
            energy_mwh,
            price,
        )
        expected = end
    if expected != stop:
        raise ValueError(f"Missing observation at UTC boundary {expected.isoformat()}.")


def _month_start(value: date) -> date:
    return value.replace(day=1)


def _monthly_cash(
    intervals: tuple[IntervalSettlement, ...],
) -> tuple[MonthlyMeteredCash, ...]:
    accrued: defaultdict[date, list[IntervalSettlement]] = defaultdict(list)
    paid: defaultdict[date, list[float]] = defaultdict(list)
    for row in intervals:
        accrued[_month_start(row.accrual_date)].append(row)
        paid[_month_start(row.payment_date)].append(row.revenue)
    periods = monthly_periods(
        min(min(accrued), min(paid)), max(max(accrued), max(paid))
    )
    try:
        months = tuple(
            MonthlyMeteredCash(
                period.start,
                fsum(row.energy_mwh for row in accrued[period.start]),
                fsum(row.revenue for row in accrued[period.start]),
                fsum(paid[period.start]),
            )
            for period in periods
        )
    except OverflowError as exc:
        raise ValueError("Monthly settlement total exceeds numeric range.") from exc
    if any(
        not all(isfinite(x) for x in (m.energy_mwh, m.accrued_revenue, m.settled_cash))
        for m in months
    ):
        raise ValueError("Monthly settlement total exceeds numeric range.")
    return months


def _validated_observations(
    observations: Iterable[MeteredInterval],
    *,
    first_day: date,
    end_day: date,
    calendar: Literal["GB", "IE"],
    currency: Literal["GBP", "EUR"],
    energy_unit: Literal["MWh", "kWh"],
    interval_minutes: int,
    pricing_resolution_minutes: int,
) -> Iterable[_MeteredObservation]:
    _require_date(first_day, "First local day")
    _require_date(end_day, "Exclusive local end day")
    if not date(2000, 1, 1) <= first_day < end_day <= date(2100, 1, 1):
        raise ValueError("Require nonempty local-day coverage within 2000–2099.")
    if calendar not in ("GB", "IE") or currency not in ("GBP", "EUR"):
        raise ValueError("Calendar must be GB or IE and currency must be GBP or EUR.")
    if energy_unit not in ("MWh", "kWh"):
        raise ValueError("Metered energy unit must be MWh or kWh.")
    duration = _resolution(interval_minutes, pricing_resolution_minutes)
    zone = ZoneInfo(_CALENDARS[calendar])
    start = datetime.combine(first_day, time.min, zone).astimezone(UTC)
    stop = datetime.combine(end_day, time.min, zone).astimezone(UTC)
    return _grid_observations(
        observations,
        start,
        stop,
        duration,
        zone,
        1000 if energy_unit == "kWh" else 1,
    )


def settle_metered_intervals(
    observations: Iterable[MeteredInterval],
    *,
    first_day: date,
    end_day: date,
    calendar: Literal["GB", "IE"],
    currency: Literal["GBP", "EUR"],
    energy_unit: Literal["MWh", "kWh"],
    interval_minutes: int,
    pricing_resolution_minutes: int,
) -> MeteredSettlement:
    """Settle contiguous observations covering whole local days in input order.

    Coverage starts at midnight of first_day and excludes midnight of end_day.
    The meter and the caller's price rule use 15-, 30- or 60-minute grids. The
    meter grid must divide the rule grid. Supply the actual applicable price
    per interval, with the rule grid aligned to local midnight. Accrue on the
    interval's local start date and bucket cash by its supplied payment date.
    """
    validated = _validated_observations(
        observations,
        first_day=first_day,
        end_day=end_day,
        calendar=calendar,
        currency=currency,
        energy_unit=energy_unit,
        interval_minutes=interval_minutes,
        pricing_resolution_minutes=pricing_resolution_minutes,
    )
    return _settle_observations(validated, calendar=calendar, currency=currency)


def _settle_observations(
    observations: Iterable[_MeteredObservation],
    *,
    calendar: Literal["GB", "IE"],
    currency: Literal["GBP", "EUR"],
) -> MeteredSettlement:
    intervals = tuple(
        IntervalSettlement(
            row.start_utc,
            row.end_utc,
            row.accrual_date,
            row.payment_date,
            row.energy_mwh,
            row.price_per_mwh,
            _finite(row.energy_mwh * row.price_per_mwh, "Interval revenue"),
        )
        for row in observations
    )
    return MeteredSettlement(calendar, currency, intervals, _monthly_cash(intervals))
