from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from lconrg import MeteredInterval, settle_metered_intervals

MARCH_31 = date(2024, 3, 31)
APRIL_1 = date(2024, 4, 1)
APRIL_15 = date(2024, 4, 15)
OCTOBER_27 = date(2024, 10, 27)
DECEMBER_5 = date(2024, 12, 5)
SPRING_START = datetime(2024, 3, 31, tzinfo=UTC)
AUTUMN_START = datetime(2024, 10, 26, 23, tzinfo=UTC)
TOL = {"abs": 1e-9, "rel": 1e-12}


def _observations(start, count, energy, payment_date, minutes=30):
    step = timedelta(minutes=minutes)
    return [
        MeteredInterval(
            start + i * step, start + (i + 1) * step, energy, 40, payment_date
        )
        for i in range(count)
    ]


def _spring(rows, **overrides):
    options = {
        "first_day": MARCH_31,
        "end_day": APRIL_1,
        "calendar": "GB",
        "currency": "GBP",
        "energy_unit": "kWh",
        "interval_minutes": 30,
        "pricing_resolution_minutes": 30,
    }
    return settle_metered_intervals(rows, **(options | overrides))


def _assert_months(result, expected):
    assert [m.month_start for m in result.months] == [m[0] for m in expected]
    for actual, (_, energy, revenue, cash) in zip(result.months, expected, strict=True):
        assert (actual.energy_mwh, actual.accrued_revenue, actual.settled_cash) == (
            pytest.approx((energy, revenue, cash), **TOL)
        )


@pytest.mark.parametrize(("calendar", "currency"), [("GB", "GBP"), ("IE", "EUR")])
def test_short_local_day_and_deferred_cash(calendar, currency):
    rows = _observations(SPRING_START, 46, 500, APRIL_15)
    result = _spring(iter(rows), calendar=calendar, currency=currency)
    assert (result.calendar, result.currency) == (calendar, currency)
    assert len(result.intervals) == 46
    assert result.intervals[0].start_utc == SPRING_START
    assert result.intervals[-1].end_utc == datetime(2024, 3, 31, 23, tzinfo=UTC)
    assert {row.accrual_date for row in result.intervals} == {MARCH_31}
    assert {row.payment_date for row in result.intervals} == {APRIL_15}
    assert result.intervals[0].energy_mwh == pytest.approx(0.5, **TOL)
    assert result.intervals[0].price_per_mwh == 40
    assert result.intervals[0].revenue == pytest.approx(20, **TOL)
    _assert_months(result, [(date(2024, 3, 1), 23, 920, 0), (APRIL_1, 0, 0, 920)])


@pytest.mark.parametrize(("calendar", "currency"), [("GB", "GBP"), ("IE", "EUR")])
def test_long_local_day_distinguishes_repeated_hours(calendar, currency):
    rows = _observations(AUTUMN_START, 50, 0.5, DECEMBER_5)
    for i in (4, 5):
        rows[i] = replace(rows[i], price_per_mwh=-20)
    result = settle_metered_intervals(
        rows,
        first_day=OCTOBER_27,
        end_day=date(2024, 10, 28),
        calendar=calendar,
        currency=currency,
        energy_unit="MWh",
        interval_minutes=30,
        pricing_resolution_minutes=30,
    )
    assert len(result.intervals) == 50
    assert result.intervals[-1].end_utc == datetime(2024, 10, 28, tzinfo=UTC)
    assert {row.accrual_date for row in result.intervals} == {OCTOBER_27}
    assert {row.payment_date for row in result.intervals} == {DECEMBER_5}
    assert [
        (row.start_utc.hour, row.start_utc.minute, row.revenue)
        for row in result.intervals[2:6]
    ] == [(0, 0, 20), (0, 30, 20), (1, 0, -10), (1, 30, -10)]
    _assert_months(
        result,
        [
            (date(2024, 10, 1), 25, 940, 0),
            (date(2024, 11, 1), 0, 0, 0),
            (date(2024, 12, 1), 0, 0, 940),
        ],
    )


@pytest.mark.parametrize(
    ("minutes", "count", "energy"), [(30, 94, 500), (15, 188, 250)]
)
def test_continuous_utc_grid_across_local_month_end(minutes, count, energy):
    rows = _observations(SPRING_START, count, energy, APRIL_15, minutes)
    result = _spring(rows, end_day=date(2024, 4, 2), interval_minutes=minutes)
    assert len(result.intervals) == count
    boundary = 23 * 60 // minutes
    assert result.intervals[boundary - 1].accrual_date == MARCH_31
    assert result.intervals[boundary].start_utc == datetime(2024, 3, 31, 23, tzinfo=UTC)
    assert result.intervals[boundary].accrual_date == APRIL_1
    _assert_months(result, [(date(2024, 3, 1), 23, 920, 0), (APRIL_1, 24, 960, 1880)])


@pytest.mark.parametrize("index", [0, 10, -1])
def test_missing_observation_at_start_interior_or_end(index):
    rows = _observations(SPRING_START, 46, 500, APRIL_15)
    del rows[index]
    with pytest.raises(ValueError, match="Missing observation"):
        _spring(rows)


def test_duplicate_and_extra_observations():
    rows = _observations(SPRING_START, 47, 500, APRIL_15)
    with pytest.raises(ValueError, match="Duplicate or overlap"):
        _spring([rows[0], *rows[:-1]])
    with pytest.raises(ValueError, match="declared UTC grid and coverage"):
        _spring(rows)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"start_utc": datetime(2024, 3, 31)}, "UTC-aware"),
        (
            {
                "end_utc": datetime(
                    2024, 3, 31, 1, 30, tzinfo=timezone(timedelta(hours=1))
                )
            },
            "UTC-aware",
        ),
        ({"end_utc": datetime(2024, 3, 31, 0, 31, tzinfo=UTC)}, "declared UTC grid"),
        ({"end_utc": SPRING_START}, "declared UTC grid"),
        ({"energy": None}, "finite number"),
        ({"energy": float("nan")}, "finite number"),
        ({"energy": -5e-324}, "nonnegative"),
        ({"price_per_mwh": float("inf")}, "finite number"),
        ({"price_per_mwh": 1e308, "energy": 1e308}, "Interval revenue"),
        ({"payment_date": SPRING_START}, "date without a time"),
    ],
)
def test_reject_invalid_observation(values, message):
    rows = _observations(SPRING_START, 46, 500, APRIL_15)
    rows[0] = replace(rows[0], **values)
    with pytest.raises(ValueError, match=message):
        _spring(rows)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"calendar": "NI"}, "Calendar must"),
        ({"currency": "USD"}, "currency must"),
        ({"energy_unit": "MW"}, "Metered energy unit"),
        ({"interval_minutes": 1440}, "15, 30 or 60"),
        ({"interval_minutes": 30.0}, "15, 30 or 60"),
        ({"interval_minutes": 60}, "inadequate"),
        ({"pricing_resolution_minutes": 15}, "inadequate"),
        ({"first_day": APRIL_1}, "nonempty local-day coverage"),
    ],
)
def test_invalid_coverage_units_calendar_or_rule(options, message):
    with pytest.raises(ValueError, match=message):
        _spring([], **options)


def test_zero_observation_and_negative_revenue_with_supplied_early_payment():
    rows = _observations(SPRING_START, 46, 0, date(2024, 2, 15))
    rows[0] = replace(rows[0], energy=1000, price_per_mwh=-10)
    _assert_months(
        _spring(rows),
        [(date(2024, 2, 1), 0, 0, -10), (date(2024, 3, 1), 1, -10, 0)],
    )


def test_overflowing_monthly_revenue_rejected():
    rows = _observations(SPRING_START, 46, 500, APRIL_15)
    rows[0] = replace(rows[0], energy=1000, price_per_mwh=1e308)
    rows[1] = replace(rows[1], energy=1000, price_per_mwh=1e308)
    with pytest.raises(ValueError, match="Monthly settlement total"):
        _spring(rows)
