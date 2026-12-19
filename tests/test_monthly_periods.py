"""Monthly calendar and dated cash-flow acceptance cases from M0.05."""

from datetime import date, datetime

import pytest

from lconrg import CashflowDates, MonthlyPeriod, act_365f, monthly_periods


def test_leap_day_and_cash_across_fiscal_close():
    periods = monthly_periods(
        date(2024, 2, 20), date(2024, 4, 30), fiscal_year_end_month=3
    )
    assert periods == (
        MonthlyPeriod(date(2024, 2, 20), date(2024, 2, 29), 2024, 11),
        MonthlyPeriod(date(2024, 3, 1), date(2024, 3, 31), 2024, 12),
        MonthlyPeriod(date(2024, 4, 1), date(2024, 4, 30), 2025, 1),
    )
    assert [period.days for period in periods] == [10, 31, 30]

    dates = CashflowDates(
        accrual_date=date(2024, 3, 31),
        settlement_date=date(2024, 4, 15),
        valuation_date=date(2024, 2, 19),
    )
    _, accrual_period, cash_period = periods
    assert accrual_period.start <= dates.accrual_date <= accrual_period.end
    assert cash_period.start <= dates.settlement_date <= cash_period.end
    assert act_365f(dates.valuation_date, dates.accrual_date) == 41 / 365
    assert act_365f(dates.valuation_date, dates.settlement_date) == 56 / 365
    assert 100 * dates.discount_factor(0.1) == pytest.approx(
        98.54834641320331, abs=1e-12, rel=1e-12
    )


def test_partial_last_month_and_calendar_year_rollover():
    assert monthly_periods(date(2023, 12, 31), date(2024, 1, 2)) == (
        MonthlyPeriod(date(2023, 12, 31), date(2023, 12, 31), 2023, 12),
        MonthlyPeriod(date(2024, 1, 1), date(2024, 1, 2), 2024, 1),
    )


@pytest.mark.parametrize("year,last_day", [(2023, 28), (2024, 29)])
def test_february_fiscal_close(year, last_day):
    periods = monthly_periods(
        date(year, 2, last_day), date(year, 3, 1), fiscal_year_end_month=2
    )
    assert [
        (period.fiscal_year, period.fiscal_month, period.days) for period in periods
    ] == [
        (year, 12, 1),
        (year + 1, 1, 1),
    ]


def test_signed_valuation_dates_and_prepayments():
    year_ago, today, tomorrow = date(2023, 3, 1), date(2024, 2, 29), date(2024, 3, 1)
    assert act_365f(today, year_ago) == -1.0
    assert act_365f(today, tomorrow) == 1 / 365
    assert CashflowDates(tomorrow, today, today).discount_factor(0.1) == 1
    assert CashflowDates(tomorrow, year_ago, today).discount_factor(0.1) == 1.1
    assert CashflowDates(today, tomorrow, today).discount_factor(-0.1) > 1


@pytest.mark.parametrize("close_month", [0, 13, False, 3.0, "03"])
def test_invalid_fiscal_close_month(close_month):
    with pytest.raises(ValueError, match="integer from 1 to 12"):
        monthly_periods(
            date(2024, 3, 1), date(2024, 3, 2), fiscal_year_end_month=close_month
        )


def test_invalid_date_range_and_timestamp():
    with pytest.raises(ValueError, match="on or before end"):
        monthly_periods(date(2024, 3, 2), date(2024, 3, 1))
    with pytest.raises(ValueError, match="start must be a date"):
        monthly_periods(datetime(2024, 3, 1), date(2024, 3, 2))
    with pytest.raises(ValueError, match="accrual_date must be a date"):
        CashflowDates(datetime(2024, 3, 1), date(2024, 3, 2), date(2024, 3, 1))


@pytest.mark.parametrize("rate", [-1.0, -2.0, float("inf"), float("nan"), True])
def test_invalid_discount_rate(rate):
    dates = CashflowDates(date(2024, 3, 1), date(2024, 3, 2), date(2024, 3, 1))
    with pytest.raises(ValueError, match="annual_rate"):
        dates.discount_factor(rate)
