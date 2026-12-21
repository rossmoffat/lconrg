"""Dated cashflow periods and a pinned monthly inflation index."""

from calendar import monthrange
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from numbers import Real
from re import fullmatch

ONS_CPI_URL = (
    "https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23/data"
)
_MONTH_NAMES = {
    name: i
    for i, name in enumerate(
        "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1
    )
}


def month(value: object) -> int:
    """Parse YYYY-MM into a sortable serial month."""
    if not isinstance(value, str) or not fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", value):
        raise ValueError(f"Expected a price month in YYYY-MM format, got {value!r}.")
    year, part = map(int, value.split("-"))
    if not 1799 <= year <= 2401:
        raise ValueError(f"Price month {value} is outside the supported range.")
    return 12 * year + part - 1


def month_text(value: int) -> str:
    """Format a serial month as YYYY-MM."""
    return f"{value // 12:04d}-{value % 12 + 1:02d}"


def exact_date(value: object, label: str) -> date:
    """Parse a strict ISO calendar date."""
    if not isinstance(value, str) or not fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
    ):
        raise ValueError(f"{label} must be YYYY-MM-DD.")
    try:
        parsed = date.fromisoformat(value)
        if not 1799 <= parsed.year <= 2401:
            raise ValueError
        return parsed
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid date in 1799–2401.") from exc


@dataclass(frozen=True)
class Period:
    """A single financial or calendar period ending on its label year."""

    start: date
    end: date


def financial_period(year: int, year_end: str) -> Period:
    """Return inclusive dates for a period identified by its ending year."""
    if not isinstance(year_end, str) or not fullmatch(r"[0-9]{2}-[0-9]{2}", year_end):
        raise ValueError("year_end must be MM-DD (e.g. 03-31).")
    m, d = map(int, year_end.split("-"))
    if not 1 <= m <= 12 or not 1 <= d <= monthrange(2000, m)[1]:
        raise ValueError("year_end must be a valid month and day.")
    end = date(year, m, min(d, monthrange(year, m)[1]))
    previous = date(year - 1, m, min(d, monthrange(year - 1, m)[1]))
    return Period(previous + timedelta(days=1), end)


@dataclass(frozen=True)
class MonthlyPeriod(Period):
    """Inclusive monthly dates and fiscal year and month labels.

    The fiscal year is labelled by its closing calendar year. The fiscal
    month is numbered from 1 (first) through 12 (close), including stubs.
    """

    fiscal_year: int
    fiscal_month: int

    @property
    def days(self) -> int:
        """Number of calendar days included in the period."""
        return (self.end - self.start).days + 1


def _require_date(value: date, label: str) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{label} must be a date without a time.")


def monthly_periods(
    start: date, end: date, *, fiscal_year_end_month: int = 12
) -> tuple[MonthlyPeriod, ...]:
    """Partition an inclusive date range at calendar month ends.

    The fiscal year closes on the last day of fiscal_year_end_month.
    The start and end dates can clip the first and last months.
    """
    _require_date(start, "start")
    _require_date(end, "end")
    if start > end:
        raise ValueError("start must be on or before end.")
    if (
        isinstance(fiscal_year_end_month, bool)
        or not isinstance(fiscal_year_end_month, int)
        or not 1 <= fiscal_year_end_month <= 12
    ):
        raise ValueError("fiscal_year_end_month must be an integer from 1 to 12.")
    periods = []
    while True:
        year, month_number = start.year, start.month
        month_end = date(year, month_number, monthrange(year, month_number)[1])
        period_end = min(month_end, end)
        periods.append(
            MonthlyPeriod(
                start=start,
                end=period_end,
                fiscal_year=year + (month_number > fiscal_year_end_month),
                fiscal_month=(month_number - fiscal_year_end_month - 1) % 12 + 1,
            )
        )
        if period_end == end:
            return tuple(periods)
        start = period_end + timedelta(days=1)


def act_365f(start: date, end: date) -> float:
    """Return signed actual elapsed days divided by 365, even in leap years."""
    _require_date(start, "start")
    _require_date(end, "end")
    return (end - start).days / 365


@dataclass(frozen=True)
class CashflowDates:
    """Accrual, settlement and valuation dates for a dated cash flow."""

    accrual_date: date
    settlement_date: date
    valuation_date: date

    def __post_init__(self) -> None:
        """Require calendar dates for all three roles."""
        _require_date(self.accrual_date, "accrual_date")
        _require_date(self.settlement_date, "settlement_date")
        _require_date(self.valuation_date, "valuation_date")

    def discount_factor(self, annual_rate: float) -> float:
        """Return the ACT/365F weight from settlement to the valuation date.

        Supply an effective annual rate as a decimal. Use the contractual
        day-count rule separately when calculating loan accrual amounts.
        """
        rate = _finite(annual_rate, "annual_rate")
        if rate <= -1:
            raise ValueError("annual_rate must be greater than -100%.")
        years = act_365f(self.valuation_date, self.settlement_date)
        try:
            factor = (1 + rate) ** (-years)
        except OverflowError as exc:
            raise ValueError(
                "annual_rate and dates produce an invalid discount factor."
            ) from exc
        if not isfinite(factor) or factor <= 0:
            raise ValueError(
                "annual_rate and dates produce an invalid discount factor."
            )
        return factor


def ons_cpi_snapshot(data: object) -> dict:
    """Convert the official D7BT JSON response to a portable actuals snapshot."""
    if not isinstance(data, dict) or not isinstance(data.get("months"), list):
        raise ValueError("Expected an ONS D7BT response with monthly observations.")
    description = data.get("description", {})
    if not isinstance(description, dict) or description.get("cdid") != "D7BT":
        raise ValueError("The ONS response is not series D7BT.")
    observations: dict[str, float] = {}
    for row in data["months"]:
        try:
            key = f"{row['year']}-{_MONTH_NAMES[row['month'][:3].upper()]:02d}"
            if key in observations:
                raise ValueError(f"Duplicate ONS CPI month {key}.")
            observations[key] = float(row["value"])
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid monthly ONS CPI observation.") from exc
    vintage = description.get("releaseDate")
    result = {"source": "uk_cpi", "vintage": vintage, "months": observations}
    _observations(result)
    return result


def _observations(raw: object) -> dict[int, float]:
    if not isinstance(raw, Mapping):
        raise ValueError("inflation_actuals must specify source, vintage and months.")
    if (
        raw.get("source") != "uk_cpi"
        or not isinstance(raw.get("vintage"), str)
        or not raw["vintage"]
    ):
        raise ValueError("Provide source uk_cpi and a non-empty CPI vintage.")
    return _monthly_observations(raw.get("months"))


def _monthly_observations(values: object) -> dict[int, float]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("CPI actuals require monthly index levels.")
    points = {
        month(key): _finite(value, "CPI index level") for key, value in values.items()
    }
    if any(value <= 0 for value in points.values()):
        raise ValueError("CPI index levels must be positive.")
    if len(points) != max(points) - min(points) + 1:
        raise ValueError("Published CPI actuals contain missing months.")
    return points


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _forecast_rate(forecast: object, year: int) -> float:
    if isinstance(forecast, Mapping):
        rate = forecast.get(str(year), forecast.get(year))
    else:
        rate = forecast
    if rate is None:
        raise ValueError(f"Inflation forecast does not cover {year}.")
    number = _finite(rate, f"Inflation forecast rate for {year}")
    if number <= -1:
        raise ValueError("Inflation forecast rates must be greater than -100%.")
    return number


def inflation_levels(
    dates: set[int], *, actuals: object = None, forecast: object = None
) -> dict[int, float]:
    """Splice actual CPI to flat or calendar-year annualised forecast rates.

    Forecast rates compound as monthly equivalents. Without historical
    observations the earliest required month is a relative index anchor.
    """
    if not dates:
        raise ValueError("At least one price month is required.")
    levels = _observations(actuals) if actuals is not None else {min(dates): 100.0}
    if min(dates) < min(levels):
        raise ValueError(f"CPI actuals do not cover {month_text(min(dates))}.")
    _extend_inflation_levels(levels, max(dates), forecast)
    return levels


def _extend_inflation_levels(
    levels: dict[int, float], last_month: int, forecast: object
) -> None:
    cutoff = max(levels)
    for point in range(cutoff + 1, last_month + 1):
        levels[point] = levels[point - 1] * (
            1 + _forecast_rate(forecast, point // 12)
        ) ** (1 / 12)
        if not isfinite(levels[point]) or levels[point] <= 0:
            raise ValueError("Inflation forecast results in invalid price factors.")


def _cpi_source(point: int, cutoff: int | None, anchor: int | None) -> str:
    if cutoff is not None:
        return "actual" if point <= cutoff else "forecast"
    return "forecast_anchor" if point == anchor else "forecast"


@dataclass(frozen=True)
class InflationAuditRow:
    """Effective CPI conversion for nonzero costs sharing a price base.

    Attributes
    ----------
    period_start : str
        Full financial period start (YYYY-MM-DD), including for an
        operating stub that starts later.
    payment_date : str
        Financial period end (YYYY-MM-DD), used as the payment date.
    price_basis : {'real', 'nominal'}
        Basis of the grouped input cost lines.
    price_base_month : str or None
        Input purchasing-power month (YYYY-MM), or None for nominal costs.
    payment_month : str
        Month containing the payment date (YYYY-MM).
    base_cpi : float or None
        CPI level at the input price base month when indexed.
    payment_cpi : float or None
        CPI level at the payment month when indexed.
    base_cpi_source : str or None
        Provenance of the base level: ``actual``, ``forecast`` or
        ``forecast_anchor``. None means no CPI level was used.
    payment_cpi_source : str or None
        Provenance of the payment level, using the same values as
        ``base_cpi_source``.
    applied_multiplier : float
        Payment CPI divided by base CPI for an indexed row, otherwise one.
    treatment : str
        One of ``indexed``, ``nominal_no_uplift`` or ``no_cpi_required``.
    cost_lines : tuple of str
        Cost column names in the LCOE ledger to which this row applies.
    actuals_vintage : str or None
        CPI snapshot vintage, if available and used.
    """

    period_start: str
    payment_date: str
    price_basis: str
    price_base_month: str | None
    payment_month: str
    base_cpi: float | None
    payment_cpi: float | None
    base_cpi_source: str | None
    payment_cpi_source: str | None
    applied_multiplier: float
    treatment: str
    cost_lines: tuple[str, ...]
    actuals_vintage: str | None


@dataclass(frozen=True)
class Timeline:
    """Validated dated settings and their annual payment convention."""

    valuation: date
    reporting_month: int
    year_end: str
    first_operating_date: date | None
    actuals: object
    forecast: object

    @property
    def indexed(self) -> bool:
        """Whether costs will be converted to nominal with an index path."""
        return self.actuals is not None or self.forecast is not None


def build_timeline(settings: Mapping, base_year: int) -> Timeline:
    """Parse a dated financial block without touching the annual legacy path."""
    allowed = {
        "valuation_date",
        "reporting_price_date",
        "year_end",
        "first_operating_date",
        "inflation_actuals",
        "inflation_forecast",
    }
    if not isinstance(settings, Mapping) or settings.keys() - allowed:
        raise ValueError("Invalid fields in financial.dated.")
    valuation = exact_date(settings.get("valuation_date"), "valuation_date")
    if valuation.year != base_year:
        raise ValueError("valuation_date must fall in the financial.base_year.")
    year_end = settings.get("year_end", "12-31")
    financial_period(base_year, year_end)
    start = settings.get("first_operating_date")
    return Timeline(
        valuation,
        month(settings.get("reporting_price_date")),
        year_end,
        exact_date(start, "first_operating_date") if start is not None else None,
        settings.get("inflation_actuals"),
        settings.get("inflation_forecast"),
    )


def date_month(value: date) -> int:
    """Convert a dated payment into the CPI month for that date."""
    return 12 * value.year + value.month - 1


def stub_fraction(period: Period, first_date: date) -> float:
    """Fraction of the first full period that is in operation."""
    if not period.start <= first_date <= period.end:
        raise ValueError(
            "first_operating_date must fall within the first operating period."
        )
    return ((period.end - first_date).days + 1) / ((period.end - period.start).days + 1)
