"""Wide annual revenue inputs for the named project receipt engine."""

import csv
import io
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from numbers import Integral
from pathlib import Path
from typing import Literal

import pandas as pd

from ._annual_csv import (
    _annual_rows,
    _basis,
    _data_columns,
    _legacy_year_precedence,
    _price,
)
from .dated import (
    Timeline,
    _cpi_source,
    date_month,
    financial_period,
    inflation_levels,
    month,
    month_text,
)
from .dcf import DCFProject
from .fx import _CURRENCIES, _finite
from .scenario import _MarketYearPrecedence

_MARKET_PROFIT = "market_profit"
RevenueUnit = Literal["cash", "per_mwh", "per_kw_year", "per_installed_mw_year"]
_UNITS: tuple[tuple[str, RevenueUnit], ...] = (
    ("_per_installed_mw_year", "per_installed_mw_year"),
    ("_per_kw_year", "per_kw_year"),
    ("_per_mwh", "per_mwh"),
    ("", "cash"),
)
_ID = re.compile(r"[a-z][a-z0-9]*(?:[_-][a-z0-9]+)*")


@dataclass(frozen=True, kw_only=True)
class RevenueSchedule:
    """One named annual revenue input for a portfolio DCF.

    Parameters
    ----------
    stream : str
        Existing identifier in annual_receipts.streams. Use lower-case
        ASCII letters, digits and single underscores or hyphens, starting
        with a letter. Use "market_profit" for the full modelled merchant
        energy scope, paired with a stream definition of kind "market_profit".
    values : float, mapping of int to float or pandas.Series
        Finite signed scalar or calendar-year profile. Scalars repeat over
        eligible years. A profile uses unique integer year labels. Zero
        is a supplied value. Coverage and billing are checked against the
        selected project's stream terms.
    unit : {'cash', 'per_mwh', 'per_kw_year', 'per_installed_mw_year'}
        Annual currency total, currency per net MWh for energy or market
        profit, currency per billed kW-year for capacity, or GBP per
        installed MW-year for market profit.
    currency : {'GBP', 'EUR', 'USD'}
        Currency of the input. It must match the project's DCF currency.
    price_basis : {'real', 'nominal'}
        One source price basis. Nominal inputs are in each payment year's
        currency units.
    price_base_year : int or None, optional
        Source purchasing-power year when a real input has no base month.
    price_base_date : str or None, optional
        Source purchasing-power month (YYYY-MM) for a real input. It takes
        precedence over the source year and requires dated project NPV.
    source : str, default 'Python'
        Nonblank source label for the project receipt audit.

    Raises
    ------
    ValueError
        If the identity, basis, currency, unit or numeric values are invalid.

    Notes
    -----
    The DCF normalizes cash to its declared price basis before aggregation.
    Annual totals are used without proration. The market profit option is
    GBP energy sales less fuel and carbon emissions costs for the full
    modelled energy scope in every operating period. The DCF uses that
    margin in place of gross energy cash and the two covered cost lines.
    LCOE keeps both costs. A per-installed-MW-year rate uses plant nameplate
    capacity and the operating fraction of each period. A per-MWh rate
    uses the actual modelled net MWh for that period.

    Examples
    --------
    >>> annual = RevenueSchedule(stream="ancillary", unit="cash",
    ...     currency="GBP", price_basis="nominal", values=500_000)
    >>> annual.values
    500000.0
    >>> energy = RevenueSchedule(stream="merchant", unit="per_mwh",
    ...     currency="GBP", price_basis="real", price_base_year=2026,
    ...     values={2027: 80, 2028: 70})
    >>> energy.values[2028]
    70.0
    >>> margin = RevenueSchedule(stream="market_profit",
    ...     unit="per_installed_mw_year", currency="GBP", price_basis="nominal",
    ...     values={2028: 20_000})
    >>> margin.values[2028]
    20000.0
    """

    stream: str
    values: float | Mapping[int, float] | pd.Series
    unit: RevenueUnit
    currency: str
    price_basis: str
    price_base_year: int | None = None
    price_base_date: str | None = None
    source: str = "Python"
    _year_precedence: _MarketYearPrecedence = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Resolve the source basis and copy the supplied annual profile."""
        if not isinstance(self.stream, str) or not _ID.fullmatch(self.stream):
            raise ValueError(f"Invalid revenue stream identifier: {self.stream!r}.")
        _validate_revenue_unit(self.stream, self.unit, self.currency)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("A revenue schedule requires a nonblank source.")
        year, date = self.price_base_year, self.price_base_date
        if not isinstance(self.price_basis, str) or self.price_basis not in (
            "real",
            "nominal",
        ):
            raise ValueError("price_basis must be real or nominal.")
        if date is not None and (not isinstance(date, str) or not date.strip()):
            raise ValueError("price_base_date must be YYYY-MM.")
        if date is None and year is not None:
            _calendar_year(year, "price_base_year")
        date_cell = date if date is not None else ""
        year_cell = str(year) if year is not None else ""
        _, effective_year, effective_date = _basis(
            {
                "price_basis": self.price_basis,
                "price_base_year": year_cell,
                "price_base_date": date_cell,
            },
            0,
        )
        if effective_year is not None:
            _calendar_year(effective_year, "price_base_year")
        object.__setattr__(self, "price_base_year", effective_year)
        object.__setattr__(self, "price_base_date", effective_date)
        object.__setattr__(
            self,
            "_year_precedence",
            _legacy_year_precedence(
                {year_cell} if effective_date and year_cell else set(), effective_year
            ),
        )
        object.__setattr__(self, "values", _revenue_profile(self.values, self.stream))


def _validate_revenue_unit(stream: str, unit: RevenueUnit, currency: str) -> None:
    if currency not in _CURRENCIES:
        raise ValueError(f"Unsupported revenue currency: {currency!r}.")
    if stream == _MARKET_PROFIT:
        if currency != "GBP" or unit not in (
            "cash",
            "per_mwh",
            "per_installed_mw_year",
        ):
            raise ValueError(
                "Market profit requires GBP cash, per_mwh or per_installed_mw_year."
            )
    elif unit not in ("cash", "per_mwh", "per_kw_year"):
        raise ValueError(f"Unsupported revenue unit {unit!r} for {stream!r}.")


def _revenue_profile(
    values: float | Mapping[int, float] | pd.Series, stream: str
) -> float | dict[int, float]:
    if not isinstance(values, (Mapping, pd.Series)):
        return _finite(values, stream)
    profile = {}
    for key, amount in values.items():
        year = _calendar_year(key, stream)
        if year in profile:
            raise ValueError(f"{stream} has duplicate year {year}.")
        profile[year] = _finite(amount, f"{stream} in {year}")
    if not profile:
        raise ValueError(f"{stream} requires a nonempty annual profile.")
    return profile


def _calendar_year(value: object, label: str) -> int:
    if isinstance(value, Integral) and not isinstance(value, bool):
        year = int(value)
        if 1 <= year <= 9999:
            return year
    raise ValueError(f"{label} requires integer calendar years from 1 to 9999.")


def _heading(column: str) -> tuple[str, str, RevenueUnit]:
    for suffix, unit in _UNITS:
        for currency in _CURRENCIES:
            ending = f"_{currency.lower()}{suffix}"
            if column.endswith(ending) and _ID.fullmatch(
                stream := column[: -len(ending)]
            ):
                return stream, currency, unit
    raise ValueError(f"Unsupported revenue heading {column!r}.")


def _revenue_headings(header: list[str]) -> dict[str, tuple[str, str, RevenueUnit]]:
    columns = _data_columns(header)
    headings = {column: _heading(column) for column in columns}
    if not headings:
        raise ValueError("Supply at least one revenue column.")
    if len({currency for _, currency, _ in headings.values()}) != 1:
        raise ValueError("Use one revenue currency per file.")
    if len({stream for stream, _, _ in headings.values()}) != len(headings):
        raise ValueError("Each revenue stream must use exactly one heading.")
    return headings


def _revenue_from_bytes(data: bytes, source: str) -> tuple[RevenueSchedule, ...]:
    try:
        contents = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source}: expected UTF-8 CSV data.") from exc
    rows = csv.reader(io.StringIO(contents, newline=""), strict=True)
    try:
        header = next(rows, [])
        headings = _revenue_headings(header)
        columns = list(headings)
        basis = None
        legacy_years = set()
        values: dict[str, dict[int, float]] = {column: {} for column in columns}
        for year, row, basis in _annual_rows(rows, header):
            _calendar_year(year, "year")
            if basis[2] and (legacy := row.get("price_base_year", "").strip()):
                legacy_years.add(legacy)
            for column in columns:
                if cell := row[column].strip():
                    values[column][year] = _price(cell, column, year)
        if basis is None:
            raise ValueError("The revenue file has no data rows.")
        schedules = []
        for column, (stream, currency, unit) in headings.items():
            schedule = RevenueSchedule(
                stream=stream,
                currency=currency,
                unit=unit,
                values=values[column],
                price_basis=basis[0],
                price_base_year=basis[1],
                price_base_date=basis[2],
                source=source,
            )
            object.__setattr__(
                schedule,
                "_year_precedence",
                _legacy_year_precedence(legacy_years, basis[1]),
            )
            schedules.append(schedule)
        return tuple(schedules)
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{source} (line {rows.line_num}): {exc}") from exc


def load_revenue_schedules(path: str | Path) -> tuple[RevenueSchedule, ...]:
    r"""Read named annual gross receipts or market profit from a wide UTF-8 CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        File with year, price_basis, and at least one of price_base_date or
        price_base_year. Value headings use <stream>_<currency>, optionally
        ending in _per_mwh or _per_kw_year. Use lower-case currency codes and
        one currency and basis per file. Market profit accepts exactly one
        of market_profit_gbp, market_profit_gbp_per_mwh or
        market_profit_gbp_per_installed_mw_year. A blank value supplies no
        entry. Use zero for a declared zero margin.

    Returns
    -------
    tuple of RevenueSchedule
        Schedules in column order. Pass them as PortfolioEntry.revenue_schedules
        with named stream definitions.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If the headings, basis, currency, years or values are invalid.

    Notes
    -----
    A valid real base month takes precedence over a legacy base year.
    Nominal inputs omit base values. The project validates eligible-year
    coverage and applies any needed conversion when valuing receipts.
    Market profit covers every operating year, in place of gross energy
    receipts and the matching fuel and carbon emissions costs in the DCF.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "services.csv"
    ...     _ = path.write_text("year,price_basis,price_base_year,ancillary_gbp\n"
    ...                         "2027,nominal,,500000\n", encoding="utf-8")
    ...     (schedule,) = load_revenue_schedules(path)
    >>> schedule.values
    {2027: 500000.0}
    """
    source = Path(path)
    return _revenue_from_bytes(source.read_bytes(), str(source))


def _normalize_receipt(
    schedule: RevenueSchedule,
    cash: dict[int, float],
    project: DCFProject,
    target_year: int | None,
    annual_inflation: float | None,
    timeline: Timeline | None,
    *,
    settlement_dates: Mapping[int, date] | None = None,
) -> tuple[dict[int, float], dict]:
    if schedule.currency != project.currency:
        raise ValueError("Revenue currency must match dcf.currency.")
    base_date = schedule.price_base_date
    source_year = schedule.price_base_year
    if base_date is not None and timeline is None:
        raise ValueError("Revenue price_base_date requires dated project NPV.")
    factors = dict.fromkeys(cash, 1.0)
    cpi: dict = {}
    effective_date = None
    reason = "explicit_year" if source_year is not None else "nominal_no_uplift"
    if timeline is not None and source_year is not None:
        effective_date = base_date or f"{source_year:04d}-12"
        reason = "explicit_month" if base_date else "year_to_december"
        factors, cpi = _dated_factors(cash, effective_date, timeline, settlement_dates)
    elif schedule.price_basis != project.cash_flow_basis or source_year != target_year:
        if project.currency != "GBP" or annual_inflation is None:
            raise ValueError(
                "Revenue basis conversion requires a GBP annual inflation rate."
            )
        if source_year is None:
            reason = "nominal_to_real"
        factors = _annual_factors(cash, annual_inflation, source_year, target_year)
    normalized = {}
    for year, value in cash.items():
        factor = _finite(factors[year], f"Revenue price factor in {year}")
        converted = _finite(value * factor, f"Converted revenue in {year}")
        if factor <= 0 or (value != 0 and converted == 0):
            raise ValueError(
                f"Revenue conversion in {year} is outside the supported range."
            )
        normalized[year] = converted

    precedence = schedule._year_precedence
    return normalized, {
        "currency": schedule.currency,
        "unit": schedule.unit,
        "price_basis": schedule.price_basis,
        "price_base_year": source_year,
        "price_base_date": base_date,
        "effective_price_base_month": effective_date,
        "reason": reason,
        "ignored_legacy_years": list(precedence.ignored_years),
        "ignored_invalid_legacy_year": precedence.ignored_invalid_year,
        "applied_multipliers": {str(year): factor for year, factor in factors.items()},
        **cpi,
    }


def _annual_factors(
    cash: dict[int, float],
    annual_inflation: float,
    source_year: int | None,
    target_year: int | None,
) -> dict[int, float]:
    rate = _finite(annual_inflation, "Annual revenue inflation")
    if rate <= -1:
        raise ValueError("Annual revenue inflation must be greater than -100%.")
    factors = {}
    for year in cash:
        start = source_year if source_year is not None else year
        end = target_year if target_year is not None else year
        try:
            factors[year] = (1 + rate) ** (end - start)
        except OverflowError as exc:
            raise ValueError(f"Invalid revenue price factor for {year}.") from exc
    return factors


def _dated_factors(
    cash: dict[int, float],
    effective_date: str,
    timeline: Timeline,
    settlement_dates: Mapping[int, date] | None,
) -> tuple[dict[int, float], dict]:
    if not timeline.indexed:
        raise ValueError("Real dated revenue requires a CPI path.")
    base = month(effective_date)
    dates = settlement_dates or {}
    payments = {
        year: date_month(
            dates[year]
            if year in dates
            else financial_period(year, timeline.year_end).end
        )
        for year in cash
    }
    points = {base, *payments.values()}
    levels = inflation_levels(
        points, actuals=timeline.actuals, forecast=timeline.forecast
    )
    actuals = timeline.actuals
    cutoff = (
        max(map(month, actuals["months"])) if isinstance(actuals, Mapping) else None
    )
    anchor = min(points) if cutoff is None else None
    return (
        {year: levels[point] / levels[base] for year, point in payments.items()},
        {
            "base_cpi": levels[base],
            "base_cpi_source": _cpi_source(base, cutoff, anchor),
            "payment_cpi": {
                str(year): levels[point] for year, point in payments.items()
            },
            "payment_cpi_source": {
                str(year): _cpi_source(point, cutoff, anchor)
                for year, point in payments.items()
            },
            "payment_months": {
                str(year): month_text(point) for year, point in payments.items()
            },
            "actuals_vintage": actuals.get("vintage")
            if isinstance(actuals, Mapping)
            else None,
        },
    )
