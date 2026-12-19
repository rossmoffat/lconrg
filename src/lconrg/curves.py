"""Currency-specific monthly CPI and dated discounting of signed payments."""

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from math import exp, fsum, isfinite, log1p
from types import MappingProxyType
from typing import Literal

from .dated import (
    CashflowDates,
    _extend_inflation_levels,
    _forecast_rate,
    _monthly_observations,
    _require_date,
    act_365f,
    date_month,
    month,
    month_text,
)
from .fx import FxCurrencies, FxRates, FxValuation, _finite, _require_currency

PriceBasis = Literal["real", "nominal"]


def _require_basis(basis: PriceBasis) -> None:
    if basis not in ("real", "nominal"):
        raise ValueError("Price basis must be real or nominal.")


def _positive_factor(value: float, label: str) -> float:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite.")
    return value


@dataclass(frozen=True, slots=True)
class InflationCurve:
    """A pinned monthly CPI series and optional calendar-year annual forecast."""

    currency: str
    source: str
    vintage: str
    months: Mapping[str, float]
    forecast: float | Mapping[int, float] | None = None
    _actuals: Mapping[int, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Snapshot contiguous positive observations and validate supplied rates."""
        _require_currency(self.currency)
        for label, value in (("source", self.source), ("vintage", self.vintage)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"CPI {label} must be a nonempty string.")
        actuals = _monthly_observations(self.months)
        object.__setattr__(
            self,
            "months",
            MappingProxyType({month_text(k): v for k, v in actuals.items()}),
        )
        object.__setattr__(self, "_actuals", MappingProxyType(actuals))
        forecast = self.forecast
        if isinstance(forecast, Mapping):
            rates: dict[int, float] = {}
            for year in forecast:
                if type(year) is not int or not 1799 <= year <= 2401:
                    raise ValueError("Forecast years must be integers in 1799–2401.")
                rates[year] = _forecast_rate(forecast, year)
            object.__setattr__(self, "forecast", MappingProxyType(rates))
        elif forecast is not None:
            rate = _finite(forecast, "Inflation forecast rate")
            if rate <= -1:
                raise ValueError("Inflation forecast rates must be greater than -100%.")
            object.__setattr__(self, "forecast", rate)

    def factor(self, base_month: str, target_month: str) -> float:
        """Return target/base CPI without backfilling or bridging gaps."""
        base, target = month(base_month), month(target_month)
        if min(base, target) < min(self._actuals):
            raise ValueError(
                f"CPI actuals do not cover {month_text(min(base, target))}."
            )
        levels = dict(self._actuals)
        _extend_inflation_levels(levels, max(base, target), self.forecast)
        return _positive_factor(levels[target] / levels[base], "CPI factor")


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    """A currency and price basis with dated effective annual forward rates."""

    currency: str
    basis: PriceBasis
    rates: Mapping[date, float]
    _knots: tuple[date, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Snapshot the rates and reject invalid boundaries and hurdles."""
        _require_currency(self.currency)
        _require_basis(self.basis)
        if not isinstance(self.rates, Mapping) or not self.rates:
            raise ValueError("At least one dated discount rate is required.")
        rates = {}
        for starts_on, rate in self.rates.items():
            _require_date(starts_on, "Discount rate start")
            rate = _finite(rate, "Discount rate")
            if rate <= -1:
                raise ValueError("Discount rates must be greater than -100%.")
            rates[starts_on] = rate
        object.__setattr__(self, "rates", MappingProxyType(rates))
        object.__setattr__(self, "_knots", tuple(sorted(rates)))

    def factor(self, valuation_date: date, payment_date: date) -> float:
        """Return the signed ACT/365F discount weight through rate changes."""
        _require_date(valuation_date, "Valuation date")
        _require_date(payment_date, "Payment date")
        if valuation_date == payment_date:
            return 1.0
        start, end = sorted((valuation_date, payment_date))
        first = bisect_right(self._knots, start) - 1
        if first < 0:
            raise ValueError(f"Discount rates do not cover {start}.")
        last = bisect_left(self._knots, end)
        starts = (start, *self._knots[first + 1 : last])
        ends = (*starts[1:], end)
        log_growth = fsum(
            log1p(self.rates[knot]) * act_365f(left, right)
            for knot, left, right in zip(
                self._knots[first:last], starts, ends, strict=True
            )
        )
        try:
            factor = exp(log_growth if payment_date < valuation_date else -log_growth)
        except OverflowError as exc:
            raise ValueError("Discount factor must be positive and finite.") from exc
        return _positive_factor(factor, "Discount factor")


@dataclass(frozen=True, slots=True)
class PaymentAmount:
    """A signed source amount, real at a source month or nominal at settlement."""

    amount: float
    basis: PriceBasis
    price_base_month: str | None = None

    def __post_init__(self) -> None:
        """Keep source price dates exclusive to real amounts."""
        object.__setattr__(self, "amount", _finite(self.amount, "Payment amount"))
        _require_basis(self.basis)
        if self.basis == "real":
            month(self.price_base_month)
        elif self.price_base_month is not None:
            raise ValueError("A nominal payment cannot have a source price base month.")


@dataclass(frozen=True, slots=True)
class DiscountedPayment:
    """Nominal settlement values and reporting cash and PV in the hurdle basis."""

    nominal: FxValuation
    discount_basis: PriceBasis
    discount_basis_amount: float
    discount_factor: float
    present_value: float


def _cpi(
    curves: Mapping[str, InflationCurve], currency: str, base: str, target: str
) -> float:
    curve = curves.get(currency)
    if curve is None or curve.currency != currency:
        raise ValueError(f"A {currency} CPI curve is required.")
    return curve.factor(base, target)


def _scale(amount: float, factor: float, label: str) -> float:
    result = _finite(amount * factor, label)
    if amount and not result:
        raise ValueError(f"{label} is too small to represent.")
    return result


def discount_payment(
    payment: PaymentAmount,
    dates: CashflowDates,
    currencies: FxCurrencies,
    fx: FxRates,
    discount: DiscountCurve,
    *,
    inflation: Mapping[str, InflationCurve] | None = None,
) -> DiscountedPayment:
    """Escalate real source cash once, translate nominal at settlement, and discount."""
    if discount.currency != currencies.reporting:
        raise ValueError("Discount currency must match the reporting currency.")
    curves = {} if inflation is None else inflation
    payment_month = month_text(date_month(dates.settlement_date))
    nominal_amount = payment.amount
    if payment.price_base_month is not None:
        factor = _cpi(
            curves, currencies.transaction, payment.price_base_month, payment_month
        )
        nominal_amount = _scale(nominal_amount, factor, "Nominal transaction amount")

    nominal = fx.payment(nominal_amount, currencies, dates.settlement_date)
    cash = nominal.reporting_amount
    if discount.basis == "real":
        valuation_month = month_text(date_month(dates.valuation_date))
        factor = _cpi(curves, currencies.reporting, payment_month, valuation_month)
        cash = _scale(cash, factor, "Real reporting amount")

    weight = discount.factor(dates.valuation_date, dates.settlement_date)
    return DiscountedPayment(
        nominal, discount.basis, cash, weight, _scale(cash, weight, "Present value")
    )
