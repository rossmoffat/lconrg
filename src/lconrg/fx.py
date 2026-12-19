"""Dated foreign exchange for payments, closing balances and remeasurement."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from itertools import permutations
from math import isclose, isfinite
from numbers import Real

from .dated import _require_date

_CURRENCIES = ("GBP", "EUR", "USD")
_RATE_REL_TOL = 1e-9


def _require_currency(value: str) -> None:
    if not isinstance(value, str) or value not in _CURRENCIES:
        raise ValueError(f"Currency must be one of {', '.join(_CURRENCIES)}.")


def _finite(value: float, label: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


@dataclass(frozen=True, slots=True)
class FxQuote:
    """A rate in target currency units per source currency unit on a date."""

    on: date
    source: str
    target: str
    rate: float

    def __post_init__(self) -> None:
        """Validate the date, direction and rate, including its reciprocal."""
        _require_date(self.on, "Quote date")
        _require_currency(self.source)
        _require_currency(self.target)
        if self.source == self.target:
            raise ValueError(
                "An FX quote requires distinct source and target currencies."
            )
        rate = _finite(self.rate, "FX rate")
        if rate <= 0 or not isfinite(1.0 / rate):
            raise ValueError("FX rate and its reciprocal must be positive and finite.")
        object.__setattr__(self, "rate", rate)


@dataclass(frozen=True, slots=True)
class FxCurrencies:
    """Currency of the original amount, entity accounts and presentation."""

    transaction: str
    functional: str
    reporting: str

    def __post_init__(self) -> None:
        """Require supported currency codes for all three roles."""
        for currency in (self.transaction, self.functional, self.reporting):
            _require_currency(currency)


@dataclass(frozen=True, slots=True)
class FxValuation:
    """Signed amounts in major currency units on the given FX date."""

    on: date
    currencies: FxCurrencies
    transaction_amount: float
    functional_amount: float
    reporting_amount: float


def _quoted_rate(
    rates: Mapping[tuple[str, str], float], source: str, target: str
) -> float | None:
    direct = rates.get((source, target))
    if direct is not None:
        return direct
    inverse = rates.get((target, source))
    return 1.0 / inverse if inverse is not None else None


def _validate_rates(on: date, rates: Mapping[tuple[str, str], float]) -> None:
    for (source, target), rate in rates.items():
        reverse = rates.get((target, source))
        if reverse is not None and not isclose(
            rate, 1.0 / reverse, rel_tol=_RATE_REL_TOL
        ):
            raise ValueError(
                f"Inconsistent {source}/{target} reciprocal rates on {on}."
            )

    for source, via, target in permutations(_CURRENCIES):
        first = _quoted_rate(rates, source, via)
        second = _quoted_rate(rates, via, target)
        direct = _quoted_rate(rates, source, target)
        if (
            first is not None
            and second is not None
            and direct is not None
            and not isclose(first * second, direct, rel_tol=_RATE_REL_TOL)
        ):
            raise ValueError(
                f"Inconsistent GBP/EUR/USD cross rates on {on} "
                f"({source} to {target} via {via})."
            )


class FxRates:
    """Validate supplied daily quotes and use only exact-date rates.

    A directly supplied quote takes precedence over its reciprocal. Duplicate
    directions are rejected. Reciprocals and supplied GBP/EUR/USD triangles
    must agree within 1e-9 relative tolerance with zero absolute tolerance.
    """

    def __init__(self, quotes: Iterable[FxQuote]) -> None:
        """Index explicit quotes from the supplied iterable."""
        self._rates: dict[date, dict[tuple[str, str], float]] = {}
        for quote in quotes:
            daily = self._rates.setdefault(quote.on, {})
            pair = (quote.source, quote.target)
            if pair in daily:
                raise ValueError(
                    f"Duplicate {quote.source}/{quote.target} quote on {quote.on}."
                )
            daily[pair] = quote.rate
        for on, daily in self._rates.items():
            _validate_rates(on, daily)

    def rate(self, source: str, target: str, on: date) -> float:
        """Return the exact-date rate for a quoted pair, or 1 within a currency."""
        _require_date(on, "FX date")
        _require_currency(source)
        _require_currency(target)
        if source == target:
            return 1.0
        daily = self._rates.get(on, {})
        rate = _quoted_rate(daily, source, target)
        if rate is None:
            raise ValueError(f"Missing {source}/{target} FX quote on {on}.")
        return rate

    def convert(self, amount: float, source: str, target: str, on: date) -> float:
        """Convert a signed amount with an explicit quote or its reciprocal."""
        amount = _finite(amount, "FX amount")
        converted = _finite(amount * self.rate(source, target, on), "Converted amount")
        if amount and not converted:
            raise ValueError("Converted amount is too small to represent.")
        return converted

    def _value(self, amount: float, currencies: FxCurrencies, on: date) -> FxValuation:
        amount = _finite(amount, "FX amount")
        transaction, functional, reporting = (
            currencies.transaction,
            currencies.functional,
            currencies.reporting,
        )
        functional_amount = self.convert(amount, transaction, functional, on)
        if transaction == reporting:
            reporting_amount = amount
        else:
            if transaction != functional and functional != reporting:
                self.rate(transaction, reporting, on)
            reporting_amount = self.convert(
                functional_amount, functional, reporting, on
            )
        return FxValuation(on, currencies, amount, functional_amount, reporting_amount)

    def payment(
        self, amount: float, currencies: FxCurrencies, payment_date: date
    ) -> FxValuation:
        """Value signed cash at its settlement date in all three currencies."""
        return self._value(amount, currencies, payment_date)

    def closing_balance(
        self, amount: float, currencies: FxCurrencies, closing_date: date
    ) -> FxValuation:
        """Translate an open balance at the close without recording a payment."""
        return self._value(amount, currencies, closing_date)

    def remeasurement(
        self,
        amount: float,
        currencies: FxCurrencies,
        closing_date: date,
        *,
        carrying_functional_amount: float,
    ) -> float:
        """Return the signed noncash change in functional carrying amount."""
        carrying = _finite(carrying_functional_amount, "Functional carrying amount")
        closing = self.convert(
            amount, currencies.transaction, currencies.functional, closing_date
        )
        return _finite(closing - carrying, "Functional remeasurement")
