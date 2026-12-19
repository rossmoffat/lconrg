import math
from datetime import date, datetime

import pytest

from lconrg import FxCurrencies, FxQuote, FxRates

PAYMENT = date(2031, 6, 30)
CLOSE = date(2031, 7, 31)
CURRENCIES = FxCurrencies("EUR", "GBP", "USD")


@pytest.fixture
def rates():
    return FxRates(
        [
            FxQuote(PAYMENT, "EUR", "GBP", 0.85),
            FxQuote(PAYMENT, "GBP", "USD", 1.25),
            FxQuote(PAYMENT, "EUR", "USD", 1.0625),
            FxQuote(CLOSE, "EUR", "GBP", 0.90),
            FxQuote(CLOSE, "GBP", "USD", 1.20),
            FxQuote(CLOSE, "EUR", "USD", 1.08),
        ]
    )


@pytest.mark.parametrize("sign", [1, -1, 0])
def test_payment_closing_balance_and_noncash_remeasurement(rates, sign):
    payment = rates.payment(sign * 100, CURRENCIES, PAYMENT)
    closing = rates.closing_balance(sign * 100, CURRENCIES, CLOSE)
    assert (payment.on, closing.on) == (PAYMENT, CLOSE)
    assert payment.currencies == closing.currencies == CURRENCIES
    assert payment.transaction_amount == closing.transaction_amount == sign * 100
    assert (payment.functional_amount, payment.reporting_amount) == pytest.approx(
        (sign * 85, sign * 106.25), rel=1e-12, abs=1e-12
    )
    assert (closing.functional_amount, closing.reporting_amount) == pytest.approx(
        (sign * 90, sign * 108), rel=1e-12, abs=1e-12
    )
    assert rates.remeasurement(
        sign * 100, CURRENCIES, CLOSE, carrying_functional_amount=sign * 82
    ) == pytest.approx(sign * 8, rel=1e-12, abs=1e-12)


def test_explicit_quote_can_be_inverted_but_not_inferred_or_reused(rates):
    assert rates.convert(85, "GBP", "EUR", PAYMENT) == pytest.approx(100)
    with pytest.raises(ValueError, match="Missing EUR/GBP"):
        rates.convert(100, "EUR", "GBP", date(2031, 7, 1))

    incomplete = FxRates(
        [FxQuote(PAYMENT, "EUR", "GBP", 0.85), FxQuote(PAYMENT, "GBP", "USD", 1.25)]
    )
    with pytest.raises(ValueError, match="Missing EUR/USD"):
        incomplete.convert(0, "EUR", "USD", PAYMENT)
    with pytest.raises(ValueError, match="Missing EUR/USD"):
        incomplete.payment(100, CURRENCIES, PAYMENT)


def test_remeasurement_needs_only_the_functional_leg():
    rates = FxRates([FxQuote(CLOSE, "EUR", "GBP", 0.90)])
    assert rates.remeasurement(
        100, CURRENCIES, CLOSE, carrying_functional_amount=82
    ) == pytest.approx(8)


def test_coincident_currency_roles_and_signed_zero():
    rates = FxRates([FxQuote(CLOSE, "EUR", "GBP", 0.90)])
    local = FxCurrencies("EUR", "EUR", "EUR")
    round_trip = FxCurrencies("EUR", "GBP", "EUR")
    local_payment = rates.payment(-0.0, local, CLOSE)
    assert math.copysign(1, local_payment.reporting_amount) == -1
    balance = rates.closing_balance(100, round_trip, CLOSE)
    assert balance.functional_amount == pytest.approx(90)
    assert balance.reporting_amount == 100


@pytest.mark.parametrize("factor", [1e-100, 1e100])
def test_reciprocals_and_cross_rates_use_relative_tolerance(factor):
    def quotes(relative_difference):
        return [
            FxQuote(CLOSE, "GBP", "EUR", 1.0 / factor),
            FxQuote(CLOSE, "USD", "GBP", 0.5),
            FxQuote(
                CLOSE, "USD", "EUR", 1.0 / (2 * factor * (1 + relative_difference))
            ),
        ]

    assert FxRates(quotes(5e-10)).rate("EUR", "GBP", CLOSE) == pytest.approx(
        factor, rel=1e-12, abs=0
    )
    with pytest.raises(ValueError, match="cross rates"):
        FxRates(quotes(2e-9))

    direct = FxQuote(CLOSE, "EUR", "GBP", factor)
    reverse = FxQuote(CLOSE, "GBP", "EUR", 1.0 / factor * (1 + 2e-9))
    with pytest.raises(ValueError, match="reciprocal"):
        FxRates([reverse, direct])
    with pytest.raises(ValueError, match="Duplicate"):
        FxRates([direct, direct])


def test_cross_rate_validation_covers_all_quote_orientations():
    with pytest.raises(ValueError, match="cross rates"):
        FxRates(
            [
                FxQuote(CLOSE, "EUR", "GBP", 1.0),
                FxQuote(CLOSE, "GBP", "USD", 1.0),
                FxQuote(CLOSE, "EUR", "USD", 1.0),
                FxQuote(CLOSE, "GBP", "EUR", 1.0000000008),
                FxQuote(CLOSE, "USD", "GBP", 1.0000000008),
            ]
        )


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), True, 1e-320])
def test_invalid_quote_rates(rate):
    with pytest.raises(ValueError, match="FX rate"):
        FxQuote(PAYMENT, "EUR", "GBP", rate)


def test_invalid_quote_direction_currency_and_dates():
    with pytest.raises(ValueError, match="distinct"):
        FxQuote(PAYMENT, "GBP", "GBP", 1)
    with pytest.raises(ValueError, match="Currency"):
        FxCurrencies("eur", "GBP", "USD")
    with pytest.raises(ValueError, match="date without a time"):
        FxQuote(datetime(2031, 7, 31), "EUR", "GBP", 1)
    with pytest.raises(ValueError, match="date without a time"):
        FxRates([]).rate("GBP", "GBP", datetime(2031, 7, 31))


def test_nonfinite_amounts_and_unrepresentable_results(rates):
    with pytest.raises(ValueError, match="FX amount"):
        rates.convert(float("nan"), "EUR", "GBP", PAYMENT)
    with pytest.raises(ValueError, match="Converted amount"):
        rates.convert(1.7e308, "GBP", "USD", PAYMENT)
    with pytest.raises(ValueError, match="Functional carrying amount"):
        rates.remeasurement(
            100, CURRENCIES, CLOSE, carrying_functional_amount=float("inf")
        )
    tiny = FxRates([FxQuote(CLOSE, "EUR", "GBP", 1e-300)])
    with pytest.raises(ValueError, match="too small"):
        tiny.convert(1e-300, "EUR", "GBP", CLOSE)
