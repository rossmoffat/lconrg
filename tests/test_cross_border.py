from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal

import pytest

from lconrg import (
    CrossBorderPeriod,
    DebtPeriod,
    FxForward,
    FxQuote,
    settle_cross_border,
)

_OPEN = date(2026, 3, 31)
_FIRST = date(2026, 7, 15)
_SECOND = date(2027, 1, 2)


def _debt(**overrides):
    row = DebtPeriod(
        start=_OPEN,
        end=_FIRST,
        opening_minor=10,
        draws_minor=0,
        capitalised_interest_minor=0,
        cash_interest_minor=1,
        scheduled_principal_minor=1,
        balloon_minor=0,
        upfront_fee_minor=0,
        commitment_fee_minor=0,
        cash_fees_minor=0,
        undrawn_minor=0,
    )
    return replace(row, **overrides)


def _quote(on=_FIRST, rate=1.0):
    return FxQuote(on, "USD", "EUR", rate)


def test_cash_restrictions_and_fx_legs_round_independently():
    inputs = CrossBorderPeriod(
        _debt(),
        _quote(rate=0.5),
        8,
        fx_forward=FxForward(1, _quote(rate=0.5)),
        collateral_cash_minor=1,
        trapped_cash_floor_minor=2,
        dividend_request_minor=14,
        repatriation_limit_minor=10,
        dividend_withholding_rate=Decimal("0.5"),
    )
    (row,) = settle_cross_border(
        [inputs],
        opening_spot=_quote(_OPEN, 0.55),
        opening_debt_minor=10,
        opening_collateral_minor=1,
    )

    assert (row.on, row.debt_currency, row.functional_currency) == (
        _FIRST,
        "USD",
        "EUR",
    )
    assert row.period.debt.closing_minor == 9
    assert row.forward_debt_currency_minor == row.spot_debt_currency_minor == 1
    assert row.forward_cash_minor == row.spot_cash_minor == 1
    assert (
        row.unhedged_debt_service_minor
        == row.swap_adjusted_spot_debt_service_minor
        == 1
    )
    assert row.debt_service_cash_minor == 2
    assert row.noncash_fx_expense_minor == -1
    assert row.cash_before_dividends_minor == 7
    assert row.closing_collateral_minor == 0
    assert row.trapped_cash_minor == row.closing_cash_minor == 2
    assert row.dividend_restricted_by_limit_minor == 4
    assert row.dividend_unfunded_minor == 3
    assert row.dividend_restricted_by_trapped_cash_minor == 2
    assert row.gross_dividend_minor == 5
    assert row.dividend_withholding_minor == 3
    assert row.net_dividend_minor == 2
    assert row.funding_shortfall_minor == 0


def test_shortfall_carries_with_cash_fees_and_signed_swap():
    first = CrossBorderPeriod(
        _debt(
            opening_minor=100,
            scheduled_principal_minor=17,
            prepayments_minor=3,
            cash_interest_minor=5,
            upfront_fee_minor=1,
            commitment_fee_minor=2,
            cash_fees_minor=3,
        ),
        _quote(),
        -10,
        collateral_cash_minor=-5,
        dividend_request_minor=30,
        interest_swap_minor=-4,
    )
    second = CrossBorderPeriod(
        _debt(
            start=_FIRST,
            end=_SECOND,
            opening_minor=80,
            cash_interest_minor=4,
            scheduled_principal_minor=0,
            balloon_minor=80,
        ),
        _quote(_SECOND, 1.2),
        145,
        interest_swap_minor=4,
        collateral_cash_minor=5,
        dividend_request_minor=20,
        repatriation_limit_minor=0,
    )
    opening_spot = _quote(_OPEN, 0.9)
    one, two = settle_cross_border(
        [first, second],
        opening_spot=opening_spot,
        opening_debt_minor=100,
        opening_cash_minor=10,
    )

    assert one.unhedged_debt_service_minor == 31
    assert one.spot_debt_currency_minor == 35
    assert one.spot_cash_minor == 35
    assert one.closing_cash_minor == -40
    assert one.closing_collateral_minor == 5
    assert one.funding_shortfall_minor == 40
    assert one.noncash_fx_expense_minor == 10
    assert one.gross_dividend_minor == one.dividend_withholding_minor == 0
    assert one.dividend_unfunded_minor == 30
    assert two.opening_cash_minor == -40
    assert two.spot_debt_currency_minor == 80
    assert two.spot_cash_minor == 96
    assert two.closing_cash_minor == 14
    assert two.closing_collateral_minor == 0
    assert two.funding_shortfall_minor == 0
    assert two.noncash_fx_expense_minor == 16
    assert two.gross_dividend_minor == 0
    assert two.dividend_restricted_by_limit_minor == 20
    assert two.period.debt.closing_minor == 0
    assert settle_cross_border(
        [second],
        opening_spot=first.spot,
        opening_debt_minor=one.period.debt.closing_minor,
        opening_cash_minor=one.closing_cash_minor,
        opening_collateral_minor=one.closing_collateral_minor,
    ) == (two,)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"draws_minor": 1}, "draws, capitalisation and refinancing"),
        ({"capitalised_interest_minor": 1}, "draws, capitalisation and refinancing"),
        ({"refinancing_draws_minor": 1}, "draws, capitalisation and refinancing"),
        ({"refinancing_repayments_minor": 1}, "draws, capitalisation and refinancing"),
        ({"scheduled_principal_minor": 11}, "exceeds opening debt"),
        ({"cash_interest_minor": -1}, "nonnegative"),
        ({"cash_fees_minor": True}, "integer number of minor units"),
        ({"start": _FIRST}, "end must follow its start"),
        ({"start": datetime(2026, 3, 31)}, "Debt period start"),
    ],
)
def test_rejects_unsupported_or_impossible_debt_period(changes, message):
    with pytest.raises(ValueError, match=message):
        CrossBorderPeriod(_debt(**changes), _quote(), 0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"interest_swap_minor": 3}, "exceed debt service"),
        (
            {"interest_swap_minor": 1, "fx_forward": FxForward(2, _quote())},
            "exceed debt service",
        ),
        ({"fx_forward": FxForward(1, _quote(_SECOND))}, "spot date and direction"),
        (
            {"fx_forward": FxForward(1, FxQuote(_FIRST, "EUR", "USD", 1))},
            "spot date and direction",
        ),
        ({"collateral_cash_minor": 1.5}, "integer number of minor units"),
        ({"trapped_cash_floor_minor": -1}, "nonnegative"),
        ({"dividend_request_minor": True}, "integer number of minor units"),
        ({"repatriation_limit_minor": -1}, "nonnegative"),
        ({"dividend_withholding_rate": Decimal("NaN")}, "zero to one"),
        ({"dividend_withholding_rate": 1.1}, "zero to one"),
    ],
)
def test_rejects_unsupported_contractual_inputs(changes, message):
    with pytest.raises(ValueError, match=message):
        CrossBorderPeriod(_debt(), _quote(), 0, **changes)


def test_requires_continuous_debt_and_consistent_fx_and_collateral():
    row = CrossBorderPeriod(_debt(), _quote(), 0, collateral_cash_minor=1)
    wrong_direction = replace(row, spot=FxQuote(_FIRST, "EUR", "USD", 1))

    with pytest.raises(ValueError, match="debt end date"):
        replace(row, spot=_quote(_SECOND))
    with pytest.raises(ValueError, match="exceeds the opening collateral"):
        settle_cross_border([row], opening_spot=_quote(_OPEN), opening_debt_minor=10)
    with pytest.raises(ValueError, match="preceding date and balance"):
        settle_cross_border([row], opening_spot=_quote(_OPEN), opening_debt_minor=9)
    with pytest.raises(ValueError, match="preceding date and balance"):
        settle_cross_border([row], opening_spot=_quote(_FIRST), opening_debt_minor=10)
    with pytest.raises(ValueError, match="opening currency pair"):
        settle_cross_border(
            [wrong_direction], opening_spot=_quote(_OPEN), opening_debt_minor=10
        )


def test_requires_positive_fx_forward_purchase():
    with pytest.raises(ValueError, match="purchase must be positive"):
        FxForward(0, _quote())
