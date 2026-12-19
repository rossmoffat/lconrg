"""Check account roll-forwards and integrity of dated cash postings."""

from dataclasses import replace
from datetime import date, datetime

import pytest

from lconrg import CashAccount, CashPosting, reconcile_cash

START = date(2031, 1, 1)
END = date(2031, 1, 31)
GB_CASH = CashAccount("GB", "cash", "GBP")
GB_RESERVE = CashAccount("GB", "reserve", "USD")
IE_CASH = CashAccount("IE", "cash", "EUR")
IE_RESERVE = CashAccount("IE", "reserve", "EUR")


def test_independent_multi_currency_roll_forward() -> None:
    """Match the independently calculated January receipts, uses and closes."""
    opening = {IE_CASH: 20_000, GB_CASH: 100_000, GB_RESERVE: 40_000, IE_RESERVE: -50}
    postings = [
        CashPosting("receipt", GB_CASH, START, 30_000),
        CashPosting(
            "supplier", IE_CASH, date(2031, 1, 5), -7_000, accrual_id="supplier-1"
        ),
        CashPosting("gb-out", GB_CASH, date(2031, 1, 10), -20_000, transfer_id="fx-1"),
        CashPosting("ie-in", IE_CASH, date(2031, 1, 10), 24_000, transfer_id="fx-1"),
        CashPosting(
            "gb-usd-out", GB_CASH, date(2031, 1, 18), -8_000, transfer_id="fx-2"
        ),
        CashPosting(
            "gb-usd-in", GB_RESERVE, date(2031, 1, 18), 10_000, transfer_id="fx-2"
        ),
        CashPosting("reserve-use", GB_RESERVE, END, -12_500),
    ]
    balances = reconcile_cash(opening, reversed(postings), start=START, end=END)
    assert [
        (
            b.account,
            b.opening_minor,
            b.receipts_minor,
            b.payments_minor,
            b.closing_minor,
        )
        for b in balances
    ] == [
        (GB_CASH, 100_000, 30_000, 28_000, 102_000),
        (GB_RESERVE, 40_000, 10_000, 12_500, 37_500),
        (IE_CASH, 20_000, 24_000, 7_000, 37_000),
        (IE_RESERVE, -50, 0, 0, -50),
    ]

    mid = date(2031, 1, 15)
    first = reconcile_cash(opening, postings[:4], start=START, end=mid)
    second = reconcile_cash(
        {b.account: b.closing_minor for b in first},
        postings[4:],
        start=date(2031, 1, 16),
        end=END,
    )
    assert [b.closing_minor for b in second] == [b.closing_minor for b in balances]


def test_same_currency_transfer_preserves_native_total_exactly() -> None:
    """Reconcile internal gross flows even above binary float precision."""
    moved = 10**18 + 1
    postings = [
        CashPosting("pay", IE_CASH, START, -moved, transfer_id="fund"),
        CashPosting("receive", IE_RESERVE, START, moved, transfer_id="fund"),
    ]
    cash, reserve = reconcile_cash(
        {IE_CASH: moved + 9, IE_RESERVE: 0}, postings, start=START, end=START
    )
    assert (cash.payments_minor, reserve.receipts_minor) == (moved, moved)
    assert (cash.closing_minor, reserve.closing_minor) == (9, moved)


def test_duplicate_posting_id_is_global_and_settlements_are_entity_scoped() -> None:
    """Use matching invoice IDs across entities and reject repeated settlements."""
    gb = CashPosting("gb", GB_CASH, START, -5, accrual_id="invoice")
    ie = CashPosting("ie", IE_CASH, END, -5, accrual_id="invoice")
    opening = {GB_CASH: 0, IE_CASH: 0, IE_RESERVE: 0}
    assert [
        b.closing_minor for b in reconcile_cash(opening, [gb, ie], start=START, end=END)
    ] == [-5, -5, 0]
    with pytest.raises(ValueError, match="Duplicate posting"):
        reconcile_cash(
            opening, [gb, replace(ie, posting_id="gb")], start=START, end=END
        )
    with pytest.raises(ValueError, match="Duplicate settlement.*invoice.*IE"):
        duplicate = replace(ie, posting_id="again", account=IE_RESERVE, on=START)
        reconcile_cash(opening, [ie, duplicate], start=START, end=END)


@pytest.mark.parametrize("on", [date(2030, 12, 31), date(2031, 2, 1)])
def test_outside_period_raises(on: date) -> None:
    """Reject rows outside the requested window rather than losing cash silently."""
    with pytest.raises(ValueError, match="outside the period"):
        reconcile_cash(
            {GB_CASH: 0},
            [CashPosting("payment", GB_CASH, on, -1)],
            start=START,
            end=END,
        )


def test_openings_and_period_must_be_explicit() -> None:
    """Reject undeclared accounts, invalid balances and invalid period bounds."""
    with pytest.raises(ValueError, match="No opening balance"):
        reconcile_cash({}, [CashPosting("a", GB_CASH, START, 1)], start=START, end=END)
    with pytest.raises(ValueError, match="Opening balance keys"):
        reconcile_cash({"GBP": 1}, [], start=START, end=END)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="integer"):
        reconcile_cash({GB_CASH: True}, [], start=START, end=END)
    with pytest.raises(ValueError, match="precedes"):
        reconcile_cash({}, [], start=END, end=START)
    with pytest.raises(ValueError, match="Period start"):
        reconcile_cash({}, [], start=datetime(2031, 1, 1), end=END)


def test_transfer_leg_count() -> None:
    """Require precisely two separately identified transfer postings."""
    pay = CashPosting("pay", GB_CASH, START, -5, transfer_id="pair")
    receive = CashPosting("receive", IE_CASH, START, 5, transfer_id="pair")
    opening = {GB_CASH: 0, IE_CASH: 0, IE_RESERVE: 0}
    for entries in ([pay], [pay, receive, replace(receive, posting_id="extra")]):
        with pytest.raises(ValueError, match="pair.*exactly two"):
            reconcile_cash(opening, entries, start=START, end=END)
    assert (
        reconcile_cash(opening, [pay, receive], start=START, end=END)[1].closing_minor
        == 5
    )


def test_invalid_transfer_pairs() -> None:
    """Check settlement date, accounts, signs and native-currency conservation."""
    pay = CashPosting("pay", IE_CASH, START, -5, transfer_id="pair")
    receive = CashPosting("receive", IE_RESERVE, START, 5, transfer_id="pair")
    opening = {IE_CASH: 0, IE_RESERVE: 0}
    for bad in (
        replace(receive, account=IE_CASH),
        replace(receive, on=END),
        replace(receive, amount_minor=-5),
    ):
        with pytest.raises(ValueError, match="opposite signs"):
            reconcile_cash(opening, [pay, bad], start=START, end=END)
    with pytest.raises(ValueError, match="does not balance"):
        reconcile_cash(
            opening, [pay, replace(receive, amount_minor=4)], start=START, end=END
        )


@pytest.mark.parametrize("amount", [True, 1.5, float("inf")])
def test_minor_amount_requires_integer(amount: float) -> None:
    """Reject booleans and floating-point money rather than rounding."""
    with pytest.raises(ValueError, match="integer"):
        CashPosting("p", GB_CASH, START, amount)  # type: ignore[arg-type]


def test_posting_metadata() -> None:
    """Reject unusable identifiers, dates, links and zero movements."""
    with pytest.raises(ValueError, match="Currency"):
        CashAccount("GB", "cash", "JPY")
    with pytest.raises(ValueError, match="Entity ID"):
        CashAccount(" ", "cash", "GBP")
    with pytest.raises(ValueError, match="Posting ID"):
        CashPosting("", GB_CASH, START, 1)
    with pytest.raises(ValueError, match="Settlement date"):
        CashPosting("p", GB_CASH, datetime(2031, 1, 1), 1)
    with pytest.raises(ValueError, match="nonzero"):
        CashPosting("p", GB_CASH, START, 0)
    with pytest.raises(ValueError, match="cannot settle"):
        CashPosting("p", GB_CASH, START, 1, accrual_id="i", transfer_id="t")
