from dataclasses import replace
from datetime import date, datetime
from fractions import Fraction

import pytest

from lconrg import (
    CashAccount,
    DebtMovement,
    DividendPayment,
    GroupAccount,
    GroupDebt,
    GroupEntity,
    GroupOwnership,
    OwnershipInterest,
    ReserveDeposit,
    settle_group_funding,
)

JUN28 = date(2030, 6, 28)
JUN29 = date(2030, 6, 29)
JUN30 = date(2030, 6, 30)
JUL1 = date(2030, 7, 1)
JUL2 = date(2030, 7, 2)
JUL3 = date(2030, 7, 3)
HOLDCO = GroupEntity("H", "holding_company", "GBP")
JV = GroupEntity("J", "joint_venture", "EUR")
OTHER = GroupEntity("O", "company", "USD")
H_FREE = CashAccount("H", "free", "GBP")
J_FREE = CashAccount("J", "free", "GBP")
J_RESERVE = CashAccount("J", "reserve", "GBP")
ACCOUNTS = (
    GroupAccount(H_FREE, 100),
    GroupAccount(J_FREE, 10),
    GroupAccount(J_RESERVE, 70, True),
)
DEBTS = (GroupDebt("bank", "H", "GBP"), GroupDebt("loan", "J", "GBP", lender_id="H"))
JUNE_INTEREST = OwnershipInterest("H", "J", Fraction(3, 5), JUN28, JUL1, "joint")
JULY_INTEREST = OwnershipInterest("H", "J", Fraction(2, 5), JUL1, control="joint")
OWNERSHIP = GroupOwnership((HOLDCO, JV, OTHER), (JUNE_INTEREST, JULY_INTEREST))
EVENTS = (
    DebtMovement("bank-draw", JUN28, "bank", "draw", H_FREE, 50),
    DebtMovement("advance", JUN29, "loan", "draw", J_FREE, 90, H_FREE),
    DebtMovement("interest", JUN30, "loan", "interest", J_FREE, 3, H_FREE),
    DebtMovement("repay", JUL1, "loan", "principal", J_FREE, 20, H_FREE),
    DividendPayment("dividend", JUL2, JUL1, J_FREE, H_FREE, 12),
)


def settle(events=EVENTS, *, accounts=ACCOUNTS, debts=DEBTS, ownership=OWNERSHIP):
    return settle_group_funding(
        ownership, accounts, debts, events, start=JUN28, end=JUL3
    )


def test_two_entity_cash_reference():
    assert OWNERSHIP.interests_at(JUN30) == (JUNE_INTEREST,)
    assert OWNERSHIP.interests_at(JUL1) == (JULY_INTEREST,)
    assert OWNERSHIP.interests_at(date(2030, 6, 27)) == ()
    for length, (holdco, joint_venture) in enumerate(
        ((150, 10), (60, 100), (63, 97), (83, 77), (95, 65)), 1
    ):
        result = settle(EVENTS[:length])
        assert {row.account: row.closing_minor for row in result.cash} == {
            H_FREE: holdco,
            J_FREE: joint_venture,
            J_RESERVE: 70,
        }
    assert sum(row.closing_minor for row in result.cash) == 230 == 180 + 50
    assert {row.debt.debt_id: row.closing_principal_minor for row in result.debt} == {
        "bank": 50,
        "loan": 70,
    }
    assert len(result.postings) == 9
    assert result.postings[0].account == H_FREE
    assert result.postings[0].amount_minor == 50
    assert result.postings[0].transfer_id is None
    total = 0
    for settlement in result.settlements[1:]:
        outgoing, incoming = settlement.postings
        event = settlement.event
        assert outgoing.on == incoming.on == event.on
        assert outgoing.transfer_id == incoming.transfer_id == event.event_id
        assert outgoing.account.currency == incoming.account.currency == "GBP"
        assert (outgoing.amount_minor, incoming.amount_minor) == (
            -event.amount_minor,
            event.amount_minor,
        )
        assert outgoing.account.entity_id != incoming.account.entity_id
        total += incoming.amount_minor
    assert total == 125
    _, loan, interest, repayment, dividend = result.settlements
    assert [
        tuple(p.account for p in row.postings)
        for row in (loan, interest, repayment, dividend)
    ] == [
        (H_FREE, J_FREE),
        (J_FREE, H_FREE),
        (J_FREE, H_FREE),
        (J_FREE, H_FREE),
    ]


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (
            DebtMovement("too-large", JUL3, "loan", "draw", J_FREE, 96, H_FREE),
            "Insufficient cash",
        ),
        (
            DividendPayment("too-large", JUL3, JUL1, J_FREE, H_FREE, 66),
            "Insufficient cash",
        ),
        (
            DividendPayment("reserve-div", JUL3, JUL1, J_RESERVE, H_FREE, 1),
            "restricted account",
        ),
        (
            DebtMovement("other-entity", JUL3, "loan", "draw", J_FREE, 1, J_RESERVE),
            "Wrong lender",
        ),
        (
            DebtMovement("overpay", JUL3, "loan", "principal", J_FREE, 71, H_FREE),
            "exceeds principal",
        ),
        (
            DebtMovement("wrong-borrower", JUL3, "loan", "draw", H_FREE, 1, H_FREE),
            "Wrong borrower",
        ),
        (
            DebtMovement("unknown-debt", JUL3, "other", "draw", H_FREE, 1),
            "No declared debt",
        ),
        (
            DebtMovement(
                "external-two-leg", JUL3, "bank", "principal", H_FREE, 1, J_FREE
            ),
            "External debt",
        ),
        (
            DebtMovement("missing-lender", JUL3, "loan", "interest", J_FREE, 1),
            "Wrong lender",
        ),
        (
            DividendPayment("unowned", JUL3, date(2030, 6, 27), J_FREE, H_FREE, 1),
            "direct owner",
        ),
        (
            DividendPayment(
                "wrong-currency", JUL3, JUL1, J_FREE, CashAccount("H", "free", "EUR"), 1
            ),
            "same native currency",
        ),
        (
            DividendPayment(
                "undeclared", JUL3, JUL1, J_FREE, CashAccount("H", "other", "GBP"), 1
            ),
            "undeclared account",
        ),
        (
            ReserveDeposit("wrong-target", JUL3, J_RESERVE, J_FREE, 1),
            "restricted recipient",
        ),
        (replace(EVENTS[-1], on=JUL3), "Duplicate funding event"),
        (replace(EVENTS[-1], event_id="unordered", on=JUL1), "settlement order"),
        (
            replace(EVENTS[-1], event_id="outside", on=date(2030, 7, 4)),
            "outside the period",
        ),
    ],
)
def test_funding_rejections(event, message):
    with pytest.raises(ValueError, match=message):
        settle((*EVENTS, event))
    assert {row.account: row.closing_minor for row in settle().cash}[J_RESERVE] == 70


def test_earlier_same_day_receipt_is_required_for_payment():
    repayment = DebtMovement("pay", JUN28, "bank", "principal", H_FREE, 110)
    debts = (GroupDebt("bank", "H", "GBP", 110),)
    with pytest.raises(ValueError, match="Insufficient cash"):
        settle((repayment, EVENTS[0]), debts=debts)
    result = settle((EVENTS[0], repayment), debts=debts)
    assert result.cash[0].closing_minor == 40
    assert result.debt[0].closing_principal_minor == 50


def test_record_date_reserve_deposit_and_external_dividend():
    ownership = GroupOwnership((HOLDCO, JV), (JUNE_INTEREST,))
    events = (
        *EVENTS[:-1],
        DividendPayment("after-exit", JUL2, JUN30, J_FREE, H_FREE, 12),
        DividendPayment("minority", JUL2, JUN30, J_FREE, None, 5),
        ReserveDeposit("reserve", JUL3, J_FREE, J_RESERVE, 60),
    )
    result = settle(events, ownership=ownership)
    assert {row.account: row.closing_minor for row in result.cash} == {
        H_FREE: 95,
        J_FREE: 0,
        J_RESERVE: 130,
    }
    (external,) = result.settlements[-2].postings
    assert (external.amount_minor, external.transfer_id) == (-5, None)
    debit, credit = result.settlements[-1].postings
    assert (debit.account, credit.account) == (J_FREE, J_RESERVE)
    assert debit.amount_minor == -credit.amount_minor == -60
    assert debit.transfer_id == credit.transfer_id == "reserve"
    fully_owned = GroupOwnership(
        (HOLDCO, JV), (replace(JUNE_INTEREST, fraction=Fraction(1)),)
    )
    with pytest.raises(ValueError, match="no external ownership"):
        settle(events, ownership=fully_owned)


def test_multicurrency_external_debt_keeps_native_cash_and_principal():
    usd = CashAccount("J", "free", "USD")
    usd_debt = GroupDebt("USD", "J", "USD", 125)
    events = (
        DebtMovement("u-draw", JUN28, "USD", "draw", usd, 100),
        DebtMovement("u-fee", JUN29, "USD", "interest", usd, 5),
        DebtMovement("u-repay", JUN30, "USD", "principal", usd, 90),
    )
    result = settle(events, debts=(usd_debt,), accounts=(*ACCOUNTS, GroupAccount(usd)))
    assert {row.account: row.closing_minor for row in result.cash}[usd] == 5
    assert result.debt[0].closing_principal_minor == 135
    assert all(p.transfer_id is None and p.account == usd for p in result.postings)
    with pytest.raises(ValueError, match="Wrong borrower"):
        settle((replace(events[0], borrower_account=J_FREE),), debts=(usd_debt,))


@pytest.mark.parametrize(
    ("interests", "message"),
    [
        ((JUNE_INTEREST, replace(JULY_INTEREST, start=JUN30)), "Overlapping"),
        (
            (JUNE_INTEREST, OwnershipInterest("O", "J", Fraction(1, 2), JUN30)),
            "exceeds 100%",
        ),
        (
            (
                replace(JUNE_INTEREST, control="sole"),
                OwnershipInterest("O", "J", Fraction(1, 5), JUN30, control="joint"),
            ),
            "Conflicting control",
        ),
        (
            (
                JUNE_INTEREST,
                OwnershipInterest("J", "O", Fraction(1, 2), JUN30),
                OwnershipInterest("O", "H", Fraction(1, 2), JUN30),
            ),
            "Circular",
        ),
        ((replace(JUNE_INTEREST, owner_id="missing"),), "undeclared entity"),
    ],
)
def test_invalid_ownership_graph(interests, message):
    with pytest.raises(ValueError, match=message):
        GroupOwnership((HOLDCO, JV, OTHER), interests)


def test_ownership_reversal_and_control_economics_are_separate():
    reverse = OwnershipInterest("J", "H", Fraction(1, 3), JUL1, control="sole")
    passive = OwnershipInterest("O", "H", Fraction(2, 3), JUL1)
    ownership = GroupOwnership((HOLDCO, JV, OTHER), (reverse, JUNE_INTEREST, passive))
    assert ownership.interests_at(JUN30) == (JUNE_INTEREST,)
    assert ownership.interests_at(JUL1) == (reverse, passive)
    assert reverse.fraction < passive.fraction and reverse.control == "sole"
    assert passive.control == "none"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fraction": Fraction(0)},
        {"fraction": Fraction(6, 5)},
        {"fraction": 0.5},
        {"fraction": True},
        {"owner_id": "J"},
        {"end": JUN28},
        {"start": datetime(2030, 6, 28)},
        {"control": "majority"},
    ],
)
def test_invalid_ownership_inputs(kwargs):
    with pytest.raises(ValueError):
        replace(JUNE_INTEREST, **kwargs)


def test_duplicate_declarations_and_invalid_movements():
    with pytest.raises(ValueError, match="Duplicate group entity"):
        GroupOwnership((HOLDCO, JV, JV), ())
    with pytest.raises(ValueError, match="Duplicate group account"):
        settle((), accounts=(*ACCOUNTS, ACCOUNTS[0]))
    with pytest.raises(ValueError, match="Duplicate debt"):
        settle((), debts=(*DEBTS, DEBTS[0]))
    with pytest.raises(ValueError, match="declared lender"):
        settle((), debts=(replace(DEBTS[1], lender_id="absent"),))
    with pytest.raises(ValueError, match="cannot lend to itself"):
        replace(DEBTS[1], lender_id="J")
    with pytest.raises(ValueError, match="at least 0"):
        GroupAccount(H_FREE, -1)
    with pytest.raises(ValueError, match="integer number"):
        replace(EVENTS[0], amount_minor=True)
    with pytest.raises(ValueError, match="at least 1"):
        replace(EVENTS[0], amount_minor=0)
    with pytest.raises(ValueError, match="record date follows"):
        replace(EVENTS[-1], entitled_on=JUL3)
    with pytest.raises(ValueError, match="same-entity"):
        ReserveDeposit("misdirected", JUL3, H_FREE, J_RESERVE, 1)
