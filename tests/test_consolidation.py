from datetime import date
from fractions import Fraction

import pytest

from lconrg import (
    CashAccount,
    CashPosting,
    DebtMovement,
    DividendPayment,
    DividendWithholding,
    FxQuote,
    FxRates,
    GroupAccount,
    GroupDebt,
    GroupEntity,
    GroupOwnership,
    OwnershipInterest,
    RepatriationLimit,
    ReserveDeposit,
    TranslationReserveInput,
    consolidate_portfolio,
)

START, DRAW, RECEIPT, INTEREST, DIVIDEND, RESERVE, END = (
    date(2027, 1, day) for day in range(1, 8)
)
PARENT = CashAccount("parent", "current", "EUR")
SUB = CashAccount("sub", "current", "EUR")
RESTRICTED = CashAccount("sub", "reserve", "EUR")


def _terms():
    entities = (
        GroupEntity("parent", "holding_company", "EUR"),
        GroupEntity("sub", "company", "EUR"),
    )
    ownership = GroupOwnership(
        entities,
        (OwnershipInterest("parent", "sub", Fraction(4, 5), START, control="sole"),),
    )
    accounts = (
        GroupAccount(PARENT, 10000),
        GroupAccount(SUB),
        GroupAccount(RESTRICTED, restricted=True),
    )
    debts = (GroupDebt("loan", "sub", "EUR", lender_id="parent"),)
    events = (
        DebtMovement("draw", DRAW, "loan", "draw", SUB, 10000, PARENT),
        CashPosting("receipt", SUB, RECEIPT, 6000),
        DebtMovement("interest", INTEREST, "loan", "interest", SUB, 1000, PARENT),
        DividendPayment("net", DIVIDEND, DIVIDEND, SUB, PARENT, 1400),
        DividendWithholding("tax", DIVIDEND, "net", 200),
        DividendPayment("outside", DIVIDEND, DIVIDEND, SUB, None, 400),
        ReserveDeposit("reserve", RESERVE, SUB, RESTRICTED, 2500),
    )
    return ownership, accounts, debts, events


def _fx():
    return FxRates(
        FxQuote(on, "EUR", "GBP", rate)
        for on, rate in zip(
            (START, DRAW, RECEIPT, INTEREST, DIVIDEND, RESERVE, END),
            (0.80, 0.82, 0.85, 0.87, 0.88, 0.89, 0.90),
            strict=True,
        )
    )


def _consolidate(terms, **options):
    return consolidate_portfolio(
        *terms,
        parent_id="parent",
        reporting_currency="GBP",
        fx=_fx(),
        start=START,
        end=END,
        **options,
    )


def test_portfolio_reconciles_translated_cash_and_legal_accounts():
    result = _consolidate(
        _terms(),
        repatriation_limits=(RepatriationLimit(SUB, PARENT, 1600),),
        translation_reserves=(TranslationReserveInput("sub", -50, 250),),
    )
    assert (
        result.cash.opening_minor,
        result.cash.settled_minor,
        result.cash.cash_fx_minor,
        result.cash.closing_minor,
    ) == (8000, 4572, 1288, 13860)
    assert result.group_unrestricted_cash_minor == 11610
    assert result.parent_unrestricted_cash_minor == 2160
    assert result.tax_leakage_minor == 176
    assert [(x.closing_native_minor, x.restricted) for x in result.accounts] == [
        (2400, False),
        (10500, False),
        (2500, True),
    ]
    assert [(x.kind, x.amount_reporting_minor) for x in result.cash_eliminations] == [
        ("draw", 8200),
        ("interest", 870),
        ("dividend", 1232),
        ("reserve", 2225),
    ]
    assert sum(row.reporting_minor for row in result.postings if row.eliminated) == 0
    assert [row.reporting_minor for row in result.postings if not row.eliminated] == [
        5100,
        -176,
        -352,
    ]
    assert [row.reporting_minor for row in result.postings if row.withholding] == [-176]
    parent, sub = result.entities
    assert parent.cash.cash_fx_minor == 258
    assert sub.cash.cash_fx_minor == 1030
    assert sub.parent_attributed_cash_minor == 9360
    assert sub.noncontrolling_attributed_cash_minor == 2340
    assert result.translation_reserves[0].closing_minor == 1230
    assert [(x.treatment, x.closing_reporting_minor) for x in result.debt] == [
        ("eliminated", 9000)
    ]


def test_consolidation_enforces_actual_payer_cash_and_withholding_in_gross_cap():
    ownership, accounts, debts, events = _terms()
    with pytest.raises(ValueError, match="Insufficient cash"):
        _consolidate(
            (
                ownership,
                accounts,
                debts,
                (*events, CashPosting("pay", PARENT, END, -2500)),
            )
        )
    with pytest.raises(ValueError, match="restricted account"):
        _consolidate(
            (
                ownership,
                accounts,
                debts,
                (*events, CashPosting("pay", RESTRICTED, END, -1)),
            )
        )
    with pytest.raises(ValueError, match="repatriation cap"):
        _consolidate(
            (ownership, accounts, debts, events),
            repatriation_limits=(RepatriationLimit(SUB, PARENT, 1599),),
        )
    with pytest.raises(ValueError, match="Duplicate withholding"):
        _consolidate(
            (
                ownership,
                accounts,
                debts,
                (
                    *events[:5],
                    DividendWithholding("tax2", DIVIDEND, "net", 1),
                    *events[5:],
                ),
            )
        )
    with pytest.raises(ValueError, match="earlier net dividend"):
        _consolidate(
            (
                ownership,
                accounts,
                debts,
                (*events[:3], events[4], events[3], *events[5:]),
            )
        )


def test_joint_control_is_outside_and_boundary_cash_and_debt_survive():
    ownership, accounts, debts, events = _terms()
    joint = GroupOwnership(
        ownership.entities,
        (OwnershipInterest("parent", "sub", Fraction(4, 5), START, control="joint"),),
    )
    result = _consolidate((joint, accounts, debts, events))
    assert [x.entity_id for x in result.entities] == ["parent"]
    assert result.cash.settled_minor == -6098
    assert result.cash.closing_minor == 2160
    assert not result.cash_eliminations
    assert result.tax_leakage_minor == 0
    assert result.debt[0].treatment == "receivable"
    assert result.debt[0].closing_reporting_minor == 9000


def test_indirect_economic_attribution_and_perimeter_changes():
    ownership, accounts, debts, events = _terms()
    leaf = GroupEntity("leaf", "company", "GBP")
    leaf_account = CashAccount("leaf", "current", "GBP")
    entities = (*ownership.entities, leaf)
    sole = OwnershipInterest("sub", "leaf", Fraction(3, 5), START, control="sole")
    extra = OwnershipInterest("parent", "leaf", Fraction(1, 5), END)
    graph = GroupOwnership(entities, (*ownership.interests, sole, extra))
    result = _consolidate(
        (graph, (*accounts, GroupAccount(leaf_account, 100)), debts, events)
    )
    leaf_row = next(row for row in result.entities if row.entity_id == "leaf")
    assert leaf_row.parent_fraction == Fraction(17, 25)
    assert leaf_row.parent_attributed_cash_minor == 68
    assert leaf_row.noncontrolling_attributed_cash_minor == 32
    change = GroupOwnership(
        entities,
        (
            *ownership.interests,
            OwnershipInterest("sub", "leaf", Fraction(1), END, control="sole"),
        ),
    )
    with pytest.raises(ValueError, match="perimeter changes"):
        _consolidate((change, accounts, debts, events))


def test_requires_exact_fx_only_for_nonzero_translated_balances_and_movements():
    owner = GroupEntity("parent", "company", "EUR")
    ownership = GroupOwnership((owner,), ())
    fx = FxRates((FxQuote(START, "GBP", "EUR", 1.25), FxQuote(END, "EUR", "GBP", 0.90)))

    def run(amount, events):
        return consolidate_portfolio(
            ownership,
            (
                GroupAccount(PARENT, amount),
                GroupAccount(CashAccount("parent", "unused", "USD")),
            ),
            (),
            events,
            parent_id="parent",
            reporting_currency="GBP",
            fx=fx,
            start=START,
            end=END,
        )

    assert run(100, ()).cash.cash_fx_minor == 10
    with pytest.raises(ValueError, match="Missing EUR/GBP FX quote"):
        run(100, (CashPosting("paid", PARENT, DRAW, -1),))
