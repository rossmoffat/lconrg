"""Reconcile construction draws, uses and unfunded obligations in native cash."""

from dataclasses import replace
from datetime import date, datetime

import pytest

from lconrg import (
    CashAccount,
    ConstructionSpend,
    ConstructionTerms,
    reconcile_cash,
    schedule_construction,
)

DEVELOPMENT = date(2027, 1, 1)
BUILD = date(2027, 7, 1)
PLANNED_COD = date(2028, 1, 1)
ACTUAL_COD = date(2028, 7, 1)
ACCOUNT = CashAccount("gb-project", "construction", "GBP")
TERMS = ConstructionTerms(
    ACCOUNT,
    PLANNED_COD,
    ACTUAL_COD,
    equity_commitment_minor=25_000,
    debt_commitment_minor=60_000,
    contingency_budget_minor=10_000,
    initial_working_capital_minor=5_000,
)


@pytest.mark.parametrize(
    ("funding_order", "expected_funding"),
    [
        (
            "proportional",
            [
                (2_941, 7_059, 22_059, 52_941),
                (17_647, 42_353, 4_412, 10_588),
                (3_530, 8_470, 882, 2_118),
                (882, 2_118, 0, 0),
            ],
        ),
        (
            "equity_first",
            [
                (10_000, 0, 15_000, 60_000),
                (15_000, 45_000, 0, 15_000),
                (0, 12_000, 0, 3_000),
                (0, 3_000, 0, 0),
            ],
        ),
    ],
)
def test_six_month_delay_exhausts_commitments(funding_order, expected_funding):
    result = schedule_construction(
        replace(TERMS, funding_order=funding_order),
        (
            ConstructionSpend(BUILD, base_build_minor=60_000),
            ConstructionSpend(DEVELOPMENT, development_minor=10_000),
            ConstructionSpend(ACTUAL_COD, overrun_minor=6_000),
            ConstructionSpend(PLANNED_COD, overrun_minor=12_000),
        ),
    )

    # Proportional cumulative equity is rounded from 5/17 of funded uses.
    # Equity first covers the first GBP 250, then draws up to GBP 600 debt.
    assert result.delay_days == 182
    assert [row.on for row in result.draws] == [
        DEVELOPMENT,
        BUILD,
        PLANNED_COD,
        ACTUAL_COD,
    ]
    assert [
        (
            row.development_minor,
            row.base_build_minor,
            row.overrun_minor,
            row.working_capital_minor,
            row.uses_minor,
            row.contingency_applied_minor,
            row.contingency_remaining_minor,
            row.funding_gap_minor,
        )
        for row in result.draws
    ] == [
        (10_000, 0, 0, 0, 10_000, 0, 10_000, 0),
        (0, 60_000, 0, 0, 60_000, 0, 10_000, 0),
        (0, 0, 12_000, 0, 12_000, 10_000, 0, 0),
        (0, 0, 6_000, 5_000, 11_000, 0, 0, 8_000),
    ]
    assert [
        (
            row.equity_draw_minor,
            row.debt_draw_minor,
            row.equity_undrawn_minor,
            row.debt_undrawn_minor,
        )
        for row in result.draws
    ] == expected_funding

    balance = 0
    for row in result.draws:
        day = reconcile_cash(
            {ACCOUNT: balance},
            (posting for posting in result.postings if posting.on == row.on),
            start=row.on,
            end=row.on,
        )[0]
        assert day.receipts_minor == row.equity_draw_minor + row.debt_draw_minor
        assert day.payments_minor == row.uses_minor
        assert day.closing_minor == balance - row.funding_gap_minor
        balance = day.closing_minor

    total = reconcile_cash(
        {ACCOUNT: 0}, result.postings, start=DEVELOPMENT, end=ACTUAL_COD
    )[0]
    assert (total.receipts_minor, total.payments_minor) == (85_000, 93_000)
    assert total.closing_minor == balance == -result.funding_gap_minor == -8_000


def test_proportional_rounding_carries_between_dates():
    terms = ConstructionTerms(ACCOUNT, ACTUAL_COD, ACTUAL_COD, 2, 2, "proportional")
    result = schedule_construction(
        terms,
        [
            ConstructionSpend(DEVELOPMENT, development_minor=1),
            ConstructionSpend(BUILD, base_build_minor=1),
            ConstructionSpend(PLANNED_COD, base_build_minor=1),
            ConstructionSpend(PLANNED_COD, overrun_minor=1),
        ],
    )

    assert result.delay_days == 0
    assert result.funding_gap_minor == 0
    assert [(row.equity_draw_minor, row.debt_draw_minor) for row in result.draws] == [
        (1, 0),
        (0, 1),
        (1, 1),
        (0, 0),
    ]
    assert result.draws[-1].on == ACTUAL_COD
    assert all(posting.on != ACTUAL_COD for posting in result.postings)


def test_early_working_capital_without_commitments_is_unfunded():
    terms = ConstructionTerms(
        ACCOUNT,
        ACTUAL_COD,
        PLANNED_COD,
        0,
        0,
        "proportional",
        contingency_budget_minor=100,
        initial_working_capital_minor=50,
    )
    result = schedule_construction(terms, ())

    assert result.delay_days == -182
    (cod,) = result.draws
    assert (cod.on, cod.working_capital_minor) == (PLANNED_COD, 50)
    assert cod.contingency_remaining_minor == 100
    assert cod.funding_gap_minor == result.funding_gap_minor == 50
    (working_capital,) = result.postings
    assert (working_capital.on, working_capital.amount_minor) == (PLANNED_COD, -50)


def test_contingency_tracks_overruns_across_multiple_gap_dates():
    terms = ConstructionTerms(
        ACCOUNT, PLANNED_COD, ACTUAL_COD, 4, 0, contingency_budget_minor=7
    )
    result = schedule_construction(
        terms,
        [
            ConstructionSpend(PLANNED_COD, overrun_minor=5),
            ConstructionSpend(ACTUAL_COD, overrun_minor=3),
        ],
    )

    first, second = result.draws
    assert (first.contingency_applied_minor, first.contingency_remaining_minor) == (
        5,
        2,
    )
    assert (second.contingency_applied_minor, second.contingency_remaining_minor) == (
        2,
        0,
    )
    assert (first.funding_gap_minor, second.funding_gap_minor) == (1, 3)
    balance = reconcile_cash(
        {ACCOUNT: 0}, result.postings, start=PLANNED_COD, end=ACTUAL_COD
    )[0]
    assert (balance.receipts_minor, balance.payments_minor) == (4, 8)
    assert balance.closing_minor == -result.funding_gap_minor == -4


def test_invalid_schedule_inputs():
    with pytest.raises(ValueError, match="follows actual COD"):
        schedule_construction(
            TERMS, [ConstructionSpend(date(2028, 7, 2), overrun_minor=1)]
        )
    with pytest.raises(ValueError, match="date without a time"):
        ConstructionSpend(datetime(2028, 7, 1), development_minor=1)
    with pytest.raises(ValueError, match="nonnegative"):
        ConstructionSpend(DEVELOPMENT, development_minor=-1)
    with pytest.raises(ValueError, match="integer number of minor units"):
        replace(TERMS, equity_commitment_minor=True)
    with pytest.raises(ValueError, match="Funding order"):
        replace(TERMS, funding_order="debt_first")
