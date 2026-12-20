from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from lconrg import (
    CashAccount,
    ConstructionSpend,
    ConstructionTerms,
    DebtAmount,
    DebtFacility,
    DebtRateReset,
    FixedDebtRate,
    FloatingDebtRate,
    reconcile_cash,
    schedule_construction,
    schedule_debt,
)

START = date(2025, 1, 1)
COD = START + timedelta(days=30)
SECOND = COD + timedelta(days=30)
MATURITY = SECOND + timedelta(days=30)
ACCOUNT = CashAccount("project", "cash", "GBP")


def terms(**overrides):
    facility = DebtFacility(
        facility_id="build",
        account=ACCOUNT,
        start=START,
        conversion=START,
        maturity=MATURITY,
        commitment_minor=20_000,
        rate=FixedDebtRate(0.12),
        payment_dates=(COD, SECOND),
        day_count="act_360",
        draws=(DebtAmount(START, 10_000),),
    )
    return replace(facility, **overrides)


def schedule(facility):
    return schedule_debt((facility,)).facilities[0]


def assert_roll_forward(rows):
    opening = 0
    for row in rows:
        assert row.opening_minor == opening
        assert row.closing_minor == (
            row.opening_minor
            + row.draws_minor
            + row.capitalised_interest_minor
            - row.scheduled_principal_minor
            - row.balloon_minor
        )
        assert row.undrawn_minor >= 0
        opening = row.closing_minor
    assert opening == 0


def test_independent_construction_to_term_example():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/examples/debt/construction_to_term.py"
    )
    run_path(str(path), run_name="__main__")


def test_grace_only_defers_linear_principal():
    rows = schedule(terms(amortisation="linear", grace_until=COD)).periods
    assert [row.cash_interest_minor for row in rows] == [0, 100, 100, 50]
    assert [row.scheduled_principal_minor for row in rows] == [0, 0, 5_000, 5_000]
    assert [row.balloon_minor for row in rows] == [0, 0, 0, 0]
    assert_roll_forward(rows)


def test_linear_rounding_and_grace_through_maturity():
    linear = terms(amortisation="linear", draws=(DebtAmount(START, 10_001),))
    assert [r.scheduled_principal_minor for r in schedule(linear).periods] == [
        0,
        3_334,
        3_334,
        3_333,
    ]
    rows = schedule(replace(linear, grace_until=MATURITY)).periods
    assert rows[-1].balloon_minor == 10_001
    assert sum(row.scheduled_principal_minor for row in rows) == 0
    assert_roll_forward(rows)


def test_conversion_settles_construction_interest_before_same_day_draw():
    facility = terms(
        conversion=COD,
        payment_dates=(SECOND,),
        draws=(DebtAmount(START, 10_000), DebtAmount(COD, 5_000)),
        fees=(DebtAmount(COD, 400), DebtAmount(COD, 200)),
    )
    rows = schedule(facility).periods
    assert [r.cash_interest_minor for r in rows] == [0, 100, 150, 150]
    assert [r.closing_minor for r in rows] == [10_000, 15_000, 15_000, 0]
    assert rows[1].cash_fees_minor == 600
    assert_roll_forward(rows)
    capitalising = replace(facility, capitalise_construction_interest=True)
    rows = schedule(capitalising).periods
    assert rows[1].capitalised_interest_minor == 100
    assert rows[1].cash_interest_minor == 0
    assert rows[1].closing_minor == 15_100
    assert rows[2].cash_interest_minor == 151
    assert_roll_forward(rows)


def test_reset_and_other_events_do_not_round_interest_until_payment():
    maturity = START + timedelta(days=5)
    facility = terms(
        maturity=maturity,
        payment_dates=(),
        draws=(DebtAmount(START, 100),),
        rate=FloatingDebtRate(
            (
                DebtRateReset(START, 0.365),
                DebtRateReset(START + timedelta(days=2), 0.365),
                DebtRateReset(maturity, 1),
            ),
            margin=0,
        ),
        fees=(DebtAmount(START + timedelta(days=4), 7),),
        day_count="act_365f",
    )
    rows = schedule(facility).periods
    assert [r.cash_interest_minor for r in rows] == [0, 0, 0, 1]
    assert rows[-1].balloon_minor == 100
    assert_roll_forward(rows)


def test_negative_index_with_explicit_all_in_floor():
    resets = (DebtRateReset(START, -0.03),)
    with pytest.raises(ValueError, match="explicit floor"):
        FloatingDebtRate(resets, margin=0.01)

    facility = terms(rate=FloatingDebtRate(resets, margin=0.01, floor=0.012))
    rows = schedule(facility).periods
    assert [row.cash_interest_minor for row in rows] == [0, 10, 10, 10]


def test_commitment_limits_draws_and_capitalised_interest():
    with pytest.raises(ValueError, match="Commitment exceeded"):
        schedule(terms(commitment_minor=9_999))
    facility = terms(
        conversion=COD, commitment_minor=10_000, capitalise_construction_interest=True
    )
    with pytest.raises(ValueError, match="Commitment exceeded"):
        schedule(facility)
    rows = schedule(replace(facility, commitment_minor=10_100)).periods
    assert rows[1].closing_minor == 10_100
    assert rows[-1].balloon_minor == 10_100
    assert_roll_forward(rows)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"conversion": MATURITY}, "start <= conversion < maturity"),
        ({"grace_until": START - timedelta(days=1)}, "grace date"),
        ({"payment_dates": (COD, COD)}, "strictly increasing"),
        ({"draws": (DebtAmount(COD, 1),)}, "draws"),
        ({"fees": (DebtAmount(MATURITY + timedelta(days=1), 1),)}, "fees"),
        (
            {"rate": FloatingDebtRate((DebtRateReset(COD, 0.01),), margin=0)},
            "initial floating rate",
        ),
        ({"commitment_fee_rate": -0.01}, "nonnegative"),
        ({"upfront_fee_rate": float("inf")}, "finite"),
        ({"capitalise_construction_interest": 1}, "boolean"),
    ],
)
def test_invalid_terms_fail_before_scheduling(changes, message):
    with pytest.raises(ValueError, match=message):
        terms(**changes)


@pytest.mark.parametrize("amount", [True, -1, 1.0, 0])
def test_debt_amount_requires_positive_exact_minor_units(amount):
    with pytest.raises(ValueError):
        DebtAmount(START, amount)


def test_dates_require_date_and_floating_resets_are_unique():
    with pytest.raises(ValueError):
        DebtAmount(datetime(2025, 1, 1), 100)
    with pytest.raises(ValueError, match="strictly increasing"):
        FloatingDebtRate(
            (DebtRateReset(START, 0.02), DebtRateReset(START, 0.03)), margin=0
        )


def test_construction_bridge_keeps_draws_once_and_keeps_funding_gap():
    funding = schedule_construction(
        ConstructionTerms(ACCOUNT, COD, COD, 0, 10_000),
        (ConstructionSpend(START, base_build_minor=12_000),),
    )
    facility = terms(conversion=COD, rate=FixedDebtRate(0))
    with pytest.raises(ValueError, match="Duplicate facility ID"):
        schedule_debt((facility, facility))
    combined = schedule_debt((facility,)).postings_with_construction(
        funding, facility_id="build"
    )
    (balance,) = reconcile_cash({ACCOUNT: 0}, combined, start=START, end=MATURITY)
    assert (balance.receipts_minor, balance.payments_minor) == (10_000, 22_000)
    assert balance.closing_minor == -10_000 - funding.funding_gap_minor
    bad = replace(facility, draws=(DebtAmount(COD, 10_000),))
    with pytest.raises(ValueError, match="draws differ"):
        schedule_debt((bad,)).postings_with_construction(funding, facility_id="build")
    with pytest.raises(ValueError, match="account, COD or commitment"):
        schedule_debt((terms(),)).postings_with_construction(
            funding, facility_id="build"
        )
    with pytest.raises(ValueError, match="facility is missing"):
        schedule_debt((facility,)).postings_with_construction(
            funding, facility_id="other"
        )
