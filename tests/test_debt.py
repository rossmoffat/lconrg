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
    DebtRefinancing,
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
            + row.refinancing_draws_minor
            + row.capitalised_interest_minor
            - row.scheduled_principal_minor
            - row.prepayments_minor
            - row.refinancing_repayments_minor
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


def test_fixed_annuity_levels_two_annual_payments():
    annual_date = date(2026, 1, 1)
    maturity = date(2027, 1, 1)
    facility = terms(
        commitment_minor=210_000,
        draws=(DebtAmount(START, 210_000),),
        rate=FixedDebtRate(0.10),
        day_count="act_365f",
        amortisation="annuity",
        payment_dates=(annual_date,),
        maturity=maturity,
    )
    rows = schedule(facility).periods
    assert [r.cash_interest_minor for r in rows] == [0, 21_000, 11_000]
    assert [r.scheduled_principal_minor for r in rows] == [0, 100_000, 110_000]
    assert_roll_forward(rows)


def test_annuity_uses_realised_interest_and_projects_at_reset_on_payment_date():
    annual_date = date(2026, 1, 1)
    facility = terms(
        commitment_minor=210_000,
        draws=(DebtAmount(START, 210_000),),
        rate=FloatingDebtRate(
            (
                DebtRateReset(START, 0.10),
                DebtRateReset(annual_date, 0.20),
                DebtRateReset(date(2026, 7, 1), 0.20),
            ),
            margin=0,
        ),
        day_count="act_365f",
        amortisation="annuity",
        payment_dates=(annual_date,),
        maturity=date(2027, 1, 1),
    )
    rows = schedule(facility).periods
    assert rows[1].cash_interest_minor == 21_000
    assert rows[1].scheduled_principal_minor == 105_000
    assert rows[1].closing_minor == 105_000
    assert rows[-1].cash_interest_minor == 21_000
    assert rows[-1].scheduled_principal_minor == 105_000
    assert_roll_forward(rows)


def test_annuity_never_amortises_negative_principal_after_an_expensive_stub():
    stub_end = START + timedelta(days=30)
    next_payment = stub_end + timedelta(days=1)
    facility = terms(
        rate=FloatingDebtRate(
            (DebtRateReset(START, 24), DebtRateReset(stub_end, 0)), margin=0
        ),
        amortisation="annuity",
        payment_dates=(stub_end, next_payment),
    )
    rows = schedule(facility).periods
    assert rows[1].cash_interest_minor == 20_000
    assert rows[1].scheduled_principal_minor == 0
    assert rows[1].closing_minor == 10_000
    assert rows[2].scheduled_principal_minor == 5_000
    assert_roll_forward(rows)


def test_partial_prepayment_and_full_off_cycle_payoff():
    partial = START + timedelta(days=15)
    payoff = COD + timedelta(days=15)
    facility = terms(
        prepayments=(DebtAmount(partial, 2_000), DebtAmount(payoff, 8_000))
    )
    result = schedule(facility)
    rows = {r.end: r for r in result.periods}
    assert rows[partial].cash_interest_minor == 0
    assert rows[partial].closing_minor == 8_000
    assert rows[COD].cash_interest_minor == 90
    assert rows[payoff].cash_interest_minor == 40
    assert rows[payoff].closing_minor == 0
    assert rows[MATURITY].balloon_minor == 0
    assert_roll_forward(result.periods)


def test_prepayment_can_recast_linear_amount_after_grace():
    facility = terms(
        amortisation="linear",
        grace_until=COD,
        prepayments=(DebtAmount(COD, 2_000), DebtAmount(SECOND, 2_000)),
    )
    rows = schedule(facility).periods
    assert [row.cash_interest_minor for row in rows] == [0, 100, 80, 30]
    assert [row.scheduled_principal_minor for row in rows] == [0, 0, 3_000, 3_000]
    assert_roll_forward(rows)


def test_refinance_and_prepayment_follow_construction_in_one_ledger():
    start, conversion = date(2027, 1, 1), date(2027, 4, 1)
    july, maturity = date(2027, 7, 1), date(2027, 10, 1)
    march = date(2027, 3, 1)
    funding = schedule_construction(
        ConstructionTerms(ACCOUNT, conversion, conversion, 0, 90_000),
        (
            ConstructionSpend(start, base_build_minor=60_000),
            ConstructionSpend(march, base_build_minor=30_000),
        ),
    )
    original = DebtFacility(
        facility_id="original",
        account=ACCOUNT,
        start=start,
        conversion=conversion,
        maturity=maturity,
        commitment_minor=120_000,
        rate=FloatingDebtRate(
            (
                DebtRateReset(start, 0.04),
                DebtRateReset(date(2027, 2, 15), 0.10),
                DebtRateReset(july, 0.07),
            ),
            margin=0.02,
        ),
        payment_dates=(july,),
        day_count="act_360",
        capitalise_construction_interest=True,
        upfront_fee_rate=0.01,
        commitment_fee_rate=0.036,
        draws=(DebtAmount(start, 60_000), DebtAmount(march, 30_000)),
        fees=(DebtAmount(july, 300),),
        prepayments=(DebtAmount(july, 10_000),),
    )
    replacement = DebtFacility(
        facility_id="replacement",
        account=ACCOUNT,
        start=july,
        conversion=july,
        maturity=maturity,
        commitment_minor=40_000,
        rate=FixedDebtRate(0),
        payment_dates=(),
    )
    refi = DebtRefinancing(july, "original", "replacement", 40_000)
    result = schedule_debt((original, replacement), refinancings=(refi,))
    old, new = result.facilities
    old_rows = {r.end: r for r in old.periods}
    assert result.refinancings == (refi,)
    assert old_rows[conversion].closing_minor == 91_660
    assert old_rows[july].cash_interest_minor == 2_780
    assert old_rows[july].refinancing_repayments_minor == 40_000
    assert old_rows[july].prepayments_minor == 10_000
    assert old_rows[july].closing_minor == 41_660
    assert old_rows[maturity].cash_interest_minor == 958
    assert old_rows[maturity].balloon_minor == 41_660
    assert new.periods[0].refinancing_draws_minor == 40_000
    assert new.periods[-1].balloon_minor == 40_000
    assert_roll_forward(old.periods)
    assert_roll_forward(new.periods)
    combined = result.postings_with_construction(funding, facility_id="original")
    (balance,) = reconcile_cash({ACCOUNT: 0}, combined, start=start, end=maturity)
    assert (balance.receipts_minor, balance.payments_minor) == (130_000, 227_345)
    assert balance.closing_minor == -97_345


def test_refinance_at_maturity_displaces_balloon_and_carries_cash_interest():
    maturity = COD
    original = terms(maturity=maturity, payment_dates=())
    replacement = terms(
        facility_id="new",
        start=maturity,
        conversion=maturity,
        payment_dates=(),
        draws=(),
    )
    refi = DebtRefinancing(maturity, "build", "new", 10_000)
    result = schedule_debt((original, replacement), refinancings=(refi,))
    closing = result.facilities[0].periods[-1]
    assert closing.cash_interest_minor == 100
    assert closing.refinancing_repayments_minor == 10_000
    assert closing.balloon_minor == 0
    assert closing.closing_minor == 0


def test_rejects_overpayment_and_invalid_refinancing_pairs():
    original = terms()
    replacement = terms(
        facility_id="new", start=COD, conversion=COD, payment_dates=(), draws=()
    )
    valid = DebtRefinancing(COD, "build", "new", 1_000)
    with pytest.raises(ValueError, match="Repayment exceeds debt"):
        schedule(terms(prepayments=(DebtAmount(COD, 10_001),)))
    with pytest.raises(ValueError, match="same entity, account and currency"):
        other = replace(replacement, account=CashAccount("project", "cash", "EUR"))
        schedule_debt((original, other), refinancings=(valid,))
    with pytest.raises(ValueError, match="unknown facility"):
        schedule_debt((original,), refinancings=(valid,))
    with pytest.raises(ValueError, match="replacement availability"):
        schedule_debt(
            (original, replacement), refinancings=(replace(valid, on=SECOND),)
        )
    with pytest.raises(ValueError, match="Commitment exceeded"):
        schedule_debt(
            (original, replace(replacement, commitment_minor=999)),
            refinancings=(valid,),
        )
    with pytest.raises(ValueError, match="Refinancing exceeds existing debt"):
        schedule_debt(
            (original, replacement), refinancings=(replace(valid, amount_minor=10_001),)
        )
    with pytest.raises(ValueError, match="two different facilities"):
        replace(valid, replacement_facility_id="build")


def test_refinancing_cannot_create_the_principal_it_replaces():
    facility = terms(draws=())
    other = replace(facility, facility_id="other")
    legs = (
        DebtRefinancing(START, "build", "other", 1_000),
        DebtRefinancing(START, "other", "build", 1_000),
    )
    with pytest.raises(ValueError, match="Refinancing exceeds existing debt"):
        schedule_debt((facility, other), refinancings=legs)
