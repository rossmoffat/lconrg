from dataclasses import replace
from datetime import date, datetime
from fractions import Fraction

import pytest

from lconrg import (
    CashAccount,
    CashPosting,
    TaxAccrual,
    TaxAsset,
    TaxLoss,
    TaxOpening,
    TaxSale,
    UKTaxCase,
    UKTaxPeriod,
    UKTaxScope,
    calculate_tax,
    reconcile_cash,
)

ACCOUNT = CashAccount("uk-fixture", "operating", "GBP")
EVIDENCE = "Independent synthetic case"
START = date(2026, 4, 1)
END = date(2027, 3, 31)
PAID = date(2027, 12, 30)
SCOPE = UKTaxScope(EVIDENCE, True, True, True, True, True, True)


def period(start, end, profit, interest=0, paid=None):
    return UKTaxPeriod(
        str(end),
        start,
        end,
        (TaxAccrual(f"op-{end}", end, profit, "trade", EVIDENCE),),
        (TaxAccrual(f"i-{end}", end, interest, "eligible_interest", EVIDENCE),),
        unlevered_paid_on=paid,
        actual_paid_on=paid,
    )


def case(*periods, opening=None):
    return UKTaxCase(
        "review",
        ACCOUNT,
        "uk-ct-2025-26-v1",
        SCOPE,
        opening or TaxOpening(date(2026, 3, 31), EVIDENCE),
        periods,
    )


def test_two_period_tax_and_cash():
    first = replace(
        period(date(2025, 4, 1), date(2026, 3, 31), 100_000, 1_000_000),
        additions=(
            TaxAsset("MA", date(2025, 5, 1), "main", 4_000_000, "MA", EVIDENCE),
            TaxAsset("MB", date(2025, 6, 1), "main", 6_000_000, "MB", EVIDENCE),
            TaxAsset("SC", date(2025, 9, 1), "special", 5_000_000, "SC", EVIDENCE),
        ),
    )
    second = replace(
        period(START, END, 11_010_000, 1_000_000, PAID),
        sales=(TaxSale("MA", date(2026, 10, 1), 3_000_000, "sale", EVIDENCE, True),),
    )
    inputs = case(first, second, opening=TaxOpening(date(2025, 3, 31), EVIDENCE))
    result = calculate_tax(inputs)
    assert [[pool.closing_minor for pool in rows] for rows in result.pools] == [
        [8_200_000, 4_700_000],
        [4_472_000, 4_418_000],
    ]
    for rows, expected in (
        (result.unlevered, (2_000_000, 8_000_000, 255_000, 1_745_000)),
        (result.actual, (3_000_000, 6_000_000, 285_000, 1_215_000)),
    ):
        loss, taxable, marginal, tax = expected
        assert rows[0].losses[0].created_minor == loss
        assert rows[0].payment is None
        assert rows[1].losses[0].used_minor == loss
        assert rows[1].losses[0].closing_minor == 0
        assert rows[1].taxable_minor == taxable
        assert rows[1].financial_years[0].marginal_relief_minor == marginal
        assert rows[1].liability_minor == tax
        assert rows[1].due_on == date(2028, 1, 1)
    assert [(p.on, p.amount_minor) for p in result.postings] == [(PAID, -1_215_000)]
    postings = result.combine_cash((CashPosting("receipt", ACCOUNT, END, 2_000_000),))
    (first_cash,) = reconcile_cash({ACCOUNT: 0}, postings[:1], start=START, end=END)
    (second_cash,) = reconcile_cash(
        {ACCOUNT: first_cash.closing_minor},
        postings[1:],
        start=date(2027, 4, 1),
        end=PAID,
    )
    (full_cash,) = reconcile_cash({ACCOUNT: 0}, postings, start=START, end=PAID)
    assert first_cash.closing_minor == 2_000_000
    assert second_cash.closing_minor == full_cash.closing_minor == 785_000
    with pytest.raises(ValueError, match="Duplicate cash"):
        result.combine_cash(postings)


@pytest.mark.parametrize(
    ("sale", "opening", "profit", "expected"),
    [
        (False, 1_000_000, 149_900, (149_900, 0, 850_100, 0)),
        (True, 500_000, 0, (0, 300_000, 0, 57_000)),
    ],
)
def test_hybrid_rate_and_balancing_charge(sale, opening, profit, expected):
    asset = TaxAsset("asset", date(2025, 5, 1), "main", 2_000_000, "capex", EVIDENCE)
    row = period(
        date(2026, 1, 1),
        date(2026, 12, 31),
        profit,
        paid=date(2027, 9, 30) if sale else None,
    )
    if sale:
        row = replace(
            row,
            sales=(
                TaxSale("asset", date(2026, 5, 1), 800_000, "sale", EVIDENCE, True),
            ),
        )
    result = calculate_tax(
        case(
            row,
            opening=TaxOpening(date(2025, 12, 31), EVIDENCE, opening, assets=(asset,)),
        )
    )
    pool = result.pools[0][0]
    tax = result.actual[0]
    assert pool.rate == Fraction(1499, 10_000)
    assert (
        pool.allowance_minor,
        pool.charge_minor,
        pool.closing_minor,
        tax.liability_minor,
    ) == expected
    assert [year.days for year in tax.financial_years] == [90, 275]
    assert tax.due_on == date(2027, 10, 1)
    assert result.unlevered[0].liability_minor == tax.liability_minor


def test_loss_ceiling_and_penny_floor():
    loss = TaxLoss(date(2025, 4, 1), date(2026, 3, 31), 800_000_000, EVIDENCE)
    opening = TaxOpening(
        date(2026, 3, 31), EVIDENCE, unlevered_losses=(loss,), actual_losses=(loss,)
    )
    result = calculate_tax(
        case(period(START, END, 700_000_001, paid=PAID), opening=opening)
    ).actual[0]
    assert result.losses[0].used_minor == 600_000_000
    assert result.losses[0].closing_minor == 200_000_000
    assert result.taxable_minor == 100_000_001
    assert result.liability_minor == 25_000_000


@pytest.mark.parametrize(
    ("profit", "tax"),
    [
        (4_999_999, 950_000),
        (5_000_000, 950_000),
        (5_000_001, 950_000),
        (24_999_999, 6_250_000),
        (25_000_000, 6_250_000),
        (25_000_001, 6_250_000),
    ],
)
def test_bands_at_boundaries(profit, tax):
    row = calculate_tax(case(period(START, END, profit, paid=PAID))).actual[0]
    assert row.liability_minor == tax
    assert (row.financial_years[0].marginal_relief_minor > 0) == (
        5_000_000 < profit < 25_000_000
    )


def test_interest_limit_and_deferred_payment_regime():
    result = calculate_tax(case(period(START, END, 0, 200_000_000)))
    assert result.actual[0].before_losses_minor == -200_000_000
    with pytest.raises(ValueError, match="external CIR"):
        calculate_tax(case(period(START, END, 0, 200_000_001)))
    with pytest.raises(ValueError, match="external CT payment plan"):
        calculate_tax(case(period(START, END, 150_000_001, paid=PAID)))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"end": date(2027, 3, 30)}, "twelve-month"),
        ({"end": date(2027, 4, 1)}, "outside"),
        ({"end": datetime(2027, 3, 31)}, "date"),
        ({"finance": ()}, "explicit zeros"),
        ({"actual_paid_on": None}, "projected bank"),
        ({"actual_paid_on": date(2028, 1, 2)}, "ordinary deadline"),
    ],
)
def test_rejects_unsupported_periods_and_inputs(change, message):
    row = replace(period(START, END, 100, paid=PAID), **change)
    with pytest.raises(ValueError, match=message):
        calculate_tax(case(row))


def test_rejects_unsupported_sales_scope_and_rules():
    row = period(START, END, 0)
    asset = TaxAsset("a", date(2025, 4, 1), "main", 100_000, "cap", EVIDENCE)
    sale = TaxSale("a", END, 100_001, "sale", EVIDENCE, True)
    with pytest.raises(ValueError, match="gains"):
        calculate_tax(
            case(
                replace(row, sales=(sale,)),
                opening=TaxOpening(date(2026, 3, 31), EVIDENCE, assets=(asset,)),
            )
        )
    with pytest.raises(ValueError, match="scope confirmations"):
        replace(SCOPE, full_ordinary_wda=False)
    with pytest.raises(ValueError, match="versioned"):
        calculate_tax(replace(case(row), rule_id="unknown"))
    with pytest.raises(ValueError, match="integer"):
        TaxAccrual("id", END, True, "trade", EVIDENCE)


def test_july_hybrid_rate_rounds_up_not_to_nearest():
    # 274 days at 18% and 91 at 14% give 17.0027397…%. FA 2026 s28
    # rounds upwards to 17.01%, so nearest rounding loses £1,000 of WDA.
    row = period(date(2025, 7, 1), date(2026, 6, 30), 0)
    opening = TaxOpening(date(2025, 6, 30), EVIDENCE, main_minor=1_000_000_000)
    result = calculate_tax(case(row, opening=opening))
    pool = result.pools[0][0]
    assert pool.rate == Fraction(1701, 10_000)
    assert pool.allowance_minor == 170_100_000
    assert pool.closing_minor == 829_900_000
    assert [year.days for year in result.actual[0].financial_years] == [274, 91]

    losses = (TaxLoss(date(2024, 7, 1), date(2025, 6, 30), 1_000_000_000, EVIDENCE),)
    with pytest.raises(ValueError, match="external CT payment plan"):
        calculate_tax(
            case(
                replace(
                    row,
                    operating=(replace(row.operating[0], amount_minor=1_370_100_000),),
                ),
                opening=replace(opening, unlevered_losses=losses, actual_losses=losses),
            )
        )


def test_input_sequences_are_frozen_before_evaluation():
    row = period(START, END, 1_000_000, paid=PAID)
    finance = list(row.finance)
    supplied = replace(row, operating=iter(row.operating), finance=finance)
    finance.clear()
    result = calculate_tax(replace(case(row), periods=iter((supplied,))))
    assert result.actual[0].liability_minor == 190_000
    assert supplied.finance == row.finance
    with pytest.raises(ValueError, match="at least one"):
        calculate_tax(replace(case(row), periods=iter(())))
    with pytest.raises(ValueError, match="at most twelve months"):
        TaxLoss(date(2017, 4, 1), date(2026, 3, 31), 10, EVIDENCE)


def test_actual_cash_rejects_hypothetical_and_relabelled_duplicate():
    result = calculate_tax(case(period(START, END, 1_000_000, paid=PAID)))
    hypothetical = result.unlevered[0].payment
    assert hypothetical is not None
    with pytest.raises(ValueError, match="Hypothetical CT"):
        result.combine_cash((hypothetical,))
    with pytest.raises(ValueError, match="Duplicate cash settlement"):
        result.combine_cash((replace(result.postings[0], posting_id="relabeled"),))
