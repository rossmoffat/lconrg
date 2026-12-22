from dataclasses import replace
from datetime import date, datetime
from fractions import Fraction

import pytest

from lconrg import (
    UKVAT,
    CashAccount,
    CashPosting,
    FinanceCashFlows,
    FinancePeriod,
    InterestWithholding,
    TaxAccrual,
    TaxAsset,
    TaxInstalmentPlan,
    TaxInterestDetermination,
    TaxLoss,
    TaxOpening,
    TaxRemittance,
    TaxSale,
    UKTaxCase,
    UKTaxPeriod,
    UKTaxScope,
    UKWithholding,
    VATInvoice,
    VATPurchaseTerms,
    calculate_finance,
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
    waterfall = calculate_finance(
        ACCOUNT,
        start=START,
        periods=(FinancePeriod(END), FinancePeriod(PAID)),
        cash_flows=FinanceCashFlows(receipts=postings[:1], taxes=result.postings),
    )
    assert [row.taxes_minor for row in waterfall] == [0, -1_215_000]
    assert [row.cash.closing_minor for row in waterfall] == [2_000_000, 785_000]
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
    with pytest.raises(ValueError, match="external CIR evidence"):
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


def test_external_cir_cap_and_separate_restriction_balance():
    loss = TaxLoss(date(2025, 4, 1), date(2026, 3, 31), 300_000_000, EVIDENCE)
    opening = TaxOpening(
        date(2026, 3, 31), EVIDENCE, unlevered_losses=(loss,), actual_losses=(loss,)
    )
    row = period(START, END, 340_000_000, 300_000_000)
    row = replace(
        row,
        unlevered_paid_on=PAID,
        interest_determination=TaxInterestDetermination(
            EVIDENCE, 240_000_000, 60_000_000
        ),
    )
    result = calculate_tax(case(row, opening=opening))
    assert result.unlevered[0].liability_minor == 10_000_000
    actual = result.actual[0]
    assert actual.interest_minor == 240_000_000
    assert actual.interest.closing_minor == 60_000_000
    assert actual.losses[0].closing_minor == 200_000_000
    assert actual.liability_minor == 0
    assert result.postings == ()
    bad = replace(
        row,
        interest_determination=TaxInterestDetermination(
            EVIDENCE, 240_000_000, 100_000_000
        ),
    )
    with pytest.raises(ValueError, match="do not reconcile"):
        calculate_tax(case(bad, opening=opening))


def test_evidenced_reactivation_uses_a_separate_limit():
    first = replace(
        period(date(2025, 4, 1), date(2026, 3, 31), 0, 300_000_000),
        interest_determination=TaxInterestDetermination(
            EVIDENCE, 240_000_000, 60_000_000
        ),
    )
    second = replace(
        period(START, END, 0, 90_000_000),
        interest_determination=TaxInterestDetermination(
            EVIDENCE,
            200_000_000,
            0,
            30_000_000,
            30_000_000,
            EVIDENCE,
        ),
    )
    opening = TaxOpening(date(2025, 3, 31), EVIDENCE)
    actual = calculate_tax(case(first, second, opening=opening)).actual
    assert [(row.interest_minor, row.interest.closing_minor) for row in actual] == [
        (240_000_000, 60_000_000),
        (120_000_000, 30_000_000),
    ]
    with pytest.raises(ValueError, match="external CIR evidence"):
        calculate_tax(
            case(first, replace(second, interest_determination=None), opening=opening)
        )
    under = TaxInterestDetermination(EVIDENCE, 200_000_000, 0, 1, 30_000_000, EVIDENCE)
    with pytest.raises(ValueError, match="evidenced limit"):
        calculate_tax(
            case(first, replace(second, interest_determination=under), opening=opening)
        )


def test_ordinary_large_company_instalments_and_prepayments():
    due = (date(2026, 10, 14), date(2027, 1, 14), date(2027, 4, 14), date(2027, 7, 14))
    plan = TaxInstalmentPlan(EVIDENCE, due)
    row = replace(
        period(START, END, 350_000_000),
        actual_instalments=plan,
        unlevered_instalments=plan,
    )
    result = calculate_tax(case(row))
    assert result.actual[0].liability_minor == 87_500_000
    assert result.actual[0].payment is None
    assert tuple(item.due_on for item in result.actual[0].settlements) == due
    assert [(item.on, item.amount_minor) for item in result.postings] == [
        (on, -21_875_000) for on in due
    ]
    (before_close,) = reconcile_cash(
        {ACCOUNT: 0}, result.postings[:2], start=START, end=END
    )
    assert before_close.closing_minor == -43_750_000
    hypothetical = result.unlevered[0].settlements[0].posting
    assert hypothetical is not None
    with pytest.raises(ValueError, match="Hypothetical"):
        result.combine_cash((hypothetical,))
    with pytest.raises(ValueError, match="ordered"):
        late = TaxInstalmentPlan(EVIDENCE, (date(2026, 10, 15), *due[1:]))
        calculate_tax(case(replace(row, actual_instalments=late)))
    with pytest.raises(ValueError, match="profit band"):
        large = replace(row.operating[0], amount_minor=2_000_000_001)
        calculate_tax(case(replace(row, operating=(large,))))


def _cash_case(treatment="deduct", refund=False):
    sale = VATInvoice(
        "customer",
        date(2026, 9, 15),
        date(2026, 9, 15),
        date(2026, 12, 1),
        1_000_000,
        200_000,
        EVIDENCE,
    )
    purchase = VATInvoice(
        "supplier",
        date(2026, 9, 20),
        date(2026, 9, 20),
        date(2026, 9, 25),
        -300_000,
        -60_000,
        EVIDENCE,
        VATPurchaseTerms(
            date(2026, 9, 20), date(2026, 9, 20), date(2026, 9, 25), EVIDENCE
        ),
    )
    interest = InterestWithholding(
        "interest", date(2026, 10, 15), 100_000, treatment, EVIDENCE
    )
    vat = UKVAT(
        EVIDENCE,
        (purchase,) if refund else (sale, purchase),
        (
            TaxRemittance(
                date(2026, 9, 30), date(2026, 11, 20 if refund else 6), EVIDENCE
            ),
        ),
    )
    withholding = UKWithholding(
        EVIDENCE,
        (interest,),
        (TaxRemittance(date(2026, 12, 31), date(2027, 1, 13), EVIDENCE),)
        if treatment == "deduct"
        else (),
    )
    inputs = replace(
        case(period(START, END, 0)),
        scope=replace(SCOPE, vat_excluded=False, withholding_excluded=False),
        vat=vat,
        withholding=withholding,
    )
    return inputs, (
        CashPosting("supplier", ACCOUNT, purchase.cash_on, purchase.net_minor),
        CashPosting("interest", ACCOUNT, interest.on, -interest.gross_minor),
        *(
            (CashPosting("customer", ACCOUNT, sale.cash_on, sale.net_minor),)
            if not refund
            else ()
        ),
    )


@pytest.mark.parametrize(
    ("treatment", "refund", "closing"),
    [
        ("deduct", False, 2_600_000),
        ("uk_corporate_exception", False, 2_600_000),
        ("deduct", True, 1_600_000),
    ],
)
def test_ancillary_cash_replaces_gross_and_preserves_timing(treatment, refund, closing):
    inputs, base = _cash_case(treatment, refund)
    result = calculate_tax(inputs)
    (vat,) = result.vat_returns
    assert vat.balance_minor == (-60_000 if refund else 140_000)
    assert vat.output_vat_minor == (0 if refund else 200_000)
    assert vat.recoverable_vat_minor == 60_000
    assert vat.due_on == (None if refund else date(2026, 11, 7))
    if treatment == "deduct":
        (wht,) = result.withholding_returns
        assert wht.due_on == date(2027, 1, 14)
        assert wht.withheld_by_tax_year == ((date(2026, 4, 6), 20_000),)
    else:
        assert result.withholding_returns == ()
    postings = result.combine_cash(base)
    assert [p.amount_minor for p in postings if p.on == date(2026, 10, 15)] == [
        -80_000 if treatment == "deduct" else -100_000,
    ]
    first = tuple(p for p in postings if p.on <= date(2026, 11, 6))
    (short_cash,) = reconcile_cash(
        {ACCOUNT: 2_000_000}, first, start=START, end=date(2026, 11, 6)
    )
    assert short_cash.closing_minor == (
        1_560_000 if refund else (1_420_000 if treatment == "deduct" else 1_400_000)
    )
    (balance,) = reconcile_cash({ACCOUNT: 2_000_000}, postings, start=START, end=END)
    assert balance.closing_minor == closing
    with pytest.raises(ValueError, match="original evidenced cash"):
        result.combine_cash(postings)
    with pytest.raises(ValueError, match="original evidenced cash"):
        result.combine_cash((replace(base[0], amount_minor=-360_000), *base[1:]))


def test_rejects_unsupported_ancillary_inputs():
    inputs, _ = _cash_case()
    assert inputs.vat and inputs.withholding
    with pytest.raises(ValueError, match="explicit VAT"):
        calculate_tax(replace(inputs, scope=SCOPE))
    with pytest.raises(ValueError, match="deadline"):
        late = TaxRemittance(date(2026, 9, 30), date(2026, 11, 8), EVIDENCE)
        calculate_tax(replace(inputs, vat=replace(inputs.vat, remittances=(late,))))
    with pytest.raises(ValueError, match="one tax adjustment"):
        duplicated = replace(inputs.vat, invoices=inputs.vat.invoices * 2)
        calculate_tax(replace(inputs, vat=duplicated))
    with pytest.raises(ValueError, match="exactly representable"):
        replace(inputs.withholding.interest[0], gross_minor=99_999)


def test_ct61_splits_tax_years_and_truncates_at_accounting_close():
    first = date(2025, 7, 1)
    end = date(2026, 6, 30)
    # Both dates belong to the same ordinary return with separate tax-year detail.
    interest = tuple(
        InterestWithholding(f"gross-{day}", date(2026, 4, day), 100, "deduct", EVIDENCE)
        for day in (5, 6)
    )
    inputs = case(
        period(first, end, 0), opening=TaxOpening(date(2025, 6, 30), EVIDENCE)
    )
    result = calculate_tax(
        replace(
            inputs,
            scope=replace(SCOPE, withholding_excluded=False),
            withholding=UKWithholding(
                EVIDENCE, interest, (TaxRemittance(end, date(2026, 7, 13), EVIDENCE),)
            ),
        )
    )
    (quarter,) = result.withholding_returns
    assert quarter.withheld_by_tax_year == (
        (date(2025, 4, 6), 20),
        (date(2026, 4, 6), 20),
    )
    assert quarter.due_on == date(2026, 7, 14)
    end = date(2026, 5, 31)
    first = date(2025, 6, 1)
    stub = case(period(first, end, 0), opening=TaxOpening(date(2025, 5, 31), EVIDENCE))
    result = calculate_tax(
        replace(
            stub,
            scope=replace(SCOPE, withholding_excluded=False),
            withholding=UKWithholding(
                EVIDENCE, interest, (TaxRemittance(end, date(2026, 6, 12), EVIDENCE),)
            ),
        )
    )
    assert result.withholding_returns[0].due_on == date(2026, 6, 14)


def test_cir_release_cannot_exceed_remaining_capacity():
    opening = TaxOpening(
        date(2026, 3, 31), EVIDENCE, restricted_interest_minor=60_000_000
    )
    row = replace(
        period(START, END, 0, 200_000_000),
        interest_determination=TaxInterestDetermination(
            EVIDENCE, 200_000_000, 0, 60_000_000, 60_000_000, EVIDENCE
        ),
    )
    with pytest.raises(ValueError, match="remaining evidenced capacity"):
        calculate_tax(case(row, opening=opening))


def test_instalments_reject_known_first_large_year():
    dates = (
        date(2026, 10, 14),
        date(2027, 1, 14),
        date(2027, 4, 14),
        date(2027, 7, 14),
    )
    plan = TaxInstalmentPlan(EVIDENCE, dates)
    first = period(date(2025, 4, 1), date(2026, 3, 31), 0)
    second = replace(
        period(START, END, 350_000_000),
        actual_instalments=plan,
        unlevered_instalments=plan,
    )
    opening = TaxOpening(date(2025, 3, 31), EVIDENCE)
    with pytest.raises(ValueError, match="first-large-year"):
        calculate_tax(case(first, second, opening=opening))


@pytest.mark.parametrize(
    ("on", "supported"),
    [
        (date(2025, 4, 5), False),
        (date(2025, 4, 6), True),
        (date(2025, 4, 7), True),
        (date(2027, 3, 30), True),
        (date(2027, 3, 31), True),
        (date(2027, 4, 1), False),
        (date(2027, 4, 6), False),
    ],
)
def test_withholding_public_date_window(on, supported):
    if supported:
        interest = InterestWithholding("gross", on, 100_000, "deduct", EVIDENCE)
        assert interest.withheld_minor == 20_000
    else:
        for treatment in ("deduct", "uk_corporate_exception"):
            with pytest.raises(ValueError, match="dated withholding profile"):
                InterestWithholding("gross", on, 100_000, treatment, EVIDENCE)


def _vat_purchase(invoice, remittances):
    start = date(2026, 1, 1)
    end = date(2026, 12, 31)
    return replace(
        case(period(start, end, 0), opening=TaxOpening(date(2025, 12, 31), EVIDENCE)),
        scope=replace(SCOPE, vat_excluded=False),
        vat=UKVAT(EVIDENCE, (invoice,), remittances),
    )


def _january_purchase(paid):
    january = date(2026, 1, 15)
    return VATInvoice(
        "supplier",
        january,
        january,
        paid,
        -10_000_000,
        -2_000_000,
        EVIDENCE,
        VATPurchaseTerms(january, january, january, EVIDENCE),
    )


def test_late_vat_repayment_and_restoration_follow_return_periods():
    invoice = _january_purchase(date(2026, 12, 3))
    returns = (
        TaxRemittance(date(2026, 3, 31), date(2026, 4, 28), EVIDENCE),
        TaxRemittance(
            date(2026, 9, 30), date(2026, 11, 6), EVIDENCE, filed_on=date(2026, 11, 6)
        ),
        TaxRemittance(date(2026, 12, 31), date(2027, 1, 28), EVIDENCE),
    )
    for index in (0, 2):
        invalid_refund = replace(
            returns[index], filed_on=returns[index].on.replace(day=30)
        )
        invalid_returns = (*returns[:index], invalid_refund, *returns[index + 1 :])
        with pytest.raises(ValueError, match="refund cannot precede"):
            calculate_tax(_vat_purchase(invoice, invalid_returns))
    result = calculate_tax(_vat_purchase(invoice, returns))
    assert [
        (
            row.period_end.month,
            row.recoverable_vat_minor,
            row.vat_clawback_minor,
            row.vat_restored_minor,
            row.balance_minor,
        )
        for row in result.vat_returns
    ] == [
        (3, 2_000_000, 0, 0, -2_000_000),
        (9, -2_000_000, 2_000_000, 0, 2_000_000),
        (12, 2_000_000, 0, 2_000_000, -2_000_000),
    ]
    assert all(row.output_vat_minor == 0 for row in result.vat_returns)
    assert result.vat_returns[1].due_on == date(2026, 11, 7)
    postings = result.combine_cash(
        (CashPosting("supplier", ACCOUNT, invoice.cash_on, invoice.net_minor),)
    )
    assert [(p.on, p.amount_minor) for p in postings] == [
        (date(2026, 4, 28), 2_000_000),
        (date(2026, 11, 6), -2_000_000),
        (date(2026, 12, 3), -10_000_000),
        (date(2026, 12, 3), -2_000_000),
        (date(2027, 1, 28), 2_000_000),
    ]
    for remittance in (
        replace(returns[1], filed_on=None),
        replace(returns[1], filed_on=invoice.cash_on),
    ):
        with pytest.raises(ValueError, match="prior clawback filing"):
            calculate_tax(_vat_purchase(invoice, (returns[0], remittance, returns[2])))


@pytest.mark.parametrize("day", [14, 15])
def test_purchase_paid_on_or_before_six_month_boundary(day):
    invoice = _january_purchase(date(2026, 7, day))
    returns = (TaxRemittance(date(2026, 3, 31), date(2026, 4, 28), EVIDENCE),)
    (row,) = calculate_tax(_vat_purchase(invoice, returns)).vat_returns
    assert row.recoverable_vat_minor == 2_000_000
    assert row.vat_clawback_minor == 0


def test_purchase_paid_after_boundary_in_same_return_fails_closed():
    invoice = _january_purchase(date(2026, 7, 16))
    with pytest.raises(ValueError, match="prior clawback filing"):
        calculate_tax(_vat_purchase(invoice, ()))
    with pytest.raises(ValueError, match="requires evidenced"):
        replace(invoice, purchase_terms=None)


@pytest.mark.parametrize(
    ("invoiced_on", "payable_on", "point", "repayment"),
    [
        (date(2026, 1, 29), date(2026, 1, 15), date(2026, 1, 29), date(2026, 7, 29)),
        (date(2026, 1, 30), date(2026, 1, 15), date(2026, 1, 15), date(2026, 7, 15)),
        (date(2026, 1, 30), date(2026, 2, 4), date(2026, 1, 15), date(2026, 8, 4)),
        (date(2026, 1, 15), date(2026, 8, 31), date(2026, 1, 15), date(2027, 2, 28)),
    ],
)
def test_clawback_relevant_date_uses_purchase_terms(
    invoiced_on, payable_on, point, repayment
):
    terms = VATPurchaseTerms(date(2026, 1, 15), invoiced_on, payable_on, EVIDENCE)
    assert terms.tax_point == point
    assert terms.repayment_on == repayment
    # A date supported as invoice evidence must not replace the actual tax point.
    if invoiced_on != point:
        invoice = _january_purchase(date(2026, 3, 1))
        with pytest.raises(ValueError, match="must match the terms"):
            replace(
                invoice,
                tax_point=invoiced_on,
                evidenced_on=invoiced_on,
                purchase_terms=terms,
            )


def test_instalments_include_exactly_twenty_million():
    due = (date(2026, 10, 14), date(2027, 1, 14), date(2027, 4, 14), date(2027, 7, 14))
    plan = TaxInstalmentPlan(EVIDENCE, due)
    row = replace(
        period(START, END, 2_000_000_000),
        actual_instalments=plan,
        unlevered_instalments=plan,
    )
    result = calculate_tax(case(row))
    assert result.actual[0].liability_minor == 500_000_000
    assert [(p.on, p.amount_minor) for p in result.postings] == [
        (day, -125_000_000) for day in due
    ]


def test_known_first_large_year_uses_ordinary_due_date():
    first = period(date(2025, 4, 1), date(2026, 3, 31), 0)
    second = period(START, END, 200_000_000, paid=PAID)
    result = calculate_tax(
        case(first, second, opening=TaxOpening(date(2025, 3, 31), EVIDENCE))
    )
    for row in (result.actual[-1], result.unlevered[-1]):
        assert row.due_on == date(2028, 1, 1)
        assert row.liability_minor == 50_000_000
    assert [(p.on, p.amount_minor) for p in result.postings] == [(PAID, -50_000_000)]


def test_first_large_qualification_is_separate_by_basis():
    first_due = (
        date(2025, 10, 14),
        date(2026, 1, 14),
        date(2026, 4, 14),
        date(2026, 7, 14),
    )
    first = replace(
        period(date(2025, 4, 1), date(2026, 3, 31), 200_000_000, 100_000_000),
        actual_paid_on=date(2026, 12, 30),
        unlevered_instalments=TaxInstalmentPlan(EVIDENCE, first_due),
    )
    second_due = (
        date(2026, 10, 14),
        date(2027, 1, 14),
        date(2027, 4, 14),
        date(2027, 7, 14),
    )
    second = replace(
        period(START, END, 200_000_000),
        actual_paid_on=PAID,
        unlevered_instalments=TaxInstalmentPlan(EVIDENCE, second_due),
    )
    result = calculate_tax(
        case(first, second, opening=TaxOpening(date(2025, 3, 31), EVIDENCE))
    )
    assert result.actual[-1].due_on == date(2028, 1, 1)
    assert tuple(item.due_on for item in result.unlevered[-1].settlements) == second_due
