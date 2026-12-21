from dataclasses import replace
from datetime import date, datetime
from fractions import Fraction

import pytest

from lconrg import (
    CashAccount,
    CashPosting,
    IrishInterestLimit,
    IrishInterestWithholding,
    IrishPlantAsset,
    IrishTaxCase,
    IrishTaxPaymentPlan,
    IrishTaxPeriod,
    IrishTaxScope,
    IrishVAT,
    IrishVATInvoice,
    IrishWithholding,
    TaxAccrual,
    TaxInterestDetermination,
    TaxRemittance,
    UKTaxScope,
    calculate_tax,
    reconcile_cash,
)

ACCOUNT = CashAccount("irish-fixture", "operating", "EUR")
EVIDENCE = "Independent synthetic Irish workbook"
PRELIMINARY = date(2026, 11, 20)
BALANCE = date(2027, 9, 20)
PLAN = IrishTaxPaymentPlan(EVIDENCE, PRELIMINARY, BALANCE)
SCOPE = IrishTaxScope(
    EVIDENCE,
    ordinary_irish_trade=True,
    no_opening_loss_or_interest_balances=True,
    same_trade_carryforward_only=True,
    small_company_current_year_ros=True,
    vat_excluded=True,
    withholding_excluded=True,
)


def period(year, operating, interest, *, actual=None, unlevered=None):
    start, end = date(year, 1, 1), date(year, 12, 31)
    return IrishTaxPeriod(
        str(year),
        start,
        end,
        (TaxAccrual(f"trade-{year}", end, operating, "trade", EVIDENCE),),
        (TaxAccrual(f"interest-{year}", end, interest, "eligible_interest", EVIDENCE),),
        IrishInterestLimit(EVIDENCE, "de_minimis"),
        unlevered_payments=unlevered,
        actual_payments=actual,
    )


def case(*periods):
    return IrishTaxCase(
        "review", ACCOUNT, "ie-ct-2025-26-v1", SCOPE, 0, 0, EVIDENCE, periods
    )


@pytest.fixture
def workbook():
    inputs = case(
        period(2025, -10_000_000, 5_000_000),
        period(2026, 40_000_000, 10_000_000, actual=PLAN, unlevered=PLAN),
    )
    jan, mar = date(2026, 1, 15), date(2026, 3, 15)
    sale = IrishVATInvoice("sale", jan, jan, jan, 2_000_000, 460_000, EVIDENCE)
    purchase = IrishVATInvoice("purchase", jan, jan, jan, -800_000, -184_000, EVIDENCE)
    refund = IrishVATInvoice("later", mar, mar, mar, -100_000, -23_000, EVIDENCE)
    vat = IrishVAT(
        EVIDENCE,
        (sale, purchase, refund),
        (
            TaxRemittance(date(2026, 2, 28), date(2026, 3, 20), EVIDENCE),
            TaxRemittance(
                date(2026, 4, 30), date(2026, 5, 15), EVIDENCE, date(2026, 5, 10)
            ),
        ),
    )
    # The 2025 debit is an accrued expense whose gross cash falls outside the case.
    interest = IrishInterestWithholding(
        "gross-interest", date(2026, 11, 15), 10_000_000, EVIDENCE
    )
    return replace(
        inputs,
        scope=replace(SCOPE, vat_excluded=False, withholding_excluded=False),
        vat=vat,
        withholding=IrishWithholding(EVIDENCE, (interest,)),
    )


def test_two_period_trade_loss_and_actual_cash(workbook):
    schedule = calculate_tax(workbook)
    u1, u2 = schedule.unlevered
    a1, a2 = schedule.actual
    assert (u1.liability_minor, a1.liability_minor) == (0, 0)
    assert (u1.losses[0].created_minor, a1.losses[0].created_minor) == (
        10_000_000,
        15_000_000,
    )
    assert a2.interest_minor == 10_000_000
    assert (u2.losses[0].used_minor, a2.losses[0].used_minor) == (
        10_000_000,
        15_000_000,
    )
    assert (u2.losses[0].closing_minor, a2.losses[0].closing_minor) == (0, 0)
    assert (u2.taxable_minor, a2.taxable_minor) == (30_000_000, 15_000_000)
    assert (u2.liability_minor, a2.liability_minor) == (3_750_000, 1_875_000)
    assert a2.financial_years[0].tax_minor == Fraction(1_875_000)
    assert [
        (row.period_end, row.due_on, row.posting.on, row.posting.amount_minor)
        for row in a2.settlements
    ] == [
        (date(2026, 12, 31), date(2026, 11, 23), PRELIMINARY, -1_687_500),
        (date(2026, 12, 31), date(2027, 9, 23), BALANCE, -187_500),
    ]
    assert [row.balance_minor for row in u2.settlements] == [3_375_000, 375_000]
    assert [row.balance_minor for row in schedule.withholding_returns] == [
        1_800_000,
        200_000,
    ]
    feb, apr = [row for row in schedule.vat_returns if row.balance_minor]
    assert (feb.period_end, feb.output_vat_minor, feb.recoverable_vat_minor) == (
        date(2026, 2, 28),
        460_000,
        184_000,
    )
    assert feb.due_on == date(2026, 3, 23)
    assert feb.posting.amount_minor == -276_000
    assert (apr.due_on, apr.posting.on, apr.posting.amount_minor) == (
        None,
        date(2026, 5, 15),
        23_000,
    )
    base = (
        CashPosting("sale", ACCOUNT, date(2026, 1, 15), 2_000_000),
        CashPosting("purchase", ACCOUNT, date(2026, 1, 15), -800_000),
        CashPosting("later", ACCOUNT, date(2026, 3, 15), -100_000),
        CashPosting("gross-interest", ACCOUNT, date(2026, 11, 15), -10_000_000),
    )
    with pytest.raises(ValueError, match="original evidenced cash posting"):
        schedule.combine_cash(base[:-1])
    cash = schedule.combine_cash(base)
    lender = next(posting for posting in cash if "lender" in posting.posting_id)
    assert lender.amount_minor == -8_000_000
    assert (
        sum(posting.amount_minor for posting in cash if "vat" in posting.posting_id)
        == 0
    )
    assert (
        sum(posting.amount_minor for posting in cash if posting.on == PRELIMINARY)
        == -3_487_500
    )
    assert (
        sum(posting.amount_minor for posting in cash if posting.on == BALANCE)
        == -387_500
    )
    (balance,) = reconcile_cash(
        {ACCOUNT: 20_000_000}, cash, start=date(2026, 1, 1), end=BALANCE
    )
    assert balance.closing_minor == 9_225_000


def test_above_de_minimis_has_no_three_million_deduction_floor():
    ap = replace(
        period(2026, 200_000_000, 400_000_000, actual=PLAN, unlevered=PLAN),
        interest_limit=IrishInterestLimit(
            EVIDENCE,
            "ordinary_30_percent",
            200_000_000,
            standalone_exemption_unavailable=True,
        ),
    )
    result = calculate_tax(case(ap))
    (actual,) = result.actual
    assert actual.interest.deduction_minor == 60_000_000
    assert (
        actual.interest.disallowed_minor == actual.interest.closing_minor == 340_000_000
    )
    assert actual.taxable_minor == 140_000_000
    assert actual.liability_minor == 17_500_000
    assert [row.balance_minor for row in actual.settlements] == [15_750_000, 1_750_000]
    assert result.unlevered[0].liability_minor == 25_000_000


def test_de_minimis_boundary_and_later_restricted_interest_rejected():
    first = period(2025, 0, 300_000_000)
    assert calculate_tax(case(first)).actual[0].interest.deduction_minor == 300_000_000
    first = replace(
        first, finance=(replace(first.finance[0], amount_minor=300_000_001),)
    )
    with pytest.raises(ValueError, match="de minimis"):
        calculate_tax(case(first))
    first = replace(
        first,
        interest_limit=IrishInterestLimit(
            EVIDENCE, "ordinary_30_percent", 0, standalone_exemption_unavailable=True
        ),
    )
    result = calculate_tax(case(first))
    assert result.actual[0].interest.closing_minor == 300_000_001
    assert result.actual[0].losses == ()
    with pytest.raises(ValueError, match="Later periods"):
        calculate_tax(case(first, period(2026, 0, 0)))


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"prior_actual_ct_minor": 20_000_001}, "small-company"),
        ({"prior_unlevered_ct_minor": 20_000_001}, "small-company"),
        ({"rule_id": "uk-ct-2025-26-v1"}, "Irish tax profile"),
        ({"account": CashAccount("wrong", "operating", "GBP")}, "EUR cash account"),
        (
            {"scope": UKTaxScope(EVIDENCE, True, True, True, True, True, True)},
            "Irish tax profile",
        ),
    ],
)
def test_fail_closed_on_unsupported_profile_inputs(update, message):
    with pytest.raises(ValueError, match=message):
        calculate_tax(replace(case(period(2026, 0, 0)), **update))


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"end": date(2026, 11, 30)}, "full calendar years"),
        ({"end": date(2027, 1, 1)}, "dated 2025–26"),
        ({"start": datetime(2026, 1, 1)}, "date"),
        (
            {"interest_limit": TaxInterestDetermination(EVIDENCE, 200_000_000, 0)},
            "Part 35D",
        ),
        ({"finance": ()}, "explicit zeros"),
    ],
)
def test_reject_unsupported_period_inputs(update, message):
    with pytest.raises(ValueError, match=message):
        calculate_tax(case(replace(period(2026, 0, 0), **update)))


@pytest.mark.parametrize("late", ["preliminary", "balance", "withholding", "vat"])
def test_reject_late_cash(workbook, late):
    first, second = workbook.periods
    if late == "preliminary":
        plan = replace(PLAN, preliminary_on=date(2026, 11, 24))
        inputs = replace(
            workbook, periods=(first, replace(second, actual_payments=plan))
        )
    elif late == "balance":
        plan = replace(PLAN, balance_on=date(2027, 9, 24))
        inputs = replace(
            workbook, periods=(first, replace(second, actual_payments=plan))
        )
    elif late == "withholding":
        payment = replace(workbook.withholding.payments[0], on=date(2026, 11, 21))
        inputs = replace(
            workbook, withholding=replace(workbook.withholding, payments=(payment,))
        )
    else:
        positive, credit = workbook.vat.remittances
        vat = replace(
            workbook.vat, remittances=(replace(positive, on=date(2026, 3, 24)), credit)
        )
        inputs = replace(workbook, vat=vat)
    with pytest.raises(ValueError, match="deadline|preliminary bank date"):
        calculate_tax(inputs)


def test_vat_numbers_and_cash_scope_fail_closed(workbook):
    invoice = workbook.vat.invoices[0]
    with pytest.raises(ValueError, match="23%"):
        replace(invoice, vat_minor=400_000)
    with pytest.raises(ValueError, match="tax-point period"):
        replace(invoice, cash_on=date(2026, 3, 1))
    with pytest.raises(ValueError, match="VAT and withholding scope"):
        calculate_tax(replace(workbook, vat=None))
    payment = replace(workbook.withholding.payments[0], source_id=invoice.source_id)
    with pytest.raises(ValueError, match="only receive one tax adjustment"):
        calculate_tax(
            replace(workbook, withholding=IrishWithholding(EVIDENCE, (payment,)))
        )


def test_s239_withholding_does_not_increase_prior_ct_for_small_company():
    first_plan = IrishTaxPaymentPlan(EVIDENCE, date(2025, 11, 20), date(2026, 9, 20))
    inputs = case(
        period(2025, 160_000_000, 160_000_000, actual=first_plan, unlevered=first_plan),
        period(2026, 0, 0),
    )
    payment = IrishInterestWithholding(
        "first-gross", date(2025, 11, 15), 160_000_000, EVIDENCE
    )
    inputs = replace(
        inputs,
        scope=replace(SCOPE, withholding_excluded=False),
        withholding=IrishWithholding(EVIDENCE, (payment,)),
    )
    result = calculate_tax(inputs)
    assert result.unlevered[0].liability_minor == 20_000_000
    assert result.actual[0].liability_minor == 0
    assert sum(row.balance_minor for row in result.withholding_returns) == 32_000_000
    assert result.actual[1].settlements == ()


def test_reject_ebitda_inconsistent_with_supported_bridge():
    ap = replace(
        period(2026, 200_000_000, 400_000_000),
        interest_limit=IrishInterestLimit(
            EVIDENCE,
            "ordinary_30_percent",
            1_400_000_000,
            standalone_exemption_unavailable=True,
        ),
    )
    with pytest.raises(ValueError, match="EBITDA must reconcile"):
        calculate_tax(case(ap))


def test_vat_credit_requires_timely_filing_even_if_refund_arrives_later(workbook):
    positive, credit = workbook.vat.remittances
    credit = replace(credit, filed_on=date(2026, 5, 29), on=date(2026, 6, 1))
    inputs = replace(
        workbook, vat=replace(workbook.vat, remittances=(positive, credit))
    )
    with pytest.raises(ValueError, match="filed by settlement and any deadline"):
        calculate_tax(inputs)
    inputs = replace(
        inputs,
        vat=replace(inputs.vat, remittances=(positive, replace(credit, filed_on=None))),
    )
    with pytest.raises(ValueError, match="evidenced filing and refund dates"):
        calculate_tax(inputs)


def test_irish_withholding_cannot_enter_a_uk_case():
    from lconrg import TaxOpening, UKTaxCase, UKTaxPeriod, UKWithholding

    start, end = date(2025, 4, 1), date(2026, 3, 31)
    irish = IrishInterestWithholding("foreign-source", start, 1_000, EVIDENCE)
    ap = UKTaxPeriod(
        "uk-period",
        start,
        end,
        (TaxAccrual("uk-trade", end, 0, "trade", EVIDENCE),),
        (TaxAccrual("uk-interest", end, 0, "eligible_interest", EVIDENCE),),
    )
    uk = UKTaxCase(
        "uk",
        CashAccount("uk", "cash", "GBP"),
        "uk-ct-2025-26-v1",
        UKTaxScope(EVIDENCE, True, True, True, True, True, False),
        TaxOpening(date(2025, 3, 31), EVIDENCE),
        (ap,),
        withholding=UKWithholding(EVIDENCE, (irish,), ()),
    )
    with pytest.raises(ValueError, match="UK yearly interest inputs"):
        calculate_tax(uk)


def ordinary_plant(*, first_use, amount=80_000_000, opening=0, spent=None):
    return IrishPlantAsset(
        "plant",
        "plant-invoice",
        spent or date(2025, 6, 30),
        first_use,
        amount,
        amount,
        EVIDENCE,
        True,
        opening,
    )


def test_plant_expenditure_before_first_trade_use():
    prior_plan = IrishTaxPaymentPlan(EVIDENCE, date(2025, 11, 20), date(2026, 9, 20))
    plant = ordinary_plant(first_use=date(2026, 2, 1))
    inputs = case(
        period(2025, 6_000_000, 0, actual=prior_plan, unlevered=prior_plan),
        period(2026, 18_000_000, 0, actual=PLAN, unlevered=PLAN),
    )
    result = calculate_tax(replace(inputs, plant_assets=(plant,)))
    (pending,), (started,) = result.irish_plant_allowances
    assert (
        pending.opening_cost_minor,
        pending.additions_minor,
        pending.allowance_minor,
        pending.closing_cost_minor,
    ) == (
        0,
        80_000_000,
        0,
        80_000_000,
    )
    assert (
        started.opening_cost_minor,
        started.additions_minor,
        started.allowance_minor,
        started.closing_cost_minor,
    ) == (
        80_000_000,
        0,
        10_000_000,
        80_000_000,
    )
    assert (pending.unallowed_minor, started.unallowed_minor) == (
        80_000_000,
        70_000_000,
    )
    assert [p.liability_minor for p in result.actual] == [750_000, 1_000_000]
    assert result.vat_returns == result.withholding_returns == ()
    assert sum(p.amount_minor for p in result.postings) == -1_750_000


def test_fixed_ordinary_allowance_creates_and_uses_trade_loss():
    plant = ordinary_plant(first_use=date(2025, 12, 31))
    inputs = case(
        period(2025, 6_000_000, 0),
        period(2026, 18_000_000, 0, actual=PLAN, unlevered=PLAN),
    )
    result = calculate_tax(replace(inputs, plant_assets=(plant,)))
    (first,), (second,) = result.irish_plant_allowances
    assert first.allowance_minor == second.allowance_minor == 10_000_000
    assert (second.opening_claimed_minor, second.closing_claimed_minor) == (
        10_000_000,
        20_000_000,
    )
    assert second.closing_cost_minor == 80_000_000
    assert second.unallowed_minor == 60_000_000
    for rows in (result.actual, result.unlevered):
        assert rows[0].losses[0].created_minor == 4_000_000
        assert rows[0].settlements == ()
        assert rows[1].losses[0].used_minor == 4_000_000
        assert rows[1].losses[0].closing_minor == 0
        assert rows[1].taxable_minor == 4_000_000
        assert rows[1].liability_minor == 500_000
        assert [p.balance_minor for p in rows[1].settlements] == [450_000, 50_000]


def test_ordinary_plant_allowance_add_back_preserves_part35d_capacity():
    plant = ordinary_plant(
        first_use=date(2026, 4, 1), amount=800_000_000, spent=date(2026, 3, 1)
    )
    terminal = replace(
        period(2026, 1_000_000_000, 400_000_000, actual=PLAN, unlevered=PLAN),
        interest_limit=IrishInterestLimit(
            EVIDENCE,
            "ordinary_30_percent",
            1_000_000_000,
            standalone_exemption_unavailable=True,
        ),
    )
    result = calculate_tax(replace(case(terminal), plant_assets=(plant,)))
    ((row,),) = result.irish_plant_allowances
    assert row.allowance_minor == 100_000_000
    assert row.unallowed_minor == 700_000_000
    actual, unlevered = result.actual[0], result.unlevered[0]
    assert actual.interest.deduction_minor == 300_000_000
    assert actual.interest.closing_minor == 100_000_000
    assert (actual.taxable_minor, actual.liability_minor) == (600_000_000, 75_000_000)
    assert (unlevered.taxable_minor, unlevered.liability_minor) == (
        900_000_000,
        112_500_000,
    )
    assert [p.balance_minor for p in actual.settlements] == [67_500_000, 7_500_000]
    allowance_reduced_ebitda = replace(
        terminal.interest_limit, tax_ebitda_minor=900_000_000
    )
    with pytest.raises(ValueError, match="EBITDA must reconcile"):
        calculate_tax(
            replace(
                result.case,
                periods=(replace(terminal, interest_limit=allowance_reduced_ebitda),),
            )
        )


def test_eighth_plant_claim_is_capped_then_ceases_without_reducing_cost():
    plant = ordinary_plant(
        amount=7, spent=date(2018, 6, 1), first_use=date(2018, 7, 1), opening=6
    )
    inputs = replace(
        case(period(2025, 0, 0), period(2026, 0, 0)), plant_assets=(plant,)
    )
    (eighth,), (later,) = calculate_tax(inputs).irish_plant_allowances
    assert (
        eighth.opening_cost_minor,
        eighth.additions_minor,
        eighth.closing_cost_minor,
    ) == (
        7,
        0,
        7,
    )
    assert (eighth.allowance_minor, later.allowance_minor) == (1, 0)
    assert eighth.unallowed_minor == later.unallowed_minor == 0


def test_fail_closed_on_unsupported_irish_plant_and_part35d():
    plant = ordinary_plant(first_use=date(2025, 7, 1))
    inputs = case(period(2025, 0, 0))
    with pytest.raises(ValueError, match="without disposals"):
        replace(plant, ordinary_owned_trade_plant=False)
    with pytest.raises(ValueError, match="supported expenditure"):
        replace(plant, first_in_use_on=date(2025, 1, 1))
    with pytest.raises(ValueError, match="qualifying original cost"):
        replace(plant, qualifying_cost_minor=80_000_001)
    with pytest.raises(ValueError, match="Opening Irish plant claims must match"):
        calculate_tax(
            replace(inputs, plant_assets=(replace(plant, opening_claimed_minor=1),))
        )
    with pytest.raises(ValueError, match="outside the profile"):
        calculate_tax(
            replace(
                inputs, plant_assets=(replace(plant, first_in_use_on=date(2027, 1, 1)),)
            )
        )
    with pytest.raises(ValueError, match="Duplicate Irish plant asset"):
        calculate_tax(replace(inputs, plant_assets=(plant, plant)))
    with pytest.raises(ValueError, match="standalone exemption is unavailable"):
        IrishInterestLimit(EVIDENCE, "ordinary_30_percent", 1_000_000_000)
