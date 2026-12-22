from datetime import date, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from lconrg import (
    CashAccount,
    CashPosting,
    DebtAmount,
    DebtFacility,
    FinanceCashFlows,
    FinanceFacility,
    FinancePeriod,
    FinanceReserve,
    FixedDebtRate,
    calculate_finance,
    reconcile_cash,
    schedule_debt,
)

START = date(2027, 1, 1)
END = START + timedelta(days=30)
ACCOUNT = CashAccount("project", "cash", "EUR")
RESERVE = CashAccount("project", "reserve", "EUR")


def test_independent_waterfall_example():
    example = (
        Path(__file__).resolve().parents[1] / "docs/examples/debt/project_waterfall.py"
    )
    run_path(str(example), run_name="__main__")


def test_project_opening_debt_cash_and_distribution_floor():
    debt = schedule_debt(
        (
            DebtFacility(
                facility_id="senior",
                account=ACCOUNT,
                start=START,
                conversion=START,
                maturity=END,
                commitment_minor=1_000,
                rate=FixedDebtRate(0.12),
                payment_dates=(),
                day_count="act_360",
                draws=(DebtAmount(START, 1_000),),
            ),
        )
    ).facilities[0]
    draw, *service = debt.postings
    opening = reconcile_cash({ACCOUNT: 0}, (draw,), start=START, end=START)[0]
    tax = CashPosting("tax", ACCOUNT, END, -25, accrual_id="tax-period")
    receipt = CashPosting("receipt", ACCOUNT, END, 100)
    (row,) = calculate_finance(
        ACCOUNT,
        start=START + timedelta(days=1),
        periods=(
            FinancePeriod(
                END,
                distribution_request_minor=999,
                distribution_limit_minor=999,
                distribution_cash_floor_minor=20,
            ),
        ),
        opening_cash_minor=opening.closing_minor,
        facilities=(FinanceFacility("senior", "senior", 0, tuple(service)),),
        cash_flows=FinanceCashFlows(receipts=(receipt,), taxes=(tax,)),
    )
    assert row.facilities[0].paid_minor == 1_010
    assert row.cfads_minor == 75
    assert row.distribution_paid_minor == 45
    assert row.cash.closing_minor == 20


def test_opening_arrears_and_zero_cash_do_not_enable_distribution():
    periods = (
        FinancePeriod(
            START, distribution_request_minor=99, distribution_limit_minor=99
        ),
        FinancePeriod(END, distribution_request_minor=99, distribution_limit_minor=99),
    )
    first, last = calculate_finance(
        ACCOUNT,
        start=START,
        periods=periods,
        facilities=(FinanceFacility("junior", "junior", 0, opening_arrears_minor=100),),
        cash_flows=FinanceCashFlows(
            receipts=(CashPosting("receipt", ACCOUNT, END, 101),)
        ),
    )
    assert (first.cash.closing_minor, first.facilities[0].closing_arrears_minor) == (
        0,
        100,
    )
    assert first.distribution_paid_minor == 0
    assert last.facilities[0].paid_minor == 100
    assert last.distribution_paid_minor == 1


def test_reject_out_of_period_and_duplicate_cash_even_across_categories():
    cash = CashPosting("source", ACCOUNT, END, -10)
    with pytest.raises(ValueError, match="Duplicate posting"):
        calculate_finance(
            ACCOUNT,
            start=START,
            periods=(FinancePeriod(END),),
            cash_flows=FinanceCashFlows(taxes=(cash,)),
            facilities=(FinanceFacility("senior", "senior", 0, (cash,)),),
        )
    with pytest.raises(ValueError, match="outside the period"):
        calculate_finance(
            ACCOUNT,
            start=START,
            periods=(FinancePeriod(START),),
            cash_flows=FinanceCashFlows(maintenance=(cash,)),
        )


def test_reject_ambiguous_subordinate_priority_and_missing_reserve_rule():
    with pytest.raises(ValueError, match="priorities must be unique"):
        calculate_finance(
            ACCOUNT,
            start=START,
            periods=(FinancePeriod(END),),
            facilities=(
                FinanceFacility("j", "junior", 1),
                FinanceFacility("h", "shareholder", 1),
            ),
        )
    with pytest.raises(ValueError, match="one requirement per reserve"):
        calculate_finance(
            ACCOUNT,
            start=START,
            periods=(FinancePeriod(END),),
            reserves=(FinanceReserve(RESERVE, 1),),
        )


def test_foreign_service_cannot_mix_with_local_cash():
    usd = CashAccount("project", "debt", "USD")
    service = CashPosting("service", usd, END, -10)
    with pytest.raises(ValueError, match="No opening balance"):
        calculate_finance(
            ACCOUNT,
            start=START,
            periods=(FinancePeriod(END),),
            facilities=(FinanceFacility("usd", "senior", 1, (service,)),),
        )


def test_immutable_posting_inputs_preserve_service_and_cash_controls():
    due = CashPosting("service", ACCOUNT, END, -6)
    withholding = CashPosting("tax", ACCOUNT, END, -1)
    service = [due]
    facility = FinanceFacility("senior", "senior", 1, service)
    flows = FinanceCashFlows(taxes=iter((withholding,)))
    service.append(CashPosting("invalid mutated service", ACCOUNT, END, 10))
    (row,) = calculate_finance(
        ACCOUNT,
        start=START,
        periods=(
            FinancePeriod(
                END, distribution_request_minor=10, distribution_limit_minor=10
            ),
        ),
        opening_cash_minor=10,
        cash_flows=flows,
        facilities=(facility,),
    )
    assert row.facilities[0].paid_minor == 6
    assert row.taxes_minor == -1
    assert row.distribution_paid_minor == 3
