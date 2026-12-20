"""Reconcile a synthetic sterling facility from first draw to maturity."""

from datetime import date

from lconrg import (
    CashAccount,
    ConstructionSpend,
    ConstructionTerms,
    DebtAmount,
    DebtFacility,
    DebtRateReset,
    FloatingDebtRate,
    reconcile_cash,
    schedule_construction,
    schedule_debt,
)


def construction_to_term() -> None:
    """Check independently derived principal and cash totals in pence."""
    start, cod, maturity = date(2027, 1, 1), date(2027, 4, 1), date(2027, 10, 1)
    july = date(2027, 7, 1)
    account = CashAccount("example-project", "project-cash", "GBP")
    funding = schedule_construction(
        ConstructionTerms(account, cod, cod, 0, 90_000),
        (
            ConstructionSpend(start, base_build_minor=60_000),
            ConstructionSpend(date(2027, 3, 1), base_build_minor=30_000),
        ),
    )
    facility = DebtFacility(
        facility_id="construction-to-term",
        account=account,
        start=start,
        conversion=cod,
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
        draws=tuple(
            DebtAmount(row.on, row.debt_draw_minor)
            for row in funding.draws
            if row.debt_draw_minor
        ),
        fees=(DebtAmount(july, 300),),
    )
    result = schedule_debt((facility,))
    rows = {row.end: row for row in result.facilities[0].periods}
    actual = (
        rows[cod].capitalised_interest_minor,
        rows[cod].commitment_fee_minor,
        rows[cod].closing_minor,
        rows[july].cash_interest_minor,
        rows[maturity].cash_interest_minor,
        rows[maturity].balloon_minor,
        rows[maturity].closing_minor,
    )
    expected = (1_660, 447, 91_660, 2_780, 2_108, 91_660, 0)
    if actual != expected:
        raise AssertionError(f"Debt movements differ: {actual} != {expected}")

    (cash,) = reconcile_cash(
        {account: 0},
        result.postings_with_construction(funding, facility_id=facility.facility_id),
        start=start,
        end=maturity,
    )
    actual_cash = (cash.receipts_minor, cash.payments_minor, cash.closing_minor)
    expected_cash = (90_000, 188_495, -98_495)
    if actual_cash != expected_cash:
        raise AssertionError(f"Cash differs: {actual_cash} != {expected_cash}")


if __name__ == "__main__":
    construction_to_term()
    print("Construction debt and cash reconcile to the penny.")
