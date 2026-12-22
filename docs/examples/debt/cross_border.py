"""Compare a EUR project's USD financing with and without settlement hedges."""

from datetime import date

from lconrg import (
    CashAccount,
    CrossBorderPeriod,
    DebtAmount,
    DebtFacility,
    DebtRateReset,
    FloatingDebtRate,
    FxForward,
    FxQuote,
    schedule_debt,
    settle_cross_border,
)


def compare_funding() -> None:
    """Reconcile the two paths to independently calculated whole cents."""
    start = date(2026, 1, 1)
    july = date(2026, 7, 1)
    maturity = date(2027, 1, 1)
    facility = DebtFacility(
        facility_id="senior",
        account=CashAccount("project", "debt", "USD"),
        start=start,
        conversion=start,
        maturity=maturity,
        commitment_minor=100_000,
        rate=FloatingDebtRate(
            (DebtRateReset(start, 0.100829), DebtRateReset(july, 0.099185)),
            margin=0,
        ),
        payment_dates=(july,),
        draws=(DebtAmount(start, 100_000),),
        prepayments=(DebtAmount(july, 20_000),),
    )
    opening, first, last = schedule_debt((facility,)).facilities[0].periods
    for hedged in (False, True):
        july_terms = CrossBorderPeriod(
            first,
            FxQuote(july, "USD", "EUR", 1.10),
            50_000,
            interest_swap_minor=1_000 if hedged else 0,
            fx_forward=FxForward(15_000, FxQuote(july, "USD", "EUR", 0.95))
            if hedged
            else None,
            collateral_cash_minor=-4_000 if hedged else 0,
            trapped_cash_floor_minor=3_000,
            dividend_request_minor=20_000,
            repatriation_limit_minor=10_000,
            dividend_withholding_rate=0.10,
        )
        final_terms = CrossBorderPeriod(
            last,
            FxQuote(maturity, "USD", "EUR", 1.00),
            90_000,
            collateral_cash_minor=4_000 if hedged else 0,
            dividend_request_minor=50_000,
            repatriation_limit_minor=50_000,
            dividend_withholding_rate=0.10,
        )
        rows = settle_cross_border(
            (july_terms, final_terms),
            opening_spot=FxQuote(start, "USD", "EUR", 0.90),
            opening_debt_minor=opening.closing_minor,
        )
        actual = [
            (
                row.debt_service_cash_minor,
                row.closing_collateral_minor,
                row.gross_dividend_minor,
                row.dividend_withholding_minor,
                row.net_dividend_minor,
                row.closing_cash_minor,
                row.noncash_fx_expense_minor,
            )
            for row in rows
        ]
        expected = (
            [
                (24_150, 4_000, 10_000, 1_000, 9_000, 11_850, 20_000),
                (84_000, 0, 21_850, 2_185, 19_665, 0, -8_000),
            ]
            if hedged
            else [
                (27_500, 0, 10_000, 1_000, 9_000, 12_500, 20_000),
                (84_000, 0, 18_500, 1_850, 16_650, 0, -8_000),
            ]
        )
        if actual != expected:
            raise AssertionError((hedged, actual, expected))


if __name__ == "__main__":
    compare_funding()
