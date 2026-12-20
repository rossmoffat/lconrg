"""Compare two years of standalone UK corporation tax through the public API."""

from datetime import date

from lconrg import (
    CashAccount,
    TaxAccrual,
    TaxAsset,
    TaxOpening,
    TaxSale,
    UKTaxCase,
    UKTaxPeriod,
    UKTaxScope,
    calculate_tax,
    reconcile_cash,
)


def main() -> None:
    """Run the synthetic two-period workbook case in nominal pence."""
    account = CashAccount("uk-example", "operating", "GBP")
    evidence = "Synthetic workbook assumptions"
    first_close = date(2026, 3, 31)
    second_close = date(2027, 3, 31)
    payment = date(2027, 12, 30)
    case = UKTaxCase(
        "two-year-tax",
        account,
        "uk-ct-2025-26-v1",
        UKTaxScope(
            evidence,
            standalone_uk_trade=True,
            full_ordinary_wda=True,
            maximum_eligible_loss_relief=True,
            simple_trading_interest=True,
            vat_excluded=True,
            withholding_excluded=True,
        ),
        TaxOpening(date(2025, 3, 31), evidence),
        (
            UKTaxPeriod(
                "ap-2026",
                date(2025, 4, 1),
                first_close,
                (TaxAccrual("op-1", first_close, 100_000, "trade", evidence),),
                (
                    TaxAccrual(
                        "i-1", first_close, 1_000_000, "eligible_interest", evidence
                    ),
                ),
                additions=(
                    TaxAsset(
                        "MA", date(2025, 5, 1), "main", 4_000_000, "cap-1", evidence
                    ),
                    TaxAsset(
                        "MB", date(2025, 6, 1), "main", 6_000_000, "cap-2", evidence
                    ),
                    TaxAsset(
                        "SC", date(2025, 9, 1), "special", 5_000_000, "cap-3", evidence
                    ),
                ),
            ),
            UKTaxPeriod(
                "ap-2027",
                date(2026, 4, 1),
                second_close,
                (TaxAccrual("op-2", second_close, 11_010_000, "trade", evidence),),
                (
                    TaxAccrual(
                        "i-2", second_close, 1_000_000, "eligible_interest", evidence
                    ),
                ),
                sales=(
                    TaxSale(
                        "MA", date(2026, 10, 1), 3_000_000, "sale-1", evidence, True
                    ),
                ),
                unlevered_paid_on=payment,
                actual_paid_on=payment,
            ),
        ),
    )
    schedule = calculate_tax(case)
    for basis, periods in (
        ("unlevered", schedule.unlevered),
        ("actual", schedule.actual),
    ):
        for row, pools in zip(periods, schedule.pools, strict=True):
            print(
                basis, row.period.end, "profit before losses", row.before_losses_minor
            )
            print("closing pools", [pool.closing_minor for pool in pools])
            print("losses used", sum(loss.used_minor for loss in row.losses))
            print("tax liability", row.liability_minor, "nominal due date", row.due_on)
    (balance,) = reconcile_cash(
        {account: 2_000_000},
        schedule.postings,
        start=date(2027, 12, 1),
        end=date(2027, 12, 31),
    )
    print("Actual December closing cash", balance.closing_minor)


if __name__ == "__main__":
    main()
