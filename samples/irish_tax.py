"""Reproduce the standalone Irish plant allowance and trade loss example."""

from datetime import date

from lconrg import (
    CashAccount,
    IrishInterestLimit,
    IrishPlantAsset,
    IrishTaxCase,
    IrishTaxPaymentPlan,
    IrishTaxPeriod,
    IrishTaxScope,
    TaxAccrual,
    calculate_tax,
)


def main() -> None:
    """Run two calendar years in EUR cents with VAT and withholding excluded."""
    evidence = "Synthetic ordinary Irish trade and plant workbook"
    payment = IrishTaxPaymentPlan(evidence, date(2026, 11, 20), date(2027, 9, 20))
    periods = []
    for year, profit, dates in ((2025, 6_000_000, None), (2026, 18_000_000, payment)):
        close = date(year, 12, 31)
        periods.append(
            IrishTaxPeriod(
                str(year),
                date(year, 1, 1),
                close,
                (TaxAccrual(f"trade-{year}", close, profit, "trade", evidence),),
                (
                    TaxAccrual(
                        f"finance-{year}", close, 0, "eligible_interest", evidence
                    ),
                ),
                IrishInterestLimit(evidence, "de_minimis"),
                unlevered_payments=dates,
                actual_payments=dates,
            )
        )
    plant = IrishPlantAsset(
        "ordinary-plant",
        "plant-invoice",
        date(2025, 6, 30),
        date(2025, 12, 31),
        expenditure_minor=80_000_000,
        qualifying_cost_minor=80_000_000,
        evidence=evidence,
        ordinary_owned_trade_plant=True,
    )
    case = IrishTaxCase(
        "two-year-plant",
        CashAccount("irish-example", "operating", "EUR"),
        "ie-ct-2025-26-v1",
        IrishTaxScope(
            evidence,
            ordinary_irish_trade=True,
            no_opening_loss_or_interest_balances=True,
            same_trade_carryforward_only=True,
            small_company_current_year_ros=True,
            vat_excluded=True,
            withholding_excluded=True,
        ),
        prior_unlevered_ct_minor=0,
        prior_actual_ct_minor=0,
        prior_period_evidence=evidence,
        periods=tuple(periods),
        plant_assets=(plant,),
    )
    result = calculate_tax(case)
    for tax, (allowance,) in zip(
        result.actual, result.irish_plant_allowances, strict=True
    ):
        print(
            tax.period.end,
            "claim",
            allowance.allowance_minor,
            "original cost",
            allowance.closing_cost_minor,
            "unallowed",
            allowance.unallowed_minor,
            "loss used",
            sum(row.used_minor for row in tax.losses),
            "loss closing",
            sum(row.closing_minor for row in tax.losses),
            "taxable",
            tax.taxable_minor,
            "CT",
            tax.liability_minor,
        )
    for posting in result.postings:
        print(posting.on, posting.amount_minor)


if __name__ == "__main__":
    main()
