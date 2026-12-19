"""Run two synthetic cases using only the public LCONRG API."""

import json
from datetime import date
from math import fsum
from pathlib import Path
from typing import NamedTuple

from lconrg import (
    CashAccount,
    CashflowDates,
    CashPosting,
    DiscountCurve,
    DiscountedPayment,
    FxCurrencies,
    FxQuote,
    FxRates,
    InflationCurve,
    PaymentAmount,
    calculate_annual_cashflows,
    calculate_lcoe,
    discount_payment,
    load_case,
    reconcile_cash,
)

START = date(2031, 1, 1)
REPAIR = date(2031, 3, 2)
MIDYEAR = date(2031, 7, 1)
END = date(2031, 12, 31)
CPI = {
    currency: InflationCurve(
        currency,
        "Synthetic monthly CPI",
        "M0 reference case v1",
        {f"2031-{month:02d}": 100 + (month - 1) * step for month in range(1, 13)},
    )
    for currency, step in (("GBP", 0.5), ("EUR", 1), ("USD", 2))
}


class Settlement(NamedTuple):
    """Name, transaction currency, source amount and dates of a payment."""

    name: str
    currency: str
    amount: PaymentAmount
    accrual: date
    paid: date


def value(
    settlements: tuple[Settlement, ...],
    functional: str,
    fx: FxRates,
    hurdle: DiscountCurve,
) -> dict[str, DiscountedPayment]:
    """Value each payment in nominal currencies and in real reporting GBP."""
    return {
        row.name: discount_payment(
            row.amount,
            CashflowDates(row.accrual, row.paid, START),
            FxCurrencies(row.currency, functional, "GBP"),
            fx,
            hurdle,
            inflation=CPI,
        )
        for row in settlements
    }


def payment_summary(payment: DiscountedPayment) -> dict[str, float | str]:
    """Expose the currencies and amount at each valuation step."""
    return {
        "settled_on": payment.nominal.on.isoformat(),
        "transaction_currency": payment.nominal.currencies.transaction,
        "nominal_transaction": payment.nominal.transaction_amount,
        "functional_currency": payment.nominal.currencies.functional,
        "nominal_functional": payment.nominal.functional_amount,
        "nominal_gbp": payment.nominal.reporting_amount,
        "real_gbp": payment.discount_basis_amount,
        "discount_factor": payment.discount_factor,
        "pv_gbp": payment.present_value,
    }


def year_totals(
    payments: dict[str, DiscountedPayment], *names: str
) -> dict[str, float]:
    """Sum comparable functional and reporting values for one year and entity."""
    return {
        "nominal_functional": fsum(
            payments[name].nominal.functional_amount for name in names
        ),
        "nominal_gbp": fsum(payments[name].nominal.reporting_amount for name in names),
        "real_gbp": fsum(payments[name].discount_basis_amount for name in names),
        "pv_gbp": fsum(payments[name].present_value for name in names),
    }


def bank_summary(
    opening: dict[CashAccount, int], postings: tuple[CashPosting, ...]
) -> dict[str, dict[str, int]]:
    """Report the exact minor-unit balance of each case's native bank accounts."""
    return {
        line.account.currency: {
            "opening": line.opening_minor,
            "receipts": line.receipts_minor,
            "payments": line.payments_minor,
            "closing": line.closing_minor,
        }
        for line in reconcile_cash(opening, postings, start=START, end=END)
    }


def gb_wind() -> dict:
    """Run the GB wind annual LCOE and value the separate dated cash example."""
    case = load_case(Path(__file__).with_name("gb-wind.json"))
    ledger = calculate_annual_cashflows(case.plant, case.scenario, case.financial)
    lcoe = calculate_lcoe(case.plant, case.scenario, case.financial)
    annual = ledger.loc[2031]

    payments = value(
        (
            Settlement(
                "capital", "GBP", PaymentAmount(-120_000, "nominal"), START, START
            ),
            Settlement(
                "repair",
                "USD",
                PaymentAmount(-10_000, "real", "2031-01"),
                date(2031, 2, 28),
                REPAIR,
            ),
            Settlement(
                "maintenance",
                "GBP",
                PaymentAmount(-40_000, "real", "2031-01"),
                END,
                END,
            ),
        ),
        "GBP",
        FxRates([FxQuote(REPAIR, "USD", "GBP", 0.80)]),
        DiscountCurve("GBP", "real", {START: 0.08}),
    )

    gbp = CashAccount("gb-wind", "bank", "GBP")
    usd = CashAccount("gb-wind", "bank", "USD")
    postings = (
        CashPosting("capital", gbp, START, -12_000_000),
        CashPosting("exchange-gbp", gbp, REPAIR, -832_000, transfer_id="repair-fx"),
        CashPosting("exchange-usd", usd, REPAIR, 1_040_000, transfer_id="repair-fx"),
        CashPosting("repair", usd, REPAIR, -1_040_000, accrual_id="repair-invoice"),
        CashPosting("maintenance", gbp, END, -4_220_000),
    )
    return {
        "annual_lcoe": {
            "generation_mwh": float(annual.generation_mwh),
            "cost_gbp": float(annual.total_cost_gbp),
            "pv_cost_gbp": float(annual.discounted_cost_gbp),
            "gbp_per_mwh": lcoe.lcoe_gbp_per_mwh,
        },
        "dated_payments": {
            name: payment_summary(row) for name, row in payments.items()
        },
        "dated_core_annual": year_totals(payments, "capital", "maintenance"),
        "dated_costs_annual": year_totals(payments, "capital", "maintenance", "repair"),
        "bank_minor": bank_summary({gbp: 20_000_000, usd: 0}, postings),
    }


def irish_infrastructure() -> dict:
    """Value Irish costs and supplied USD financing flows and reconcile cash."""
    payments = value(
        (
            Settlement(
                "draw", "USD", PaymentAmount(50_000, "nominal"), MIDYEAR, MIDYEAR
            ),
            Settlement(
                "equipment",
                "USD",
                PaymentAmount(-20_000, "real", "2031-01"),
                date(2031, 6, 30),
                MIDYEAR,
            ),
            Settlement(
                "maintenance",
                "EUR",
                PaymentAmount(-30_000, "real", "2031-01"),
                END,
                END,
            ),
            Settlement("repayment", "USD", PaymentAmount(-55_000, "nominal"), END, END),
        ),
        "EUR",
        FxRates(
            [
                FxQuote(MIDYEAR, "USD", "EUR", 0.90),
                FxQuote(MIDYEAR, "EUR", "GBP", 0.80),
                FxQuote(MIDYEAR, "USD", "GBP", 0.72),
                FxQuote(END, "USD", "EUR", 0.80),
                FxQuote(END, "EUR", "GBP", 0.85),
                FxQuote(END, "USD", "GBP", 0.68),
            ]
        ),
        DiscountCurve("GBP", "real", {START: 0.06, MIDYEAR: 0.04}),
    )

    eur = CashAccount("ie-infrastructure", "bank", "EUR")
    usd = CashAccount("ie-infrastructure", "bank", "USD")
    postings = (
        CashPosting("draw", usd, MIDYEAR, 5_000_000),
        CashPosting(
            "equipment", usd, MIDYEAR, -2_240_000, accrual_id="equipment-invoice"
        ),
        CashPosting("maintenance", eur, END, -3_330_000),
        CashPosting("repayment", usd, END, -5_500_000),
    )
    return {
        "dated_payments": {
            name: payment_summary(row) for name, row in payments.items()
        },
        "dated_costs_annual": year_totals(payments, "equipment", "maintenance"),
        "dated_financing_annual": year_totals(payments, "draw", "repayment"),
        "dated_net_annual": year_totals(
            payments, "draw", "equipment", "maintenance", "repayment"
        ),
        "bank_minor": bank_summary({eur: 5_000_000, usd: 3_000_000}, postings),
    }


if __name__ == "__main__":
    print(json.dumps({"gb": gb_wind(), "ie": irish_infrastructure()}, indent=2))
