"""Check a GBP consolidation of two entities with EUR cash accounts."""

from datetime import date
from fractions import Fraction

from lconrg import (
    CashAccount,
    CashPosting,
    DebtMovement,
    DividendPayment,
    DividendWithholding,
    FxQuote,
    FxRates,
    GroupAccount,
    GroupDebt,
    GroupEntity,
    GroupOwnership,
    OwnershipInterest,
    RepatriationLimit,
    ReserveDeposit,
    consolidate_portfolio,
)


def main() -> None:
    """Run the public API and reconcile the cash bridge and payment limits."""
    start, draw, receipt, interest, dividend, transfer, close = (
        date(2027, 1, day) for day in range(1, 8)
    )
    parent = CashAccount("parent", "current", "EUR")
    sub = CashAccount("sub", "current", "EUR")
    reserve = CashAccount("sub", "reserve", "EUR")
    ownership = GroupOwnership(
        (
            GroupEntity("parent", "holding_company", "EUR"),
            GroupEntity("sub", "company", "EUR"),
        ),
        (OwnershipInterest("parent", "sub", Fraction(4, 5), start, control="sole"),),
    )
    accounts = (
        GroupAccount(parent, 10_000),
        GroupAccount(sub),
        GroupAccount(reserve, restricted=True),
    )
    debts = (GroupDebt("loan", "sub", "EUR", lender_id="parent"),)
    events = (
        DebtMovement("draw", draw, "loan", "draw", sub, 10_000, parent),
        CashPosting("external receipt", sub, receipt, 6_000),
        DebtMovement("interest", interest, "loan", "interest", sub, 1_000, parent),
        DividendPayment("parent net", dividend, dividend, sub, parent, 1_400),
        DividendWithholding("tax", dividend, "parent net", 200),
        DividendPayment("outside", dividend, dividend, sub, None, 400),
        ReserveDeposit("reserve", transfer, sub, reserve, 2_500),
    )
    rates = FxRates(
        FxQuote(on, "EUR", "GBP", rate)
        for on, rate in zip(
            (start, draw, receipt, interest, dividend, transfer, close),
            (0.80, 0.82, 0.85, 0.87, 0.88, 0.89, 0.90),
            strict=True,
        )
    )
    limits = (RepatriationLimit(sub, parent, 1_600),)
    result = consolidate_portfolio(
        ownership,
        accounts,
        debts,
        events,
        parent_id="parent",
        reporting_currency="GBP",
        fx=rates,
        start=start,
        end=close,
        repatriation_limits=limits,
    )
    bridge = result.cash
    if (
        bridge.opening_minor,
        bridge.settled_minor,
        bridge.cash_fx_minor,
        bridge.closing_minor,
        result.group_unrestricted_cash_minor,
        result.parent_unrestricted_cash_minor,
        result.tax_leakage_minor,
    ) != (8_000, 4_572, 1_288, 13_860, 11_610, 2_160, 176):
        raise AssertionError(result)
    loan = result.debt[0]
    if loan.treatment != "eliminated" or loan.closing_reporting_minor != 9_000:
        raise AssertionError(loan)
    print("GBP 80.00 opening + 45.72 settled + 12.88 FX = GBP 138.60 closing.")
    print("GBP 116.10 unrestricted across the group, GBP 21.60 already at the parent.")
    try:
        consolidate_portfolio(
            ownership,
            accounts,
            debts,
            (*events, CashPosting("bill", parent, close, -2_500)),
            parent_id="parent",
            reporting_currency="GBP",
            fx=rates,
            start=start,
            end=close,
            repatriation_limits=limits,
        )
    except ValueError as exc:
        if "Insufficient cash" not in str(exc):
            raise
        print("Parent's EUR 25 payment rejected with EUR 24 in its paying account.")
    else:
        raise AssertionError("The parent paid more than its account held.")


if __name__ == "__main__":
    main()
