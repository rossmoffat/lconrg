"""Reconcile a two-entity funding ledger with exact minor units."""

from datetime import date
from fractions import Fraction

from lconrg import (
    CashAccount,
    DebtMovement,
    DividendPayment,
    GroupAccount,
    GroupDebt,
    GroupEntity,
    GroupOwnership,
    OwnershipInterest,
    settle_group_funding,
)


def main() -> None:
    """Run the public group funding API and check both funding controls."""
    june28 = date(2030, 6, 28)
    june29 = date(2030, 6, 29)
    june30 = date(2030, 6, 30)
    july1 = date(2030, 7, 1)
    july2 = date(2030, 7, 2)
    july3 = date(2030, 7, 3)
    holdco = CashAccount("H", "operating", "GBP")
    venture = CashAccount("J", "operating", "GBP")
    reserve = CashAccount("J", "reserve", "GBP")
    ownership = GroupOwnership(
        (
            GroupEntity("H", "holding_company", "GBP"),
            GroupEntity("J", "joint_venture", "EUR"),
        ),
        (
            OwnershipInterest("H", "J", Fraction(3, 5), june28, july1, "joint"),
            OwnershipInterest("H", "J", Fraction(2, 5), july1, control="joint"),
        ),
    )
    accounts = (
        GroupAccount(holdco, 100),
        GroupAccount(venture, 10),
        GroupAccount(reserve, 70, restricted=True),
    )
    facilities = (
        GroupDebt("bank", "H", "GBP"),
        GroupDebt("loan", "J", "GBP", lender_id="H"),
    )
    events = (
        DebtMovement("draw", june28, "bank", "draw", holdco, 50),
        DebtMovement("advance", june29, "loan", "draw", venture, 90, holdco),
        DebtMovement("interest", june30, "loan", "interest", venture, 3, holdco),
        DebtMovement("repay", july1, "loan", "principal", venture, 20, holdco),
        DividendPayment("dividend", july2, july1, venture, holdco, 12),
    )
    result = settle_group_funding(
        ownership, accounts, facilities, events, start=june28, end=july3
    )
    closing = {item.account: item.closing_minor for item in result.cash}
    debt = {item.debt.debt_id: item.closing_principal_minor for item in result.debt}
    if closing != {holdco: 95, venture: 65, reserve: 70} or debt != {
        "bank": 50,
        "loan": 70,
    }:
        raise AssertionError((closing, debt))
    print("Closing cash 230p (95p holdco, 65p JV free, 70p JV restricted).")
    print("Closing principal 50p external, 70p intercompany.")

    attempted = DebtMovement("overspend", july3, "loan", "draw", venture, 96, holdco)
    try:
        settle_group_funding(
            ownership,
            accounts,
            facilities,
            (*events, attempted),
            start=june28,
            end=july3,
        )
    except ValueError as exc:
        if "Insufficient cash" not in str(exc):
            raise
        print("Holdco's 96p advance rejected with only 95p in its paying account.")
    else:
        raise AssertionError("The holdco spent more than its own balance.")


if __name__ == "__main__":
    main()
