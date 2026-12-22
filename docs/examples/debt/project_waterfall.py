"""Reconcile six periods of synthetic sterling cash in whole pence."""

from datetime import date, timedelta
from typing import Literal

from lconrg import (
    CashAccount,
    CashPosting,
    FinanceCashFlows,
    FinanceFacility,
    FinancePeriod,
    FinanceReserve,
    ReserveRequirement,
    calculate_finance,
)

CASH = CashAccount("project", "operating", "GBP")
A = CashAccount("project", "reserve-a", "GBP")
B = CashAccount("project", "reserve-b", "GBP")
START = date(2027, 1, 1)
ENDS = tuple(START + timedelta(days=i * 7 + 6) for i in range(6))


def postings(name: str, amounts: tuple[int, ...]) -> tuple[CashPosting, ...]:
    """Place signed amounts on the synthetic settlement dates."""
    return tuple(
        CashPosting(f"{name}:{on}", CASH, on, amount)
        for on, amount in zip(ENDS, amounts, strict=True)
        if amount
    )


def facility(
    name: str,
    tier: Literal["senior", "junior", "shareholder"],
    priority: int,
    due: tuple[int, ...],
) -> FinanceFacility:
    """Construct an explicitly ranked cash-service schedule."""
    return FinanceFacility(name, tier, priority, postings(name, tuple(-x for x in due)))


def reconcile() -> None:
    """Compare exact balances, payments and arrears with the reference."""
    flows = FinanceCashFlows(
        receipts=postings("receipts", (90, 0, 120, 80, 130, 50)),
        operating_costs=postings("operating", (-20, -26, -20, -10, -15, -9)),
        working_capital=postings("working", (-10, -4, 5, -2, 5, 0)),
        taxes=postings("tax", (-13, 0, -10, -5, -15, -6)),
        maintenance=postings("maintenance", (-7, -5, -7, -3, -5, -4)),
    )
    terms = (
        (20, 15, 10, 5),
        (20, 15, 4, 12),
        (30, 20, 0, 0),
        (30, 20, 0, 0),
        (20, 15, 0, 0),
        (20, 15, 0, 0),
    )
    periods = tuple(
        FinancePeriod(
            on,
            (
                ReserveRequirement(A, target_a, draw_a),
                ReserveRequirement(B, target_b, draw_b),
            ),
            distribution_request_minor=50,
            distribution_limit_minor=25 if i < 5 else 0,
            distribution_cash_floor_minor=7,
        )
        for i, (on, (target_a, target_b, draw_a, draw_b)) in enumerate(
            zip(ENDS, terms, strict=True)
        )
    )
    rows = calculate_finance(
        CASH,
        start=START,
        periods=periods,
        opening_cash_minor=15,
        cash_flows=flows,
        reserves=(FinanceReserve(B, 2, 15), FinanceReserve(A, 1, 20)),
        facilities=(
            facility("J", "junior", 3, (10, 7, 0, 18, 10, 0)),
            facility("S1", "senior", 2, (30, 8, 7, 10, 8, 0)),
            facility("H", "shareholder", 1, (9, 5, 0, 12, 5, 0)),
            facility("S2", "senior", 1, (40, 10, 8, 10, 12, 0)),
        ),
    )
    # CFADS, cash close, reserve closes, facility payments and arrears in
    # priority order, then gross distribution.
    expected = (
        (40, 0, (10, 10), (40, 30, 0, 0), (0, 0, 9, 10), 0),
        (-35, -35, (6, 0), (10, 4, 0, 0), (0, 4, 14, 17), 0),
        (88, 0, (30, 10), (8, 11, 0, 0), (0, 0, 14, 17), 0),
        (60, 0, (30, 20), (10, 10, 26, 4), (0, 0, 0, 31), 0),
        (100, 9, (30, 20), (12, 8, 5, 41), (0, 0, 0, 0), 25),
        (31, 40, (30, 20), (0, 0, 0, 0), (0, 0, 0, 0), 0),
    )
    for row, values in zip(rows, expected, strict=True):
        actual = (
            row.cfads_minor,
            row.cash.closing_minor,
            tuple(reserve.balance.closing_minor for reserve in row.reserves),
            tuple(debt.paid_minor for debt in row.facilities),
            tuple(debt.closing_arrears_minor for debt in row.facilities),
            row.distribution_paid_minor,
        )
        if actual != values:
            raise AssertionError((row.end, actual, values))
        if row.liquidity_shortfall_minor != max(0, -row.cash.closing_minor):
            raise AssertionError(f"Liquidity shortfall differs on {row.end}.")
        opening = row.cash.opening_minor + sum(
            r.balance.opening_minor for r in row.reserves
        )
        closing = row.cash.closing_minor + sum(
            r.balance.closing_minor for r in row.reserves
        )
        if opening + row.cfads_minor != (
            closing
            + sum(debt.paid_minor for debt in row.facilities)
            + row.distribution_paid_minor
        ):
            raise AssertionError(f"Cash sources and uses differ on {row.end}.")
        if sum(r.balance.payments_minor for r in row.reserves) != sum(
            debt.paid_from_reserves_minor for debt in row.facilities
        ):
            raise AssertionError(f"Reserve service differs on {row.end}.")
        print(row.end.isoformat(), actual)


if __name__ == "__main__":
    reconcile()
