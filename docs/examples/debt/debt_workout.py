"""Reconcile a synthetic breach, cure, sweep and sustained payment default."""

from datetime import date
from fractions import Fraction

from lconrg import (
    CashAccount,
    FinancePeriod,
    FinanceReserve,
    ReserveRequirement,
    WorkoutFacility,
    WorkoutPeriod,
    WorkoutPeriodResult,
    WorkoutPolicy,
    WorkoutService,
    WorkoutWriteDown,
    calculate_debt_workout,
)

CASH = CashAccount("project", "operations", "GBP")
RESERVE = CashAccount("project", "debt-reserve", "GBP")
POLICY = WorkoutPolicy(12_000, 2, 5_000, 4)
FACILITIES = (
    WorkoutFacility("senior", "senior", 1, 120),
    WorkoutFacility("junior", "junior", 1, 40),
)


def reference() -> tuple[WorkoutPeriodResult, ...]:
    """Run the example through the installed library's public entry point."""
    periods = tuple(
        WorkoutPeriod(
            FinancePeriod(
                date(2027, month, 28),
                (ReserveRequirement(RESERVE, 30, draw),),
                20,
                12,
                5,
            ),
            cfads,
            (
                WorkoutService("senior", 1_000, senior),
                WorkoutService("junior", 1_000, junior),
            ),
            sponsor_cure_minor=22 if month == 2 else 0,
            recovery_proceeds_minor=proceeds,
            write_downs=(WorkoutWriteDown("senior", 5, 3),) if month == 6 else (),
        )
        for month, cfads, draw, senior, junior, proceeds in (
            (1, 5, 10, 20, 10, 0),
            (2, 55, 10, 20, 0, 0),
            (3, 60, 10, 10, 5, 0),
            (4, -8, 4, 10, 5, 0),
            (5, 0, 0, 10, 5, 0),
            (6, 0, 20, 10, 5, 15),
            (7, 0, 20, 10, 5, 40),
            (8, 0, 20, 10, 5, 0),
        )
    )
    return calculate_debt_workout(
        CASH,
        policy=POLICY,
        periods=periods,
        facilities=FACILITIES,
        reserves=(FinanceReserve(RESERVE, 1, 30),),
    )


def _check(actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"Workout control expected {expected!r}, observed {actual!r}.")


def check_reference(rows: tuple[WorkoutPeriodResult, ...]) -> None:
    """Apply the hand-derived controls in the worked example."""
    _check(
        [row.dscr for row in rows],
        [
            Fraction(5, 46),
            Fraction(55, 36),
            Fraction(60, 26),
            Fraction(-8, 24),
            Fraction(0),
            None,
            None,
            None,
        ],
    )
    _check(
        [row.covenant_breach for row in rows],
        [True, False, False, True, True, False, False, False],
    )
    _check(
        [row.cured for row in rows],
        [False, True, False, False, False, False, False, False],
    )
    _check([row.unpaid_periods for row in rows], [1, 0, 0, 1, 2, 2, 2, 2])
    _check([row.default_on for row in rows], [None] * 4 + [date(2027, 5, 28)] * 4)
    _check([row.distribution_paid_minor for row in rows], [0, 0, 12, 0, 0, 0, 0, 0])
    _check([row.cash.closing_minor for row in rows], [0, 0, 7, -1, -1, 0, 0, 0])
    _check(
        [row.reserves[0].balance.closing_minor for row in rows],
        [20, 30, 30, 26, 26, 6, 6, 6],
    )
    _check(
        [row.reserves[0].balance.payments_minor for row in rows],
        [10, 0, 0, 4, 0, 20, 0, 0],
    )
    _check([row.facilities[0].sweep_minor for row in rows], [0, 0, 15, 0, 0, 0, 0, 0])
    _check(
        [
            (x.closing_principal_minor, y.closing_principal_minor)
            for x, y in (row.facilities for row in rows)
        ],
        [(117, 40), (80, 30), (55, 25), (55, 25), (55, 25), (21, 25), (0, 12), (0, 12)],
    )
    _check(
        [facility.closing_principal_due_minor for facility in rows[4].facilities],
        [55, 25],
    )
    _check(
        [facility.closing_interest_due_minor for facility in rows[4].facilities], [8, 6]
    )
    _check(
        [facility.accelerated_principal_minor for facility in rows[4].facilities],
        [35, 15],
    )
    _check(rows[5].facilities[0].principal_written_down_minor, 5)
    _check(rows[5].facilities[0].interest_written_down_minor, 3)
    _check(rows[-1].facilities[1].closing_principal_due_minor, 12)
    for row in rows:
        reserve = row.reserves[0].balance
        paid = sum(
            debt.principal_paid_minor + debt.interest_paid_minor + debt.sweep_minor
            for debt in row.facilities
        )
        _check(
            reserve.payments_minor,
            sum(debt.paid_from_reserves_minor for debt in row.facilities),
        )
        _check(
            row.cash.opening_minor
            + reserve.opening_minor
            + row.cfads_minor
            + row.sponsor_cure_minor
            + row.recovery_proceeds_minor,
            row.cash.closing_minor
            + reserve.closing_minor
            + paid
            + row.distribution_paid_minor,
        )


if __name__ == "__main__":
    result = reference()
    check_reference(result)
    print("Breach, cure, sweep, default and recovery reconcile to zero pence.")
