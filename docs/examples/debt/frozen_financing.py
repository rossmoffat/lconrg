"""Reconcile four cash paths against one saved financing commitment."""

from datetime import date
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from lconrg import (
    CashAccount,
    FinancePeriod,
    FinanceReserve,
    FinancingCashPeriod,
    FinancingStressResult,
    FrozenFinancing,
    FxQuote,
    ReserveRequirement,
    WorkoutPolicy,
    freeze_financing,
    replay_financing,
    size_debt,
)

CLOSES = tuple(date(year, 12, 31) for year in range(2027, 2031))
BASE_CFADS = (468, 432, 396, 0)


def _close_terms() -> FrozenFinancing:
    sizing = size_debt(
        BASE_CFADS[:3],
        annual_rate=0.10,
        target_dscr=1.20,
        minimum_dscr=1.20,
        eligible_cost=1_500,
        gearing_cap=0.60,
        tenor=3,
    )
    reserve = CashAccount("project", "debt service reserve", "GBP")
    requirement = ReserveRequirement(reserve, target_minor=60, draw_limit_minor=20)
    terms = freeze_financing(
        sizing,
        account=CashAccount("project", "operating", "GBP"),
        operating_currency="EUR",
        closes_on=date(2026, 12, 31),
        periods=tuple(
            FinancePeriod(end, (requirement,), 100, 100, 20) for end in CLOSES[:3]
        ),
        follow_up_periods=(FinancePeriod(CLOSES[3], (requirement,)),),
        policy=WorkoutPolicy(12_000, 2, sweep_bps=5_000, sweep_cash_floor_minor=20),
        facility_id="senior",
        initial_coupon_bps=1_000,
        reset_dates=(CLOSES[0],),
        reserves=(FinanceReserve(reserve, priority=0, opening_minor=60),),
    )
    if terms.committed_principal_minor != 900 or terms.scheduled_principal_minor != (
        300,
        300,
        300,
    ):
        raise RuntimeError(
            "The close commitment and principal schedule differ from the control."
        )
    return terms


def _path(
    terms: FrozenFinancing,
    cfads: tuple[int, ...],
    fx: float,
    fixing: int,
    recovery: int = 0,
) -> FinancingStressResult:
    result = replay_financing(
        terms,
        cash_path=tuple(
            FinancingCashPeriod(
                end,
                amount,
                FxQuote(end, "EUR", "GBP", fx),
                recovery_proceeds_minor=recovery if end == CLOSES[-1] else 0,
            )
            for end, amount in zip(CLOSES, cfads, strict=True)
        ),
        rate_fixings_bps={CLOSES[0]: fixing},
    )
    if tuple(row.coupon_bps for row in result.periods) != (1_000, fixing, fixing, 0):
        raise RuntimeError("A fixing changed the coupon outside its contractual dates.")
    return result


def _check_balances(result: FinancingStressResult) -> None:
    for period in result.periods:
        row = period.workout
        debt = row.facilities[0]
        reserve = row.reserves[0].balance
        sources = (
            row.cash.opening_minor
            + reserve.opening_minor
            + row.cfads_minor
            + row.sponsor_cure_minor
            + row.recovery_proceeds_minor
        )
        uses = (
            row.cash.closing_minor
            + reserve.closing_minor
            + debt.interest_paid_minor
            + debt.principal_paid_minor
            + debt.sweep_minor
            + row.distribution_paid_minor
        )
        if sources != uses or debt.opening_principal_minor != (
            debt.closing_principal_minor + debt.principal_paid_minor + debt.sweep_minor
        ):
            raise RuntimeError(f"Cash or principal does not reconcile on {row.end}.")


def main() -> None:
    """Save, reload and replay the independently reconciled financing terms."""
    terms = _close_terms()
    with TemporaryDirectory() as directory:
        saved = Path(directory) / "financial-close.json"
        saved.write_text(terms.to_json(), encoding="utf-8")
        reloaded = FrozenFinancing.from_json(saved.read_text(encoding="utf-8"))
    if reloaded != terms:
        raise RuntimeError("Reopening the saved terms changed the close commitment.")

    results = {
        "base": _path(reloaded, BASE_CFADS, 1.0, 1_000),
        "production": _path(reloaded, (250, 300, 396, 0), 1.0, 1_000, 40),
        "FX": _path(reloaded, BASE_CFADS, 0.75, 1_000, 40),
        "rate": _path(reloaded, BASE_CFADS, 1.0, 2_000),
    }
    expected = {
        # DSCR by date, sweeps, closing reserves, final debt, default, paid at
        # maturity and whether the whole path passes the applicable constraints.
        "base": (
            (Fraction(468, 390), Fraction(432, 357), Fraction(396, 257), None),
            (29, 37, 0, 0),
            (60, 60, 60, 60),
            0,
            None,
            True,
            True,
        ),
        "production": (
            (Fraction(250, 390), Fraction(300, 372), None, None),
            (0, 0, 0, 0),
            (40, 20, 0, 0),
            16,
            CLOSES[1],
            False,
            False,
        ),
        "FX": (
            (Fraction(351, 390), Fraction(324, 362), None, None),
            (0, 0, 0, 0),
            (40, 20, 0, 0),
            0,
            CLOSES[1],
            False,
            False,
        ),
        "rate": (
            (Fraction(468, 390), Fraction(432, 414), Fraction(396, 314), None),
            (29, 9, 0, 0),
            (60, 60, 60, 60),
            0,
            None,
            True,
            False,
        ),
    }
    for name, result in results.items():
        _check_balances(result)
        rows = tuple(period.workout for period in result.periods)
        closing_debt = rows[-1].facilities[0].closing_principal_minor
        actual = (
            tuple(row.dscr for row in rows),
            tuple(row.facilities[0].sweep_minor for row in rows),
            tuple(row.reserves[0].balance.closing_minor for row in rows),
            closing_debt,
            result.default_on,
            result.paid_at_maturity,
            result.constraints_passed,
        )
        if (
            actual != expected[name]
            or result.terms != terms
            or not result.gearing_passed
        ):
            raise RuntimeError(f"{name} differs from the independent close control.")
        status = (
            f"default on {result.default_on}" if result.default_on else "no default"
        )
        print(f"{name}: 900p committed, {closing_debt}p outstanding, {status}.")


if __name__ == "__main__":
    main()
