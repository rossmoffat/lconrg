"""Reconcile an installed risk report against weighted cash scenarios."""

from dataclasses import replace
from datetime import date
from decimal import Decimal
from fractions import Fraction

from financed_simulation import reference_inputs

from lconrg import (
    ConditionalAssetRisk,
    FinancePeriod,
    FinancingCashPeriod,
    MarketPath,
    SimulationCash,
    SimulationDraw,
    SimulationInputs,
    WorkoutPolicy,
    simulate,
    summarize_simulation_risk,
)

FIRST_CLOSE = date(2028, 12, 31)
MATURITY = date(2029, 12, 31)
SEED = 176
DRAW_COUNT = 6


def build_reference() -> SimulationInputs:
    """Supply two weighted paths and deterministic fixture cash."""
    reference = reference_inputs()
    weighted = tuple(
        replace(path, weight=Decimal("0.70" if path.path_id == "calm" else "0.30"))
        for path in reference.market.weighted_paths
    )
    terms = replace(
        reference.terms,
        committed_principal_minor=1000,
        gearing_limit_minor=1000,
        scheduled_principal_minor=(500, 500),
        periods=(FinancePeriod(FIRST_CLOSE), FinancePeriod(MATURITY)),
        policy=WorkoutPolicy(10_000, 2),
    )

    def cash_periods(first: int, last: int) -> SimulationCash:
        return SimulationCash(
            (
                FinancingCashPeriod(FIRST_CLOSE, first),
                FinancingCashPeriod(MATURITY, last),
            )
        )

    inputs = replace(
        reference,
        market=replace(reference.market, weighted_paths=weighted),
        terms=terms,
        scenario_id="risk-report-reference-v1",
        build_cash=lambda path, risk: cash_periods(500, 500),
    )
    fixture = {
        "calm": [(500, 500)] * 3 + [(500, 490)] * 3,
        "windy": [(500, 480)] * 2 + [(499, 441)] * 2 + [None] * 2,
        "high-gas": [(0, 0)] * DRAW_COUNT,
    }
    design = simulate(inputs, seed=SEED, draws_per_path=DRAW_COUNT)
    cash_by_seed = {
        draw.draw_seed: fixture[draw.path_id][draw.draw_index] for draw in design.draws
    }

    def build_cash(_path: MarketPath, risk: ConditionalAssetRisk) -> SimulationCash:
        cash = cash_by_seed[risk.seed]
        if cash is None:
            raise ValueError("Synthetic unavailable project cash.")
        return cash_periods(*cash)

    return replace(inputs, build_cash=build_cash)


def return_minor(draw: SimulationDraw) -> int:
    """Undiscounted operating surplus over a synthetic 1,000p investment."""
    if draw.financing is None:
        raise ValueError("The return requires a calculated ledger.")
    return sum(period.workout.cfads_minor for period in draw.financing.periods) - 1000


def main() -> None:
    """Check weighted values and exact same-build replay across workers."""
    inputs = build_reference()
    result = simulate(inputs, seed=SEED, draws_per_path=DRAW_COUNT)
    repeated = simulate(inputs, seed=SEED, draws_per_path=DRAW_COUNT, workers=2)
    reports = [
        summarize_simulation_risk(
            trial,
            project_return=return_minor,
            return_name="undiscounted operating surplus",
            return_unit="GBP pence",
            percentiles=(0, Fraction(7, 9), 1),
            lender_loss_tail_probability=Fraction(1, 5),
            max_missing_weight=Fraction(1, 10),
        )
        for trial in (result, repeated)
    ]
    report = reports[0]
    default = report.economic_default
    checks = (
        reports[0] == reports[1],
        report.calculated_weight == Fraction(9, 10),
        report.failed_weight == Fraction(1, 10),
        default.observed_event_weight == Fraction(1, 10),
        default.calculated_only_probability == Fraction(1, 9),
        default.unconditional_probability_bounds == (Fraction(1, 10), Fraction(1, 5)),
        report.calculated_only_lender_loss_expected_shortfall == Fraction(380, 9),
    )
    if not all(checks):
        raise RuntimeError("Risk report differs from the independent reference.")
    tail = report.calculated_only_lender_loss_expected_shortfall
    print(
        f"Calculated weight {report.calculated_weight}, failed {report.failed_weight}"
    )
    print(f"Observed default {default.observed_event_weight}, calculated-only 1/9")
    print(f"Calculated-only worst 20% lender loss {tail} pence")


if __name__ == "__main__":
    main()
