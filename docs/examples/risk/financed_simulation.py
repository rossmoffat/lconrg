"""Reconcile a financed simulation against a one-payment sterling control."""

from datetime import date
from fractions import Fraction
from pathlib import Path

from lconrg import (
    AssetRiskModel,
    CashAccount,
    ConditionalAssetRisk,
    FinancePeriod,
    FinancingCashPeriod,
    FrozenFinancing,
    MarketPath,
    SimulationCash,
    SimulationInputs,
    WorkoutPolicy,
    load_market_paths,
    replay_simulation_draw,
    simulate,
)

CLOSE = date(2027, 12, 31)
MATURITY = date(2028, 12, 31)


def cash_by_path(path: MarketPath, _risk: ConditionalAssetRisk) -> SimulationCash:
    """Synthetic annual operating cash in GBP pence."""
    cfads = {"windy": 125, "calm": 75, "high-gas": 0}
    return SimulationCash((FinancingCashPeriod(MATURITY, cfads[path.path_id]),))


def reference_inputs() -> SimulationInputs:
    """Use the external joint paths and one original 100p debt commitment."""
    market = load_market_paths(Path(__file__).with_name("market_paths.json"))
    terms = FrozenFinancing(
        account=CashAccount("plant", "operating", "GBP"),
        operating_currency="GBP",
        closes_on=CLOSE,
        facility_id="senior",
        committed_principal_minor=100,
        scheduled_principal_minor=(100,),
        initial_coupon_bps=0,
        reset_dates=(),
        reset_margin_bps=0,
        periods=(FinancePeriod(MATURITY),),
        policy=WorkoutPolicy(10_000, 1),
        reserves=(),
        opening_cash_minor=0,
        gearing_limit_minor=100,
        sizing_dscr=1,
    )
    return SimulationInputs(
        market,
        AssetRiskModel("no-residual-risk", (), ()),
        terms,
        cash_by_path,
        "annual-reference-v1",
    )


def main() -> None:
    """Run and check the exact sterling reference."""
    inputs = reference_inputs()
    result = simulate(inputs, seed=175, draws_per_path=3, method="latin-hypercube")
    if result.failed_weight or result.economic_default_weight != Fraction(1, 4):
        raise RuntimeError("Unexpected failure or default weight.")
    draw = replay_simulation_draw(inputs, result.manifest, path_id="calm", draw_index=1)
    if draw.status != "economic-default" or draw.financing is None:
        raise RuntimeError("Expected an economic default on the calm path.")
    debt = draw.financing.periods[0].workout.facilities[0]
    if (debt.principal_paid_minor, debt.closing_principal_minor) != (75, 25):
        raise RuntimeError("Calm path principal failed to reconcile.")
    print(
        f"{len(result.draws)} draws, observed default weight "
        f"{result.economic_default_weight}"
    )


if __name__ == "__main__":
    main()
