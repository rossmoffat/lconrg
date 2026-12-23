"""Settle a constrained renewable hybrid on matched market paths."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction

from lconrg import (
    AssetRiskModel,
    Battery,
    BatteryState,
    CashAccount,
    ConditionalAssetRisk,
    DispatchForecast,
    DispatchInterval,
    FinancePeriod,
    FinancingCashPeriod,
    FrozenFinancing,
    HybridFlow,
    HybridPlant,
    HybridPrice,
    HybridSettlement,
    HybridSettlementTerms,
    MarketObservation,
    MarketPath,
    MarketPathCalendar,
    MarketPathSeries,
    MarketPathSet,
    PowerContract,
    PowerContractInterval,
    SimulationCash,
    SimulationInputs,
    WorkoutPolicy,
    optimise_dispatch,
    perfect_foresight_dispatch,
    replay_simulation_draw,
    settle_hybrid_dispatch,
    settle_hybrid_schedule,
    simulate,
)

JAN = date(2030, 1, 31)
FEB = date(2030, 2, 1)
HOUR = timedelta(hours=1)
START = datetime(2030, 1, 31, tzinfo=UTC)
MATURITY = date(2030, 12, 31)


def reference(
    peak: float,
    *,
    revision: datetime = datetime(2030, 1, 31, 23, 45, tzinfo=UTC),
) -> tuple[
    tuple[DispatchInterval, ...],
    HybridPlant,
    BatteryState,
    tuple[DispatchForecast, ...],
    tuple[HybridPrice, ...],
    HybridSettlementTerms,
]:
    """Give four active hours inside the settlement grid of two local days."""
    starts = tuple(START + i * HOUR for i in range(48))
    intervals = tuple(DispatchInterval(t, t + HOUR, t) for t in starts)
    renewable = dict.fromkeys(starts, 0.0) | {starts[22]: 3.0, starts[23]: 2.0}
    achieved = dict.fromkeys(starts, 0.0) | dict(
        zip(starts[22:26], (10.0, 30.0, 20.0, peak), strict=True)
    )
    early = achieved | {starts[24]: 80.0, starts[25]: 20.0}
    forecasts = tuple(
        DispatchForecast(t, START - HOUR, {"power_price_per_mwh": early[t]})
        for t in starts
    ) + tuple(
        DispatchForecast(t, revision, {"power_price_per_mwh": achieved[t]})
        for t in starts[24:26]
    )
    plant = HybridPlant(
        Battery(1, 0.5, 0.8, 0.625, terminal_energy_mwh=0), 2, renewable, 1
    )
    terms = HybridSettlementTerms(
        JAN,
        FEB + timedelta(days=1),
        "GB",
        "GBP",
        60,
        60,
        (
            PowerContract(
                "wind",
                "cfd",
                starts[22],
                starts[24],
                50,
                "synthetic",
                production_share=1,
            ),
        ),
        tuple(
            PowerContractInterval("wind", t, t.date(), achieved[t])
            for t in starts[22:24]
        ),
    )
    prices = tuple(HybridPrice(t, achieved[t], t.date()) for t in starts)
    return intervals, plant, BatteryState(0, 1), forecasts, prices, terms


def rolling(peak: float, *, revision: datetime | None = None) -> HybridSettlement:
    """Settle the dispatch committed at each forecast cutoff on one market path."""
    intervals, plant, opening, forecasts, prices, terms = (
        reference(peak) if revision is None else reference(peak, revision=revision)
    )
    result = optimise_dispatch(
        intervals, forecasts, horizon=2, initial_state=opening, model=plant
    )
    return settle_hybrid_dispatch(plant, opening, result, prices, terms)


def hindsight(peak: float) -> HybridSettlement:
    """Settle a retrospective upper benchmark under the same plant policy."""
    intervals, plant, opening, _, prices, terms = reference(peak)
    result = perfect_foresight_dispatch(
        intervals,
        {row.start_utc: {"power_price_per_mwh": row.price_per_mwh} for row in prices},
        initial_state=opening,
        model=plant,
    )
    return settle_hybrid_dispatch(plant, opening, result, prices, terms)


def precomputed(peak: float) -> HybridSettlement:
    """Settle flows fixed using the original forecast before either revision."""
    intervals, plant, opening, _, prices, terms = reference(peak)
    flows = [HybridFlow() for _ in intervals]
    flows[22] = HybridFlow(charge_mwh=1)
    flows[24] = HybridFlow(discharge_mwh=0.5)
    return settle_hybrid_schedule(plant, opening, intervals, flows, prices, terms)


def financed_inputs(*, approximate: bool = False) -> SimulationInputs:
    """Bind each external price path and settled payment-month cash to M5 replay."""

    def path(name: str, peak: float, weight: Decimal | None) -> MarketPath:
        return MarketPath(name, weight, (MarketObservation(FEB, {"peak": peak}),))

    market = MarketPathSet(
        "synthetic-hybrid",
        "example-v1",
        JAN,
        MarketPathCalendar("daily", FEB, FEB),
        {"peak": MarketPathSeries("power", "GBP/MWh", "nominal", None)},
        (path("spike", 80, Decimal("0.6")), path("dip", 10, Decimal("0.4"))),
        (path("stress", -80, None),),
        {},
    )
    financing = FrozenFinancing(
        account=CashAccount("hybrid", "operating", "GBP"),
        operating_currency="GBP",
        closes_on=date(2029, 12, 31),
        facility_id="senior",
        committed_principal_minor=22_000,
        scheduled_principal_minor=(22_000,),
        initial_coupon_bps=0,
        reset_dates=(),
        reset_margin_bps=0,
        periods=(FinancePeriod(MATURITY),),
        policy=WorkoutPolicy(10_000, 1),
        reserves=(),
        opening_cash_minor=0,
        gearing_limit_minor=22_000,
        sizing_dscr=1,
    )
    evaluate: Callable[[float], HybridSettlement] = (
        precomputed if approximate else rolling
    )

    def cash(path: MarketPath, _risk: ConditionalAssetRisk) -> SimulationCash:
        result = evaluate(path.observations[0].values["peak"])
        paid = sum(Decimal(str(month.operating_cash)) for month in result.months)
        return SimulationCash((FinancingCashPeriod(MATURITY, round(100 * paid)),))

    mode = "fixed" if approximate else "rolling"
    return SimulationInputs(
        market,
        AssetRiskModel("no-residual-risk", (), ()),
        financing,
        cash,
        f"hybrid-{mode}-v1",
    )


def main() -> None:
    """Run the installed public entry points and replay one financed draw."""
    for peak in (80, 10, -80):
        for evaluate in (rolling, precomputed, hindsight):
            result = evaluate(peak)
            print(
                f"{peak:+} GBP/MWh, {result.mode}:",
                [month.operating_cash for month in result.months],
            )
    inputs = financed_inputs()
    result = simulate(inputs, seed=181, draws_per_path=2)
    fixed = simulate(financed_inputs(approximate=True), seed=181, draws_per_path=2)
    draw = replay_simulation_draw(inputs, result, path_id="spike", draw_index=1)
    if (
        result.failed_weight
        or fixed.failed_weight
        or result.economic_default_weight != Fraction(2, 5)
        or fixed.economic_default_weight != 1
        or draw
        != next(
            row
            for row in result.draws
            if row.path_id == "spike" and row.draw_index == 1
        )
    ):
        raise RuntimeError("Financed hybrid and replay do not reconcile")
    print(
        f"Default weights: {result.economic_default_weight} rolling, "
        f"{fixed.economic_default_weight} precomputed"
    )


if __name__ == "__main__":
    main()
