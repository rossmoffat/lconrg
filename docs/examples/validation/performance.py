"""Measure and reconcile public API workloads from an installed LCONRG wheel."""

import argparse
import json
import platform
import resource
from calendar import monthrange
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from math import isclose
from time import perf_counter

from lconrg import (
    AssetRiskFactor,
    AssetRiskKind,
    AssetRiskModel,
    Battery,
    BatteryState,
    BernoulliRisk,
    CashAccount,
    CashPosting,
    ConditionalAssetRisk,
    DCFProject,
    DispatchInterval,
    FinanceCashFlows,
    FinanceFacility,
    FinancePeriod,
    FinancingCashPeriod,
    FinancingStressResult,
    FrozenFinancing,
    MarketObservation,
    MarketPath,
    MarketPathCalendar,
    MarketPathSet,
    SimulationCash,
    SimulationInputs,
    WorkoutPolicy,
    calculate_dcf,
    calculate_finance,
    perfect_foresight_dispatch,
    replay_simulation_draw,
    simulate,
)

START = 2030
YEARS = 30
DRAWS = 10_000
SEED = 189
HOURS = 8760
TARGETS = {
    "annual-dcf": 0.1,
    "monthly-finance": 0.5,
    "annual-draws": 60.0,
    "monthly-draws": 600.0,
    "hourly-battery": 10.0,
}
ACCOUNT = CashAccount("plant", "operating", "GBP")
Operation = Callable[[], dict[str, object]]


def require(condition: bool, message: str) -> None:
    """Report an invalid result, including when Python optimizations are enabled."""
    if not condition:
        raise RuntimeError(message)


def annual_dcf() -> Operation:
    """Prepare 30 whole operating years and a valuation-date outlay."""
    years = range(START, START + YEARS)
    project = DCFProject(
        currency="GBP",
        base_year=START - 1,
        discount_rate=0.07,
        revenue=dict.fromkeys(years, 1_500_000),
        operating_costs=dict.fromkeys(years, 500_000),
        capex={START - 1: 10_000_000},
    )

    def run() -> dict[str, object]:
        started = perf_counter()
        result = calculate_dcf(project)
        seconds, peak = measurement(started)
        expected = -10_000_000 + 1_000_000 * (1 - 1.07**-YEARS) / 0.07
        require(len(result.annual_cashflows) == YEARS + 1, "Incomplete DCF ledger")
        require(
            isclose(result.npv, expected, rel_tol=0, abs_tol=0.005),
            "DCF annuity mismatch",
        )
        return {"seconds": seconds, "peak_rss_mib": peak, "npv_gbp": result.npv}

    return run


def monthly_finance() -> Operation:
    """Prepare signed cash, senior service and distributions over 360 closes."""
    dates = tuple(
        date(year, month, monthrange(year, month)[1])
        for year in range(START, START + YEARS)
        for month in range(1, 13)
    )
    periods = tuple(
        FinancePeriod(on, distribution_request_minor=5, distribution_limit_minor=5)
        for on in dates
    )
    receipts = tuple(CashPosting(f"sales-{on}", ACCOUNT, on, 125) for on in dates)
    costs = tuple(CashPosting(f"cost-{on}", ACCOUNT, on, -25) for on in dates)
    service = tuple(CashPosting(f"debt-{on}", ACCOUNT, on, -80) for on in dates)
    cash_flows = FinanceCashFlows(receipts=receipts, operating_costs=costs)
    facilities = (FinanceFacility("senior", "senior", 0, service),)

    def run() -> dict[str, object]:
        started = perf_counter()
        result = calculate_finance(
            ACCOUNT,
            start=date(START, 1, 1),
            periods=periods,
            cash_flows=cash_flows,
            facilities=facilities,
        )
        seconds, peak = measurement(started)
        require(len(result) == YEARS * 12, "Incomplete finance ledger")
        for index, row in enumerate(result, 1):
            (facility,) = row.facilities
            require(
                (facility.paid_minor, facility.closing_arrears_minor) == (80, 0),
                "Monthly debt service mismatch",
            )
            require(
                (row.cfads_minor, row.distribution_paid_minor, row.cash.closing_minor)
                == (100, 5, 15 * index),
                "Monthly cash waterfall mismatch",
            )
        return {
            "seconds": seconds,
            "peak_rss_mib": peak,
            "closing_cash_pence": result[-1].cash.closing_minor,
        }

    return run


def operating_cash(_path: MarketPath, risk: ConditionalAssetRisk) -> SimulationCash:
    """Aggregate observation cash to annual contractual closes."""
    annual = dict.fromkeys(range(START, START + YEARS), 0)
    for row in risk.periods:
        annual[row.on.year] += 100 - round(100 * row.draws[0])
    return SimulationCash(
        tuple(
            FinancingCashPeriod(date(year, 12, 31), cfads)
            for year, cfads in annual.items()
        )
    )


def simulation_inputs(*, monthly: bool, probability: float = 0.25) -> SimulationInputs:
    """Prepare one unit-weight market path and a frozen annual GBP loan."""
    months = range(1, 13) if monthly else (1,)
    observations = tuple(
        MarketObservation(date(year, month, 1), {})
        for year in range(START, START + YEARS)
        for month in months
    )
    calendar = MarketPathCalendar(
        "monthly" if monthly else "annual",
        observations[0].on,
        observations[-1].on,
    )
    market = MarketPathSet(
        "performance",
        "synthetic",
        date(START - 1, 12, 31),
        calendar,
        {},
        (MarketPath("base", Decimal(1), observations),),
        (),
        {},
    )
    model = AssetRiskModel(
        "outage",
        (AssetRiskFactor(AssetRiskKind.OUTAGE, BernoulliRisk(probability, 0.5)),),
        ((1.0,),),
    )
    service = 80 * len(months)
    terms = FrozenFinancing(
        account=ACCOUNT,
        operating_currency="GBP",
        closes_on=market.as_of,
        facility_id="senior",
        committed_principal_minor=service * YEARS,
        scheduled_principal_minor=(service,) * YEARS,
        initial_coupon_bps=0,
        reset_dates=(),
        reset_margin_bps=0,
        periods=tuple(
            FinancePeriod(date(year, 12, 31)) for year in range(START, START + YEARS)
        ),
        policy=WorkoutPolicy(10_000, 1),
        reserves=(),
        opening_cash_minor=0,
        gearing_limit_minor=service * YEARS,
        sizing_dscr=1,
    )
    return SimulationInputs(market, model, terms, operating_cash, "performance-v1")


def check_draw_cash(
    risk: ConditionalAssetRisk, financing: FinancingStressResult
) -> None:
    """Reconcile annual cash and the first debt shortfall from outage counts."""
    observations = len(risk.periods) // YEARS
    balance = 0
    default_on = None
    for index, period in enumerate(financing.periods):
        start = index * observations
        outage_count = sum(
            row.draws == (0.5,) for row in risk.periods[start : start + observations]
        )
        cfads = 100 * observations - 50 * outage_count
        require(period.workout.cfads_minor == cfads, "Annual CFADS mismatch")
        balance += cfads - 80 * observations
        if default_on is None and balance < 0:
            default_on = date(START + index, 12, 31)
    require(financing.default_on == default_on, "Default date mismatch")


def financed_simulation(*, monthly: bool) -> Operation:
    """Prepare the full 10,000-draw public simulation workload."""
    inputs = simulation_inputs(monthly=monthly)
    count = YEARS * (12 if monthly else 1)

    def run() -> dict[str, object]:
        started = perf_counter()
        result = simulate(
            inputs, seed=SEED, draws_per_path=DRAWS, method="latin-hypercube"
        )
        seconds, peak = measurement(started)
        require(len(result.draws) == DRAWS, "Missing simulation draws")
        require(result.failed_weight == 0, "Unexpected simulation failure weight")
        outages = [0] * count
        for index, draw in enumerate(result.draws):
            require(
                draw.draw_index == index
                and draw.weight == Fraction(1, DRAWS)
                and draw.risk is not None
                and draw.financing is not None,
                "Incomplete weighted draw ledger",
            )
            if draw.risk is None or draw.financing is None:
                raise RuntimeError("Missing financed draw ledger")
            require(len(draw.risk.periods) == count, "Incomplete risk ledger")
            require(len(draw.financing.periods) == YEARS, "Incomplete debt ledger")
            for column, row in enumerate(draw.risk.periods):
                require(row.draws in ((0.0,), (0.5,)), "Invalid outage severity")
                outages[column] += row.draws == (0.5,)
            check_draw_cash(draw.risk, draw.financing)
        require(all(value == DRAWS // 4 for value in outages), "Invalid LHS marginals")
        for index in (0, DRAWS - 1):
            replay = replay_simulation_draw(
                inputs, result.manifest, path_id="base", draw_index=index
            )
            require(replay == result.draws[index], "Same-runtime replay mismatch")
        return {
            "seconds": seconds,
            "peak_rss_mib": peak,
            "draws": len(result.draws),
            "outages_per_period": outages[0],
            "failed_weight": str(result.failed_weight),
            "economic_default_weight": str(result.economic_default_weight),
        }

    return run


def hourly_battery() -> Operation:
    """Prepare one full calendar year of hourly perfect-foresight dispatch."""
    start = datetime(START, 1, 1, tzinfo=UTC)
    hour = timedelta(hours=1)
    starts = tuple(start + index * hour for index in range(HOURS))
    delivery = tuple(DispatchInterval(on, on + hour, on) for on in starts)
    prices = (10, 40, *(25,) * 22)
    market = {
        on: {"power_price_per_mwh": prices[index % 24]}
        for index, on in enumerate(starts)
    }
    battery = Battery(
        import_limit_mw=1,
        export_limit_mw=1,
        charge_efficiency=1,
        discharge_efficiency=1,
    )

    def run() -> dict[str, object]:
        started = perf_counter()
        result = perfect_foresight_dispatch(
            delivery, market, initial_state=BatteryState(0, 1), model=battery
        )
        seconds, peak = measurement(started)
        require(result.termination == "optimal", result.attempts[-1].message)
        require(len(result.steps) == HOURS, "Incomplete battery schedule")
        margin = stored = 0.0
        for index, step in enumerate(result.steps):
            action = step.action
            closing = step.end_state.stored_mwh
            require(
                all(
                    -1e-8 <= value <= 1 + 1e-8
                    for value in (action.import_mwh, action.export_mwh, closing)
                )
                and min(action.import_mwh, action.export_mwh) <= 1e-8
                and isclose(
                    closing,
                    stored + action.import_mwh - action.export_mwh,
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                "Battery interval physics mismatch",
            )
            stored = closing
            margin += action.margin(power_price_per_mwh=prices[index % 24])
        require(
            isclose(margin, 365 * 30, rel_tol=0, abs_tol=1e-5),
            "Battery margin mismatch",
        )
        require(
            isclose(result.steps[-1].end_state.stored_mwh, 0, rel_tol=0, abs_tol=1e-8),
            "Battery terminal energy mismatch",
        )
        return {"seconds": seconds, "peak_rss_mib": peak, "margin_gbp": margin}

    return run


def measurement(started: float) -> tuple[float, float]:
    """Take elapsed and process high-water RSS before checking the result."""
    elapsed = perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return elapsed, rss / (1024**2 if platform.system() == "Darwin" else 1024)


def versions() -> dict[str, str]:
    """Record installed package versions without importing optional backends."""
    packages = {"python": platform.python_version()}
    for name in ("lconrg-uk", "numpy", "pandas", "scipy", "pyarrow", "click", "rich"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "absent"
    return packages


def main() -> None:
    """Run exactly one workload in a fresh process and emit its checked result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=TARGETS)
    args = parser.parse_args()
    fixtures = {
        "annual-dcf": annual_dcf,
        "monthly-finance": monthly_finance,
        "annual-draws": partial(financed_simulation, monthly=False),
        "monthly-draws": partial(financed_simulation, monthly=True),
        "hourly-battery": hourly_battery,
    }
    run = fixtures[args.workload]()
    data = run()
    target = TARGETS[args.workload]
    print(
        json.dumps(
            {
                **data,
                "workload": args.workload,
                "target_seconds": target,
                "versions": versions(),
                "platform": platform.platform(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
