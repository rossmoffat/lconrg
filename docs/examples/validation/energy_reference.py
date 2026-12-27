"""Check the #187 engineering references using an installed LCONRG wheel."""

import csv
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from importlib.metadata import version
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

import lconrg
from lconrg import (
    Battery,
    BatteryState,
    DispatchForecast,
    DispatchInterval,
    HybridFlow,
    HybridPlant,
    HybridPrice,
    HybridSettlement,
    HybridSettlementTerms,
    MeteredInterval,
    PowerContract,
    PowerContractInterval,
    PowerIntervalSettlement,
    calculate_lcoe,
    load_case,
    optimise_dispatch,
    perfect_foresight_dispatch,
    settle_hybrid_dispatch,
    settle_hybrid_schedule,
    settle_metered_intervals,
    settle_power_contracts,
)

T = TypeVar("T")

CASH = 0.005
QUANTITY = 1e-6
RATE = 1e-9
VINTAGE = "ONS D7BT 2026-12-16"
CPI = {
    "2026-07": 142.9,
    "2026-08": 143.6,
    "2026-09": 144.1,
    "2026-10": 144.9,
    "2026-11": 144.5,
}


def check(
    label: str, observed: float, expected: float | Decimal, tolerance: float
) -> None:
    """Print and check each number without any relative tolerance."""
    error = abs(observed - float(expected))
    print(
        f"{label}: expected {float(expected):.15g}, observed {observed:.15g}, "
        f"absolute difference {error:.3g}"
    )
    if not isclose(observed, float(expected), rel_tol=0, abs_tol=tolerance):
        raise AssertionError(label)


def cli(*args: str | Path) -> dict:
    """Invoke the installed console script beside this Python interpreter."""
    executable = Path(sys.executable).parent / "lconrg"
    return json.loads(subprocess.check_output([executable, *args]))  # noqa: S603


def decimal(value: int | float | str | Decimal) -> Decimal:
    """Convert the displayed input value without introducing float digits."""
    return Decimal(str(value))


def desnz_reference(
    path: Path, *, omit_fixed_after: int | None = None
) -> tuple[Decimal, tuple[Decimal, ...]]:
    """Discount independent cost and energy sums from the transcribed inputs."""
    case = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    plant, market, finance = (case[key] for key in ("plant", "scenario", "financial"))

    def pv(amount: int | Decimal, year: int) -> Decimal:
        return decimal(amount) / (1 + finance["discount_rate"]) ** (
            year - finance["base_year"]
        )

    def annual(value: T | dict[str, T], year: int) -> T:
        return value[str(year)] if isinstance(value, dict) else value

    curve = {}
    if name := market.get("market_data_csv"):
        with (path.parent / name).open(encoding="utf-8", newline="") as file:
            curve = {int(row["year"]): row for row in csv.DictReader(file)}
    capex = sum(
        pv(value, int(year)) for year, value in plant["capital_cost_gbp"].items()
    )
    fixed = variable = fuel = carbon = energy = Decimal(0)
    mwh = plant["capacity_mw"] * market["hours_in_year"]
    mwh *= market["load_factor"] * plant["availability"]
    start = plant["start_year"]
    for year in range(start, start + plant["lifetime_years"]):
        energy += pv(mwh, year)
        if omit_fixed_after is None or year <= omit_fixed_after:
            fixed += pv(annual(plant["fixed_opex_gbp"], year), year)
        variable += pv(mwh * plant["variable_opex_gbp_per_mwh"], year)
        if intensity := plant.get("fuel_carbon_intensity_t_per_mwh"):
            prices = curve.get(year, market)
            thermal_mwh = mwh / plant["efficiency"]
            fuel_price = decimal(annual(prices["fuel_price_gbp_per_mwh"], year))
            carbon_price = decimal(annual(prices["carbon_price_gbp_per_tonne"], year))
            fuel += pv(thermal_mwh * fuel_price, year)
            carbon += pv(thermal_mwh * intensity * carbon_price, year)
    return energy, (capex, fixed, variable, fuel, carbon)


def check_desnz(repo: Path) -> None:
    """Reconcile generation and costs in the annual DESNZ transcriptions."""
    source = repo / "samples/desnz/2025"
    for path in (
        source / "annex-b/ccgt_h_class__2025_medium.json",
        source / "annex-b/onshore_wind__2025_medium.json",
        source / "2030-portfolio/gas-ccgt__2030-central.json",
        source / "2030-portfolio/gas-ccgt__2030-high-load.json",
    ):
        expected_energy, expected_costs = desnz_reference(path)
        case = load_case(path)
        result = calculate_lcoe(case.plant, case.scenario, case.financial)
        ledger = result.annual_cashflows
        check(
            f"{path.stem} PV MWh",
            ledger.discounted_generation_mwh.sum(),
            expected_energy,
            QUANTITY,
        )
        for column, expected in zip(
            (
                "capital_gbp",
                "fixed_opex_gbp",
                "variable_opex_gbp",
                "fuel_gbp",
                "carbon_emissions_gbp",
            ),
            expected_costs,
            strict=True,
        ):
            check(
                f"{path.stem} PV {column}",
                (ledger[column] * ledger.discount_factor).sum(),
                expected,
                CASH,
            )
        expected_cost = sum(expected_costs)
        expected_lcoe = expected_cost / expected_energy
        check(f"{path.stem} Python LCOE", result.lcoe_gbp_per_mwh, expected_lcoe, RATE)
        output = cli("run", path, "--json")
        (record,) = output.values()
        check(f"{path.stem} CLI LCOE", record["lcoe_gbp_per_mwh"], expected_lcoe, RATE)
        if "onshore" in path.stem:
            _, truncated = desnz_reference(path, omit_fixed_after=2061)
            print(
                "Annex B wind with truncated O&M: "
                f"{sum(truncated) / expected_energy:.12f}"
            )
            print(f"PV omitted O&M: {expected_cost - sum(truncated):.6f}")


def check_cpi(work: Path) -> None:
    """Verify conversions on both sides of the CPI price date."""
    for source, due, expected_cash in (
        ("2026-07", "2026-10-31", 1013.995801259622),
        ("2026-07", "2026-11-30", 1011.196641007698),
        ("2026-11", "2026-07-31", 988.927335640138),
        ("2026-10", "2026-11-30", 997.239475500345),
    ):
        payment_month = due[:7]
        request = {
            "plant": {
                "capacity_mw": 1,
                "efficiency": 1,
                "start_year": 2027,
                "lifetime_years": 1,
                "capital_cost_gbp": {"2026": 1000},
                "price_base_date": source,
            },
            "scenario": {"load_factor": 1},
            "financial": {
                "base_year": 2026,
                "discount_rate": 0.08,
                "price_basis": "real",
                "discount_rate_basis": "nominal",
                "dated": {
                    "valuation_date": "2026-07-01",
                    "reporting_price_date": "2026-07",
                    "year_end": due[5:],
                    "inflation_actuals": {
                        "source": "uk_cpi",
                        "vintage": VINTAGE,
                        "months": CPI,
                    },
                    "inflation_forecast": 0,
                },
            },
        }
        path = work / "cpi.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        case = load_case(path)
        result = calculate_lcoe(
            case.plant, case.scenario, case.financial, include_inflation_audit=True
        )
        (entry,) = result.inflation_audit
        if (entry.price_base_month, entry.payment_date, entry.actuals_vintage) != (
            source,
            due,
            VINTAGE,
        ) or {entry.base_cpi_source, entry.payment_cpi_source} != {"actual"}:
            raise AssertionError("CPI actuals or vintage did not match the request")
        expected_ratio = decimal(CPI[payment_month]) / decimal(CPI[source])
        check("CPI multiplier", entry.applied_multiplier, expected_ratio, 1e-12)
        row = result.annual_cashflows.loc[2026]
        # This observed nominal cost is inspected before any discount is applied.
        check(f"CPI {source} to {payment_month}", row.capital_gbp, expected_cash, RATE)
        audit_path = work / f"cpi-{source}-{payment_month}-audit.csv"
        cli("run", path, "--json", "--inflation-audit-csv", audit_path)
        with audit_path.open(encoding="utf-8", newline="") as file:
            (cli_audit,) = csv.DictReader(file)
        check(
            "CLI CPI multiplier",
            float(cli_audit["applied_multiplier"]),
            expected_ratio,
            1e-12,
        )


def check_ar6_differences(intervals: list[PowerIntervalSettlement]) -> None:
    """Check resolved eligible quantities, signed differences and payout date."""
    for row, volume, amount in zip(
        intervals, (1, 1, 2, 3), (25, 75, 0, -45), strict=True
    ):
        (line,) = (line for line in row.lines if line.component == "cfd_difference")
        check("AR6 eligible MWh", line.quantity_mwh, volume, QUANTITY)
        check("AR6 difference", line.amount, amount, CASH)
        if line.payment_date != date(2030, 3, 10):
            raise AssertionError("CfD cash differs from the supplied payment date")


def check_power(work: Path, *, gb: bool, alternate_achieved: bool = False) -> None:
    """Reconcile hourly GB CfD or half-hourly Irish merchant payments."""
    first = datetime(2030, 1, 31, tzinfo=UTC)
    end = first + timedelta(days=2)
    width = timedelta(minutes=60 if gb else 30)
    starts = tuple(first + i * width for i in range((end - first) // width))
    if gb:
        active = starts[22:26]
        quantities = (2, 1, 4, 3)
        eligible = dict.fromkeys(starts, 0) | dict(
            zip(active, (1, 1, 2, 3), strict=True)
        )
        prices = (40, -10, 20, 100) if alternate_achieved else (40, 20, -10, 100)
        paid = date(2030, 2, 5)
        contracts = (
            PowerContract(
                "AR6",
                "cfd",
                active[0],
                active[-1] + width,
                75,
                "synthetic resolved strike",
                production_share=1,
                difference_rule="gb-ar6-intermittent-2024-03-13",
            ),
        )
        terms = tuple(
            PowerContractInterval(
                "AR6", start, date(2030, 3, 10), imrp, effective_strike_per_mwh=75
            )
            for start, imrp in zip(active, (50, 0, -5, 90), strict=True)
        )
    else:
        active = starts[47:49]
        quantities = (2, 1)
        prices = (50, -20)
        paid = date(2030, 2, 20)
        eligible, contracts, terms = None, (), ()
    inputs = dict(zip(active, zip(quantities, prices, strict=True), strict=True))
    rows = tuple(
        MeteredInterval(
            start,
            start + width,
            *inputs.get(start, (0, 0)),
            paid if start in inputs else start.date(),
        )
        for start in starts
    )
    options = {
        "first_day": first.date(),
        "end_day": end.date(),
        "calendar": "GB" if gb else "IE",
        "currency": "GBP" if gb else "EUR",
        "energy_unit": "MWh",
        "interval_minutes": width.seconds // 60,
        "pricing_resolution_minutes": width.seconds // 60,
    }
    result = settle_power_contracts(
        rows, contracts, terms, **options, eligible_energy=eligible
    )
    request = {
        "schema_version": 1,
        **options,
        "observations": [asdict(row) for row in rows],
        "contracts": [asdict(item) for item in contracts],
        "contract_intervals": [asdict(item) for item in terms],
    }
    if eligible is not None:
        request["eligible_energy"] = {
            key.isoformat(): value for key, value in eligible.items()
        }
    path = work / "power.json"
    path.write_text(
        json.dumps(request, default=lambda value: value.isoformat()), encoding="utf-8"
    )
    normalized = json.loads(
        json.dumps(asdict(result), default=lambda value: value.isoformat())
    )
    if cli("settle-power", path) != normalized:
        raise AssertionError("CLI and Python power ledgers differ")

    active_intervals = [row for row in result.intervals if row.start_utc in active]
    expected_sales = tuple(
        mwh * price for mwh, price in zip(quantities, prices, strict=True)
    )
    for row, volume, sale in zip(
        active_intervals, quantities, expected_sales, strict=True
    ):
        sale_lines = [line for line in row.lines if line.component.endswith("_sale")]
        if {line.payment_date for line in sale_lines} != {paid}:
            raise AssertionError(
                "Achieved sales do not match the supplied payment date"
            )
        check(
            "Sold MWh", sum(line.quantity_mwh for line in sale_lines), volume, QUANTITY
        )
        check("Achieved sale", sum(line.amount for line in sale_lines), sale, CASH)
    if gb:
        check_ar6_differences(active_intervals)
    else:
        merchant = settle_metered_intervals(rows, **options)
        if merchant.months != result.months:
            raise AssertionError("Merchant-only API and no-contract rollups differ")
    expected_months = ((200, 0), (215, 360), (0, 55)) if gb else ((100, 0), (-20, 80))
    if alternate_achieved:
        expected_months = ((170, 0), (335, 450), (0, 55))
    for row, (accrued, cash) in zip(result.months, expected_months, strict=True):
        check(
            f"{options['calendar']} {row.month_start} accrual",
            row.accrued_revenue,
            accrued,
            CASH,
        )
        check(
            f"{options['calendar']} {row.month_start} cash",
            row.settled_cash,
            cash,
            CASH,
        )


def solar_hybrid(*, fixed: bool) -> HybridSettlement:
    """Use daylight solar output and a forecast revision before February sales."""
    start = datetime(2030, 1, 31, tzinfo=UTC)
    hour = timedelta(hours=1)
    starts = tuple(start + i * hour for i in range(48))
    intervals = tuple(DispatchInterval(t, t + hour, t) for t in starts)
    renewable = dict.fromkeys(starts, 0) | {starts[12]: 3, starts[13]: 2}
    prices = dict.fromkeys(starts, 0) | {
        starts[12]: 10,
        starts[13]: 30,
        starts[36]: 20,
        starts[37]: 100,
    }
    plant = HybridPlant(
        Battery(1, 0.5, 0.8, 0.625, terminal_energy_mwh=0),
        2,
        renewable,
        rolling_inventory_value_per_mwh=1,
    )
    opening = BatteryState(0, 1)
    terms = HybridSettlementTerms(
        start.date(),
        (start + 48 * hour).date(),
        "GB",
        "GBP",
        60,
        60,
        (
            PowerContract(
                "solar",
                "cfd",
                starts[12],
                starts[14],
                50,
                "synthetic",
                production_share=1,
            ),
        ),
        tuple(
            PowerContractInterval("solar", t, t.date(), prices[t])
            for t in starts[12:14]
        ),
    )
    outturn = tuple(HybridPrice(t, prices[t], t.date()) for t in starts)
    if fixed:
        flows = [HybridFlow() for _ in starts]
        flows[12] = HybridFlow(charge_mwh=1)
        flows[36] = HybridFlow(discharge_mwh=0.5)
        return settle_hybrid_schedule(plant, opening, intervals, flows, outturn, terms)
    early = prices | {starts[36]: 80, starts[37]: 20}
    forecasts = tuple(
        DispatchForecast(t, start - hour, {"power_price_per_mwh": early[t]})
        for t in starts
    ) + tuple(
        DispatchForecast(
            t, starts[36] - timedelta(minutes=15), {"power_price_per_mwh": prices[t]}
        )
        for t in starts[36:38]
    )
    solution = optimise_dispatch(
        intervals, forecasts, horizon=2, initial_state=opening, model=plant
    )
    return settle_hybrid_dispatch(plant, opening, solution, outturn, terms)


def check_dispatch() -> None:
    """Check half-hourly storage and solar hybrid dispatch balances."""
    start = datetime(2030, 1, 1, tzinfo=UTC)
    step = timedelta(minutes=30)
    intervals = tuple(DispatchInterval(t, t + step, t) for t in (start, start + step))
    battery = Battery(2, 0.6, 0.8, 0.75, terminal_value_per_mwh=20)
    separate = perfect_foresight_dispatch(
        intervals,
        {start: {"power_price_per_mwh": 8}, start + step: {"power_price_per_mwh": 40}},
        initial_state=BatteryState(0, 1),
        model=battery,
    )
    coarse = perfect_foresight_dispatch(
        (DispatchInterval(start, start + 2 * step, start),),
        {start: {"power_price_per_mwh": 24}},
        initial_state=BatteryState(0, 1),
        model=battery,
    )
    if separate.termination != "optimal" or coarse.termination != "optimal":
        raise AssertionError("Both dispatch runs must be optimal")
    charge, sale = separate.steps
    check("Standalone purchased MWh", charge.action.import_mwh, 1, QUANTITY)
    check(
        "Standalone opening-half-hour closing MWh",
        charge.end_state.stored_mwh,
        0.8,
        QUANTITY,
    )
    check("Standalone sold MWh", sale.action.export_mwh, 0.3, QUANTITY)
    check("Standalone final stored MWh", sale.end_state.stored_mwh, 0.4, QUANTITY)
    check(
        "Standalone grid cash",
        charge.action.margin(power_price_per_mwh=8)
        + sale.action.margin(power_price_per_mwh=40),
        4,
        CASH,
    )
    check("Standalone terminal value", battery.terminal_value(sale.end_state), 8, CASH)
    (averaged,) = coarse.steps
    check(
        "Standalone averaged-hour import MWh", averaged.action.import_mwh, 0, QUANTITY
    )
    check(
        "Standalone averaged-hour export MWh", averaged.action.export_mwh, 0, QUANTITY
    )
    check(
        "Standalone averaged-hour stored MWh",
        averaged.end_state.stored_mwh,
        0,
        QUANTITY,
    )

    for fixed, expected_cash, exported in ((False, 50, (0, 0.5)), (True, 10, (0.5, 0))):
        result = solar_hybrid(fixed=fixed)
        mode = result.mode
        stored = (0.8, 0.8, 0.8, 0) if not fixed else (0.8, 0.8, 0, 0)
        active = (12, 13, 36, 37)
        for row, power, state, direct, storage in zip(
            (result.intervals[i] for i in active),
            (result.power.intervals[i] for i in active),
            stored,
            (2, 2, 0, 0),
            (0, 0, *exported),
            strict=True,
        ):
            check("Solar direct MWh", row.direct_export_mwh, direct, QUANTITY)
            check("Solar battery export MWh", row.battery.export_mwh, storage, QUANTITY)
            check("Solar stored MWh", row.end_state.stored_mwh, state, QUANTITY)
            check("Solar curtailed MWh", row.curtailed_mwh, 0, QUANTITY)
            check("Solar strike-eligible MWh", power.eligible_mwh, direct, QUANTITY)
        check(
            f"Solar {mode} conversion loss MWh",
            sum(row.available_mwh - row.export_mwh for row in result.intervals),
            0.5,
            QUANTITY,
        )
        january, february = result.months
        check(f"Solar {mode} January cash", january.operating_cash, 200, CASH)
        check(
            f"Solar {mode} February cash", february.operating_cash, expected_cash, CASH
        )


def main(repo: Path) -> None:
    """Run all checks from outside the checkout using the installed wheel."""
    installed = Path(lconrg.__file__).resolve()
    if (
        not installed.is_relative_to(Path(sys.prefix).resolve())
        or installed.is_relative_to(repo)
        or sys.prefix == sys.base_prefix
    ):
        raise RuntimeError(
            f"Isolated wheel installation required, imported {installed}"
        )
    print(f"LCONRG {version('lconrg-uk')} on Python {sys.version.split()[0]}")
    with TemporaryDirectory(dir=Path.cwd()) as directory, localcontext() as context:
        context.prec = 50
        work = Path(directory)
        check_desnz(repo)
        check_cpi(work)
        check_power(work, gb=True)
        check_power(work, gb=True, alternate_achieved=True)
        check_power(work, gb=False)
        check_dispatch()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
