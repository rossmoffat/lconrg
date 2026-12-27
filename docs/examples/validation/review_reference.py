"""Compare #272 execution JSON to a hand transcription of samples/review."""

import json
import sys
from collections.abc import Callable
from datetime import date
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

VALUATION = date(2026, 12, 31)
TARGET = date(2029, 1, 31)
LATER = date(2030, 1, 31)
BILLED = 100 * 1_000 * Decimal("0.5") * Decimal("0.5")
CAPACITY = {TARGET: BILLED * 20, LATER: BILLED * 21}
LIMIT = {
    "GBP": Decimal("0.005"),
    "rate": Decimal("1e-10"),
    "factor": Decimal("1e-12"),
    "quantity": Decimal("1e-7"),
}


def cpi_ratio(payment: date) -> Decimal:
    """Compound the 2% forecast monthly from December 2026 CPI 100."""
    months = (payment.year - 2026) * 12 + payment.month - 12
    return Decimal("1.02") ** (Decimal(months) / 12)


def project(
    asset: str, variant: str, market: str
) -> tuple[dict, date, Decimal, Decimal]:
    """Return nominal costs by date, energy sale date, net MWh and sale cash."""
    if asset == "wind":
        build, end = date(2027, 12, 31), date(2028, 12, 31)
        costs = {build: 8_000_000 * cpi_ratio(build), end: 200_000 * cpi_ratio(end)}
        mwh = 100 * 4_000 * Decimal("0.4")
        return costs, end, mwh, 80 * mwh

    delayed = variant == "delayed"
    end = date(2029 if delayed else 2028, 12, 31)
    fraction = Decimal(184) / 365 if delayed else Decimal(1)
    costs = (
        {date(2028, 12, 31): 11_000_000}
        if delayed
        else {VALUATION: 6_000_000, date(2027, 12, 31): 4_000_000}
    )
    mwh = 100 * 4_000 * Decimal("0.25") * fraction
    fuel = mwh / Decimal("0.5")
    tonnes_each = fuel * Decimal("0.2") / 2
    gas = 26 if delayed else 25
    if market == "high-gas":
        gas = (44 if delayed else 42) * cpi_ratio(end)
    carbon = 27 if delayed else 25
    costs[end] = 400_000 * fraction + mwh + gas * fuel + tonnes_each * (carbon + 5)
    return costs, end, mwh, (81 if delayed else 80) * mwh


def check_cashflows(
    dcf: dict,
    capacity: dict,
    costs: dict,
    end: date,
    mwh: Decimal,
    sales: Decimal,
    strike: Decimal,
    check: Callable,
    factor: Callable,
) -> None:
    """Evaluate original and replaced nominal cash and discounted totals."""
    receipts = {end: sales, **CAPACITY}
    replaced = receipts | {TARGET: strike * BILLED}
    dates = sorted(costs.keys() | receipts.keys())
    for ledger, amounts in (
        (dcf["annual_cashflows"], receipts),
        (capacity["annual_cashflows"], receipts),
        (capacity["repriced_cashflows"], replaced),
    ):
        for row, day in zip(ledger, dates, strict=True):
            if row["payment_date"] != day.isoformat():
                raise AssertionError((dcf["case"], day))
            check(row["discount_factor"], factor(day), "factor")
            cost = costs.get(day, 0)
            revenue = amounts.get(day, 0)
            check(row["revenue"], revenue)
            check(row["capex"], 0 if day == end else cost)
            check(row["operating_costs"], cost if day == end else 0)
            check(row["generation_mwh"], mwh if day == end else 0, "quantity")
            check(row["net_cash"], revenue - cost)
            check(row["discounted_net_cash"], (revenue - cost) * factor(day))


def compare(rows: dict, key: tuple, maxima: dict) -> int:
    """Check all three measures and reinsert the reported full strike."""
    asset, variant, market, hurdle = key
    prefix = "/".join(key)
    costs, end, mwh, sales = project(asset, variant, market)
    percent = 7 if hurdle == "common-real" else 6 if asset == "wind" else 10

    def factor(payment: date) -> Decimal:
        years = Decimal((payment - VALUATION).days) / Decimal("365.25")
        discount = (1 + Decimal(percent) / 100) ** (-years)
        return discount if percent == 10 else discount / cpi_ratio(payment)

    pv_cost = sum(amount * factor(day) for day, amount in costs.items())
    flat = pv_cost / (mwh * factor(end))
    # The contract has explicit service years even outside the operating stub.
    retained = sales * factor(end) + BILLED * 21 * factor(LATER) - pv_cost
    weight = BILLED * factor(TARGET)
    strike = -retained / weight
    npv = retained + 20 * weight
    count = 0

    def check(observed: float, expected: Decimal | int, unit: str = "GBP") -> None:
        nonlocal count
        error = abs(Decimal(str(observed)) - expected)
        if not error.is_finite() or error > LIMIT[unit]:
            raise AssertionError((prefix, unit, expected, observed))
        count += 1
        maxima[unit] = max(maxima.get(unit, 0), error)

    lcoe = rows[prefix + "/lcoe"]["result"]
    dcf = rows[prefix + "/project-npv"]["result"]
    capacity = rows[prefix + "/capacity-break-even"]["result"]
    quote = capacity["quote"]
    check(lcoe["tariffs"]["discounted_cost_gbp"], pv_cost)
    check(lcoe["lcoe_gbp_per_mwh"], flat, "rate")
    check(
        lcoe["tariffs"]["inflation_linked_gbp_per_mwh"], flat / cpi_ratio(end), "rate"
    )
    for row, day in zip(lcoe["annual_cashflows"], sorted(costs), strict=True):
        if row["payment_date_ordinal"] != day.toordinal():
            raise AssertionError((prefix, day))
        check(row["total_cost_gbp"], costs[day])
        check(row["generation_mwh"], mwh if day == end else 0, "quantity")
        check(row["index_multiplier"], cpi_ratio(day), "factor")
        check(row["discount_factor"], factor(day), "factor")
    check(dcf["npv"], npv)
    check(capacity["npv"], npv)
    check(quote["retained_npv"], retained)
    check(quote["discounted_kw_years"], weight, "quantity")
    check(quote["rate_per_kw_year"], strike, "rate")
    check(quote["repriced_npv"], 0)
    check(retained + Decimal(str(quote["rate_per_kw_year"])) * weight, 0)

    for row, day in zip(quote["settlements"], (TARGET, LATER), strict=True):
        eligible = day == TARGET
        if (row["settlement_date"], row["service_year"], row["eligible"]) != (
            day.isoformat(),
            day.year - 1,
            eligible,
        ):
            raise AssertionError((prefix, day))
        check(row["billed_kw_years"], BILLED, "quantity")
        check(row["reporting_discount_factor"], factor(day), "factor")
        check(row["forecast_cash"], CAPACITY[day])
        check(row["retained_forecast_cash"], 0 if eligible else CAPACITY[day])
        check(row["replacement_cash"], strike * BILLED if eligible else 0)
    check_cashflows(dcf, capacity, costs, end, mwh, sales, strike, check, factor)

    print(prefix, "expected / observed")
    for label, expected, actual in (
        ("flat GBP/MWh", flat, lcoe["lcoe_gbp_per_mwh"]),
        ("NPV GBP", npv, dcf["npv"]),
        ("GBP/billed kW-year", strike, quote["rate_per_kw_year"]),
    ):
        print(f"  {label} {expected:.14f} / {actual:.14f}")
    return count


def check_review(report: dict) -> None:
    """Require ten calculated contexts and two inapplicable wind stresses."""
    rows = {row["id"]: row for row in report["runs"]}
    if len(rows) != 36 or len(report["runs"]) != 36:
        raise AssertionError("Expected 36 unique requests")
    maxima: dict[str, Decimal] = {}
    count = 0
    with localcontext() as context:
        context.prec = 60
        for plant, market, hurdle in product(
            (("ccgt", "base"), ("ccgt", "delayed"), ("wind", "base")),
            ("central", "high-gas"),
            ("plant", "common-real"),
        ):
            key = (*plant, market, hurdle)
            skip = plant[0] == "wind" and market == "high-gas"
            for measure in ("lcoe", "project-npv", "capacity-break-even"):
                row = rows["/".join((*key, measure))]
                if row["status"] != ("skipped" if skip else "calculated"):
                    raise AssertionError(row["id"])
            if not skip:
                count += compare(rows, key, maxima)
    print(f"{count} numerical comparisons. Maximum absolute differences")
    for unit, error in maxima.items():
        print(f"  {unit} {error:.4g}")


if __name__ == "__main__":
    check_review(json.loads(Path(sys.argv[1]).read_bytes()))
