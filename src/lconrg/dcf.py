"""Calculate annual, single-currency pre-tax project cash flows."""

from dataclasses import dataclass, field
from math import fsum

import numpy as np
import pandas as pd

from ._ledger import _dated_values, _discount_factors
from .fx import _finite, _require_currency
from .scenario import _MAX_LEDGER_YEARS, YearMapping, calendar_year


@dataclass(frozen=True, slots=True, kw_only=True)
class DCFProject:
    """Annual project receipts and outlays in one currency's major units.

    Schedules accept year mappings or Series. Unscheduled amounts are zero.
    Use the total from :func:`lconrg.calculate_annual_revenue` for operating
    revenue. Revenue and operating costs may be signed. Positive operating
    costs reduce EBITDA. Enter capex, major maintenance, decommissioning and
    residual value as nonnegative amounts. Residual value is a receipt.

    The base year has a discount factor of one. Match the discount rate to
    the price basis of all schedules, using either nominal amounts and a
    nominal rate or a common real price base and a real rate.
    """

    currency: str
    base_year: int
    discount_rate: float
    revenue: YearMapping | pd.Series = field(default_factory=dict)
    operating_costs: YearMapping | pd.Series = field(default_factory=dict)
    capex: YearMapping | pd.Series = field(default_factory=dict)
    major_maintenance: YearMapping | pd.Series = field(default_factory=dict)
    decommissioning: YearMapping | pd.Series = field(default_factory=dict)
    residual_value: YearMapping | pd.Series = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DCFResult:
    """Annual cash-flow ledger and total net present value in major units."""

    currency: str
    annual_cashflows: pd.DataFrame
    npv: float


def calculate_dcf(project: DCFProject) -> DCFResult:
    """Calculate an unlevered pre-tax DCF from explicit annual schedules.

    The ledger has one row per calendar year from the first scheduled amount
    to the last. It includes EBITDA, capex, lifecycle outlays, residual
    receipts, net cash, and discounted annual and cumulative cash. Lifecycle
    outlays are shown separately from the residual credit. NPV is the final
    cumulative discounted balance. Years before the base compound forward.
    No within-year timing, FX, inflation, tax or financing is calculated.
    """
    _require_currency(project.currency)
    base_year = calendar_year(project.base_year)
    rate = _finite(project.discount_rate, "Discount rate")
    if rate <= -1:
        raise ValueError("Discount rate must be greater than -100%.")

    schedules = {}
    for name, schedule in (
        ("revenue", project.revenue),
        ("operating_costs", project.operating_costs),
        ("capex", project.capex),
        ("major_maintenance", project.major_maintenance),
        ("decommissioning", project.decommissioning),
        ("residual_value", project.residual_value),
    ):
        label = name.replace("_", " ").capitalize()
        amounts = _dated_values(schedule, label)
        if name not in {"revenue", "operating_costs"} and any(
            amount < 0 for amount in amounts.values()
        ):
            raise ValueError(f"{label} must be nonnegative.")
        schedules[name] = amounts

    scheduled_years = {year for schedule in schedules.values() for year in schedule}
    if not scheduled_years:
        raise ValueError("A project must define at least one cash-flow year.")
    first, last = min(scheduled_years), max(scheduled_years)
    if min(first, base_year) < 1 or max(last, base_year) > 9999:
        raise ValueError("Cash-flow years and the base year must be from 1 to 9999.")
    if last - first + 1 > _MAX_LEDGER_YEARS:
        raise ValueError(f"The maximum cash-flow span is {_MAX_LEDGER_YEARS} years.")

    years = pd.RangeIndex(first, last + 1, name="year")
    ledger = pd.DataFrame(
        {
            name: pd.Series(amounts, dtype=float).reindex(years, fill_value=0.0)
            for name, amounts in schedules.items()
        },
        index=years,
    )
    ledger["discount_factor"] = _discount_factors(rate, base_year, years)
    range_error = "The inputs produce cash flows outside the supported numeric range."
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            ledger["ebitda"] = ledger["revenue"] - ledger["operating_costs"]
            ledger["lifecycle_costs"] = (
                ledger["major_maintenance"] + ledger["decommissioning"]
            )
            ledger["net_cash"] = [
                fsum((revenue, -opex, -capex, -maintenance, -decommissioning, residual))
                for revenue, opex, capex, maintenance, decommissioning, residual in (
                    ledger[list(schedules)].itertuples(index=False, name=None)
                )
            ]
            ledger["discounted_net_cash"] = (
                ledger["net_cash"] * ledger["discount_factor"]
            )
        zeroed = ledger["net_cash"].ne(0) & ledger["discounted_net_cash"].eq(0)
        if zeroed.any() or not np.isfinite(ledger.to_numpy()).all():
            raise ValueError(range_error)
        discounted = ledger["discounted_net_cash"].to_list()
        # Accurate prefixes keep small receipts visible when large flows cancel.
        cumulative = [fsum(discounted[:end]) for end in range(1, len(years) + 1)]
    except OverflowError as exc:
        raise ValueError(range_error) from exc

    ledger["cumulative_discounted_cash"] = cumulative
    return DCFResult(project.currency, ledger, cumulative[-1])
