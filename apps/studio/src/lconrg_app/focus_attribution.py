"""Reconcile pricing-baseline deltas to a repeatable engine calculation bridge."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from lconrg import ComparisonMeasure, calculate_lcoe

from .evaluation import ValidCase
from .focus_metrics import FocusMetrics, focus_metrics, operating_years
from .revisions import driver_values
from .studio_finance import comparable

_Driver = Literal["gas", "carbon", "load"]
_Metric = Literal["lcoe", "srmc", "fixed"]
_DRIVERS: tuple[tuple[_Driver, str, str], ...] = (
    ("gas", "fuel_price_gbp_per_mwh", "Gas price"),
    ("carbon", "carbon_price_gbp_per_tonne", "Carbon price"),
    ("load", "load_factor", "Load factor"),
)


@dataclass(frozen=True)
class DriverContribution:
    """One signed step in the selected metric's displayed currency units."""

    label: str
    delta: float


@dataclass(frozen=True)
class MetricAttribution:
    """Visible endpoints and a penny-reconciled bridge between them."""

    baseline: float
    working: float
    delta: float
    drivers: tuple[DriverContribution, ...]


@dataclass(frozen=True)
class CostAttribution:
    """Pricing-baseline movements on the same delivery selection."""

    lcoe: MetricAttribution | None
    srmc: MetricAttribution | None
    fixed: MetricAttribution | None


def _pennies(value: float) -> int:
    # Match the displayed endpoints, rather than rounding each raw interval
    # independently. Integer differences then telescope to the displayed total.
    return int(f"{value:.2f}".replace(".", ""))


def display_delta(working: float, baseline: float) -> float:
    """Subtract the shown baseline from the shown working amount, in GBP."""
    return (_pennies(working) - _pennies(baseline)) / 100


def pricing_comparable(
    pricing: ValidCase,
    working: ValidCase,
    measure: ComparisonMeasure = ComparisonMeasure.LCOE,
    year: int | None = None,
) -> bool:
    """Require the same case and monetary terms for a pricing-baseline delta."""
    return pricing.key == working.key and comparable(pricing, working, measure, year)


def _driver_steps(
    pricing: ValidCase, working: ValidCase, year: int | None
) -> tuple[list[tuple[str, FocusMetrics]], bool]:
    if operating_years(pricing) != operating_years(working):
        return [], False
    steps: list[tuple[str, FocusMetrics]] = []
    base = pricing.effective_inputs
    target = working.effective_inputs
    case = base
    for driver, field, label in _DRIVERS:
        values = driver_values(target, driver)
        if driver_values(base, driver) == values:
            continue
        case = replace(case, scenario=replace(case.scenario, **{field: values}))
        try:
            result = calculate_lcoe(case.plant, case.scenario, case.financial)
        except ValueError:
            # An externally restored pair can make an intermediate invalid
            # even though both endpoints are valid. Do not fake that step.
            return steps, False
        steps.append((label, focus_metrics(ValidCase(working.key, result, case), year)))
    return steps, True


def _metric_bridge(
    metric: _Metric,
    baseline: FocusMetrics,
    working: FocusMetrics,
    steps: Sequence[tuple[str, FocusMetrics]],
    *,
    complete: bool,
) -> MetricAttribution | None:
    start, end = getattr(baseline, metric), getattr(working, metric)
    if start is None or end is None:
        return None
    start_p, end_p = _pennies(start), _pennies(end)
    previous = start_p
    drivers = []
    for label, metrics in steps:
        value = getattr(metrics, metric)
        if value is None:
            complete = False
            break
        current = _pennies(value)
        drivers.append(DriverContribution(label, (current - previous) / 100))
        previous = current
    if end_p != previous:
        label = "Other assumptions" if complete else "Combined changes"
        drivers.append(DriverContribution(label, (end_p - previous) / 100))
    return MetricAttribution(
        start_p / 100, end_p / 100, (end_p - start_p) / 100, tuple(drivers)
    )


def cost_attribution(
    pricing: ValidCase, working: ValidCase, year: int | None = None
) -> CostAttribution | None:
    """Replay gas, carbon and load in that order from a same-case pricing anchor.

    Interactions are assigned to the later step. SRMC uses the same delivery
    selection as the KPI, so changing annual load may alter the multi-year
    weights, but not a single generating year's marginal cost by itself.
    """
    eligible = {
        metric: pricing_comparable(pricing, working, measure, year)
        for metric, measure in (
            ("lcoe", ComparisonMeasure.LCOE),
            ("srmc", ComparisonMeasure.SRMC),
            ("fixed", ComparisonMeasure.FIXED_COST),
        )
    }
    if not any(eligible.values()):
        return None
    base, current = focus_metrics(pricing, year), focus_metrics(working, year)
    steps, complete = _driver_steps(pricing, working, year)

    def bridge(metric: _Metric) -> MetricAttribution | None:
        if not eligible[metric]:
            return None
        return _metric_bridge(metric, base, current, steps, complete=complete)

    return CostAttribution(bridge("lcoe"), bridge("srmc"), bridge("fixed"))
