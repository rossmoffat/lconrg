"""Format Focus widget evidence from evaluated inputs without session state."""

from collections.abc import Callable, Mapping, Sequence
from typing import NotRequired, TypedDict

from .evaluation import CaseEvaluation, InvalidCase, MissingCase, ValidCase
from .focus_attribution import CostAttribution, MetricAttribution
from .focus_component import DriverCurve, driver_payload
from .focus_metrics import operating_years
from .focus_readout import CostQuote, cost_payload
from .portfolio import CaseKey, TechnologyId
from .studio_finance import comparable, price_basis

ComparisonRow = tuple[str, float | None, str]


def comparison_rows(
    active: CaseEvaluation,
    cases: Sequence[CaseEvaluation],
    technologies: Mapping[TechnologyId, str],
) -> list[ComparisonRow]:
    """Build rows against a confirmed anchor in the supplied display order."""
    anchor = next(
        (
            case
            for case in (active, *cases)
            if isinstance(case, ValidCase) and comparable(case, case)
        ),
        None,
    )
    rows: list[ComparisonRow] = []
    for case in cases:
        value = None
        if isinstance(case, MissingCase):
            status = "Not loaded"
        elif isinstance(case, InvalidCase):
            status = "Invalid"
        elif anchor is None or not comparable(anchor, case):
            status = "Monetary basis not comparable"
        else:
            status = "Selected" if case.key == active.key else "Comparable"
            value = case.result.lcoe_gbp_per_mwh
        rows.append((technologies[case.key.technology_id], value, status))
    return rows


def _metric_bridge(label: str, metric: MetricAttribution) -> list[str]:
    headline = (
        f"{label}: Baseline £{metric.baseline:,.2f} → "
        f"Working £{metric.working:,.2f}/MWh."
    )
    drivers = [
        f"{driver.label}: {driver.delta:+,.2f} £/MWh" for driver in metric.drivers
    ]
    return [
        headline,
        " · ".join([*drivers, f"Total vs baseline: {metric.delta:+,.2f} £/MWh"]),
    ]


def _movement_headline(metric: MetricAttribution) -> str:
    if not metric.delta:
        return "LCOE unchanged against the pricing baseline"
    direction = "+" if metric.delta > 0 else "−"
    headline = f"LCOE {direction}£{abs(metric.delta):,.2f}/MWh"
    if metric.drivers:
        primary = max(metric.drivers, key=lambda entry: abs(entry.delta))
        if (
            primary.delta * metric.delta > 0
            and abs(primary.delta) > sum(abs(row.delta) for row in metric.drivers) / 2
        ):
            headline += f", mainly {primary.label.lower()}"
    return headline


def movement_rows(bridge: CostAttribution | None) -> list[str]:
    """Format the comparable movements for the Focus component."""
    if bridge is None:
        return []
    rows = []
    if bridge.lcoe is not None and bridge.lcoe.drivers:
        rows.extend(
            [_movement_headline(bridge.lcoe), *_metric_bridge("LCOE", bridge.lcoe)]
        )
    if bridge.srmc is not None and bridge.srmc.drivers:
        rows += _metric_bridge("SRMC", bridge.srmc)
    if not rows:
        return []
    rows.append(
        "Compared with the locked pricing baseline. Drivers are applied in order "
        "(gas, carbon, load); interactions go to the later driver."
    )
    return rows


class FocusPayload(TypedDict):
    """Wire keys for the widget, including its empty and invalid states."""

    context: list[str | int]
    ack: str | None
    scenario: str
    case_label: str
    edit_method: str
    comparison: list[ComparisonRow]
    movement: list[str]
    theme: dict[str, str]
    undo: bool
    error: str | None
    quotes: list[CostQuote]
    drivers: dict[str, DriverCurve]
    price_basis: NotRequired[str | None]
    price_basis_short: NotRequired[str]
    year: NotRequired[int | None]
    years: NotRequired[list[int]]
    driver: NotRequired[str]


class FocusDetails(TypedDict):
    """Selected case fields consumed by the Focus widget."""

    price_basis: str | None
    price_basis_short: str
    movement: list[str]
    year: int | None
    years: list[int]
    drivers: dict[str, DriverCurve]
    driver: str
    quotes: list[CostQuote]


def focus_details(
    active: ValidCase,
    baseline: ValidCase,
    peer: ValidCase | None,
    label: Callable[[CaseKey], str],
    fuelled: tuple[CaseKey, ...],
    year: int | None,
    driver: str | None,
    movement: list[str],
    *,
    known_unfuelled: bool = False,
) -> FocusDetails:
    """Prepare the selected case details for the Focus JavaScript component."""
    years = operating_years(active)
    year = year if year in years else None
    drivers = driver_payload(active, baseline, fuelled, label)
    basis = price_basis(active)
    short_basis = (
        "Nominal GBP"
        if basis == "Flat nominal GBP per net MWh"
        else basis.removesuffix(" per net MWh")
        if basis
        else "Price basis unconfirmed"
    )
    return FocusDetails(
        price_basis=basis,
        price_basis_short=short_basis,
        movement=movement,
        year=year,
        years=list(years),
        drivers=drivers,
        driver=driver
        if driver is not None and driver in drivers
        else next(iter(drivers)),
        quotes=cost_payload(
            active, baseline, peer, label, year, known_unfuelled=known_unfuelled
        ),
    )
