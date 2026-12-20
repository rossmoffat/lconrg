"""Write an analyst audit from the same valuations used in a refresh report."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import IO

from ._export_files import _publish_exports
from ._refresh_results import _DECISIONS, _Valuation
from .scenario import calendar_year

_COLUMNS = (
    "case",
    "view",
    "year",
    "metric",
    "stream",
    "base_scenario",
    "alternative_scenario",
    "base_value",
    "alternative_value",
    "delta",
    "base_unit",
    "alternative_unit",
    "base_price_basis",
    "alternative_price_basis",
    "base_price_period",
    "alternative_price_period",
    "base_valuation",
    "alternative_valuation",
    "delta_unavailable_reason",
)
_FORECAST_COLUMNS = {
    "revenue",
    "ebitda",
    "net_cash",
    "discounted_net_cash",
    "cumulative_discounted_cash",
}


@dataclass(frozen=True)
class _Line:
    year: int
    metric: str
    stream: str = ""


@dataclass(frozen=True)
class _Basis:
    currency: str | None = None
    prices: str | None = None
    price_period: str | int | None = None
    valuation: str | int | None = None

    def unit(self, metric: str) -> str | None:
        if metric in ("generation_mwh", "discounted_generation_mwh"):
            return "MWh"
        if metric == "billed_kw":
            return "kW"
        if metric == "discount_factor":
            return "dimensionless"
        return self.currency


@dataclass(frozen=True)
class _AnnualView:
    basis: _Basis
    values: dict[_Line, float | None]
    years: frozenset[int] = frozenset()
    streams: frozenset[str] = frozenset()


def _project_view(result: _Valuation) -> _AnnualView:
    project = result.project
    if project is None:
        return _AnnualView(_Basis(), {})
    basis = _Basis(
        project.currency,
        project.cash_flow_basis,
        project.price_base_year,
        project.valuation_year,
    )
    # If the forecast is incomplete but repricing succeeded, its cost,
    # generation and timing columns still describe the original project.
    dcf = project.base or result.repriced
    annual = dcf.annual_cashflows if dcf is not None else None
    lines: dict[_Line, float | None] = {}
    years: set[int] = set()
    if annual is not None:
        years.update(calendar_year(year) for year in annual.index)
        for metric, values in annual.items():
            lines.update(
                {
                    _Line(calendar_year(year), str(metric)): (
                        None
                        if project.base is None and metric in _FORECAST_COLUMNS
                        else float(value)
                    )
                    for year, value in values.items()
                }
            )
    for stream, desc in project.receipts.items():
        cash = {int(year): value for year, value in desc["cash"].items()}
        # Sparse receipts have zero cash on unscheduled years within the
        # known calendar. A missing forecast is explicitly None.
        lines.update(
            {
                _Line(year, "stream_cash", stream): cash.get(year, 0.0)
                for year in years | cash.keys()
            }
        )
        # A missing billed quantity has no implied monetary or physical value.
        lines.update(
            {
                _Line(int(year), "billed_kw", stream): value
                for year, value in desc.get("billed_kw", {}).items()
            }
        )
    years.update(line.year for line in lines)
    return _AnnualView(basis, lines, frozenset(years), frozenset(project.receipts))


def _lcoe_view(result: _Valuation) -> _AnnualView:
    levelised = result._lcoe_report()
    if levelised is None:
        return _AnnualView(_Basis(), {})
    finance = levelised["finance"]
    basis = _Basis(
        "GBP", finance["basis"], finance["reporting_period"], finance["valuation_date"]
    )
    columns = levelised["annual_cashflows"]
    lines = {
        _Line(row["year"], metric): value
        for row in columns
        for metric, value in row.items()
        if metric != "year"
    }
    return _AnnualView(basis, lines, frozenset(row["year"] for row in columns))


def _absent_reason(line: _Line, view: _AnnualView) -> str:
    if not view.values:
        return "annual_view_unavailable"
    if line.stream and line.stream not in view.streams:
        return "stream_not_present"
    if line.metric == "billed_kw":
        return "billed_kw_not_declared"
    if line.year not in view.years:
        return "year_not_in_ledger"
    return "metric_not_applicable"


def _paired(
    line: _Line,
    base: _AnnualView,
    alternative: _AnnualView,
    blocked: list[str],
) -> tuple[float | None, float | None, float | None, str]:
    left, right = base.values.get(line), alternative.values.get(line)
    reasons = blocked.copy()
    for side, view in (("base", base), ("alternative", alternative)):
        if line not in view.values:
            reasons.append(f"{side}:{_absent_reason(line, view)}")
        elif view.values[line] is None:
            reasons.append(f"{side}:forecast_missing")
    if reasons or left is None or right is None:
        return left, right, None, ";".join(reasons)
    delta = right - left
    if not isfinite(delta):
        return left, right, None, "delta_outside_numeric_range"
    return left, right, delta, ""


def _rows(
    case: str,
    view: str,
    base: _AnnualView,
    alternative: _AnnualView,
    blocked: list[str],
) -> Iterable[tuple]:
    a, b = base.basis, alternative.basis
    for line in sorted(
        base.values.keys() | alternative.values.keys(),
        key=lambda x: (x.year, x.metric, x.stream),
    ):
        left, right, delta, reason = _paired(line, base, alternative, blocked)
        yield (
            case,
            view,
            line.year,
            line.metric,
            line.stream,
            "base",
            "alternative",
            left,
            right,
            delta,
            a.unit(line.metric),
            b.unit(line.metric),
            a.prices,
            b.prices,
            a.price_period,
            b.price_period,
            a.valuation,
            b.valuation,
            reason,
        )


def _write_audit(
    path: Path,
    case: str,
    base: _Valuation,
    alternative: _Valuation,
    measures: tuple[str, ...],
) -> None:
    views: list[tuple[str, _AnnualView, _AnnualView, list[str]]] = []
    if "project-npv" in measures or "capacity-break-even" in measures:
        reasons = _DECISIONS["project-npv"](base, alternative)["reasons"]
        views.append(
            ("project", _project_view(base), _project_view(alternative), reasons)
        )
    if "lcoe" in measures:
        reasons = _DECISIONS["lcoe"](base, alternative)["reasons"]
        views.append(("lcoe", _lcoe_view(base), _lcoe_view(alternative), reasons))
    if not any(left.values or right.values for _, left, right, _ in views):
        raise ValueError("Selected comparison has no annual values to audit.")

    def write(output: IO[str], _unused: None) -> None:
        writer = csv.writer(output)
        writer.writerow(_COLUMNS)
        for label, left, right, reasons in views:
            writer.writerows(_rows(case, label, left, right, reasons))

    _publish_exports({path: write}, None)
