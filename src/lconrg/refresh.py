"""Compare annual project valuations from source manifests."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import cache
from pathlib import Path

from ._overrides import _overlay
from .comparison import DCFComparisonBasis, compare_results
from .measures import ProjectMeasure, calculate_measure
from .portfolio import (
    PortfolioEntry,
    _base_case,
    _manifest_inputs,
    _name,
    _object,
    _read,
    _read_text,
    _resolve,
)


def _source_view(entry: PortfolioEntry) -> dict:
    profile = entry.market_profile
    return {
        "case_file": entry.case_file,
        "market": entry.market,
        "market_profile": (
            {
                "source": profile.source_name,
                "price_basis": profile.price_basis,
                "price_base_year": profile.price_base_year,
                "price_base_date": profile.price_base_date,
                "prices": {
                    field: {str(year): price for year, price in amounts.items()}
                    for field, amounts in profile.prices.items()
                },
            }
            if profile is not None
            else None
        ),
        "scenario_sources": dict(entry.scenario_sources or {}),
        "financial_sources": dict(entry.financial_sources or {}),
    }


def _basis(value: ProjectMeasure) -> DCFComparisonBasis | None:
    basis = value.cash_flow_basis
    if basis == "nominal":
        return DCFComparisonBasis(value.valuation_year, "nominal")
    if basis == "real" and value.price_base_year is not None:
        return DCFComparisonBasis(value.valuation_year, "real", value.price_base_year)
    return None


def _npv_decision(
    base: ProjectMeasure,
    alternative: ProjectMeasure,
    base_entry: PortfolioEntry,
    alternative_entry: PortfolioEntry,
) -> dict:
    left_basis, right_basis = _basis(base), _basis(alternative)
    reasons = []
    warnings: tuple[str, ...] = ()
    delta = None
    if left_basis is None or right_basis is None:
        reasons.append("unknown_basis")
    if base.base is None or alternative.base is None:
        reasons.append("metric_unavailable")
    if (
        left_basis is not None
        and right_basis is not None
        and base.base is not None
        and alternative.base is not None
    ):
        decision = compare_results(left_basis, base.base, right_basis, alternative.base)
        reasons.extend(decision.reasons)
        warnings = decision.warnings
        delta = decision.npv_delta
    if base.discount_rate != alternative.discount_rate:
        reasons.append("discount_rate_mismatch")
    if base.discount_rate_basis != alternative.discount_rate_basis:
        reasons.append("discount_basis_mismatch")
    if {name: stream["kind"] for name, stream in base.receipts.items()} != {
        name: stream["kind"] for name, stream in alternative.receipts.items()
    }:
        reasons.append("receipt_scope_mismatch")
    if (base_entry.shared_annual_costs is None) != (
        alternative_entry.shared_annual_costs is None
    ):
        reasons.append("cost_model_mismatch")
    return {
        "unit": base.currency if base.currency == alternative.currency else None,
        "base": base.npv,
        "alternative": alternative.npv,
        "delta": None if reasons else delta,
        "comparable": not reasons,
        "reasons": reasons,
        "warnings": list(warnings),
    }


def _check_market_replacement(
    base: PortfolioEntry, alternative: PortfolioEntry
) -> None:
    original, updated = base.market_profile, alternative.market_profile
    if original is not None and updated is not None:
        if missing := original.prices.keys() - updated.prices.keys():
            raise ValueError(
                "Replacement market CSV omits price columns: "
                f"{', '.join(sorted(missing))}."
            )


def compare_measures(
    base: str | Path,
    *,
    overrides: str | Path | None = None,
    compare: str | Path | None = None,
    measures: Sequence[str] = ("project-npv",),
    case: str | None = None,
) -> dict:
    """Refresh one project's annual NPV from sparse edits or a second manifest.

    Supply exactly one alternative. With multiple base members, select a
    case ID explicitly. The alternative must use the same ID. Sparse edits
    can update fields on that member or its shared financial or named market
    inputs. Every supplied schedule replaces the whole field. A CSV path is
    relative to its declaring document.

    The result contains both valuations, their annual cash flows and the
    alternative-minus-base NPV when the valuation bases match. This first
    slice supports only project NPV and returns the same data as the CLI.
    """
    if (overrides is None) == (compare is None):
        raise ValueError("Provide exactly one of overrides or compare.")
    if tuple(measures) != ("project-npv",):
        raise ValueError("This comparison supports only project-npv.")

    base = Path(base)
    read_text = cache(_read_text)
    read = cache(Path.read_bytes)
    financial, markets, cases = _manifest_inputs(base, read_text)
    name = _select_case(cases, case)
    member = _object(cases[name], "case")
    baseline = _resolve(
        deepcopy(member), base.parent, financial, markets, {}, read, read_text
    )
    left = calculate_measure({name: baseline}, measure="project-npv")
    if overrides is not None:
        origin = Path(overrides)
        updated = _apply_overlay(
            name, member, base, financial, markets, origin, read, read_text
        )
        alternative, edits = updated
        _check_market_replacement(baseline, alternative)
    elif compare is not None:
        origin = Path(compare)
        alt_financial, alt_markets, alt_cases = _manifest_inputs(origin, read_text)
        _select_case(alt_cases, name)
        alternative = _resolve(
            alt_cases[name],
            origin.parent,
            alt_financial,
            alt_markets,
            {},
            read,
            read_text,
        )
        edits = None
    else:
        raise ValueError("Provide exactly one of overrides or compare.")

    right = calculate_measure({name: alternative}, measure="project-npv")
    return {
        "case": name,
        "assumptions_changed": edits,
        "base": {
            "scenario": "base",
            "manifest": str(base),
            "sources": _source_view(baseline),
            **left.to_dict(),
        },
        "alternative": {
            "scenario": "alternative",
            "manifest": str(base if overrides is not None else origin),
            "overrides": str(origin) if overrides is not None else None,
            "sources": _source_view(alternative),
            **right.to_dict(),
        },
        "measures": {"project-npv": _npv_decision(left, right, baseline, alternative)},
    }


def _select_case(cases: dict, name: str | None) -> str:
    if name is None:
        if len(cases) != 1:
            raise ValueError("Select a portfolio case explicitly.")
        name = next(iter(cases))
    _name(name)
    if name not in cases:
        raise ValueError(f"Unknown portfolio case {name!r}.")
    return name


def _apply_overlay(
    name: str,
    member: dict,
    base: Path,
    financial: dict,
    markets: dict,
    origin: Path,
    read: Callable[[Path], bytes],
    read_text: Callable[[Path], str],
) -> tuple[PortfolioEntry, list[dict]]:
    case_file, _ = _base_case(member, base.parent, read_text)
    amended, shared, curves, plant, edits = _overlay(
        name, member, case_file, financial, markets, _read(origin, read_text), origin
    )
    if "shared_annual_costs" not in member and any(
        edit["field"].startswith(
            ("plant.", "scenario.", "financial.", "markets.", "case.market")
        )
        for edit in edits
    ):
        raise ValueError(
            "Plant, operating, financial and market overrides require "
            "shared annual costs."
        )
    entry = _resolve(
        deepcopy(amended),
        base.parent,
        shared,
        curves,
        {},
        read,
        read_text,
        case_file_plant_overrides=deepcopy(plant),
    )
    return entry, edits
