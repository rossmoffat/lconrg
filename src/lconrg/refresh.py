"""Compare annual project valuations from source manifests."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import IO, TypedDict, Unpack

from ._export_files import _publish_exports
from ._manifest_changes import _manifest_changes, _manifest_declarations
from ._overrides import _overlay
from ._refresh_audit import _write_audit
from ._refresh_results import _DECISIONS, _evaluate, _Valuation
from ._split_case import _SplitCase
from .measures import _CapacityRequest
from .portfolio import (
    PortfolioEntry,
    _base_case,
    _manifest_inputs,
    _name,
    _object,
    _read,
    _resolve,
)


class ComparisonOptions(TypedDict, total=False):
    """Selection and valuation options for a project comparison."""

    overrides: str | Path | None
    compare: str | Path | None
    measures: Sequence[str]
    case: str | None
    target: str | None
    start_year: int | None
    term_years: int | None
    quote_basis: str | None


@dataclass(frozen=True, repr=False)
class ComparisonResult:
    """A resolved scenario pair with an independently exportable audit."""

    _report: dict
    _left: _Valuation
    _right: _Valuation
    _measures: tuple[str, ...]

    def to_dict(self) -> dict:
        """Return the same machine-readable comparison as a live request."""
        return deepcopy(self._report)

    def write_audit_csv(self, path: str | Path) -> None:
        """Publish the annual audit CSV at a new destination."""
        _publish_exports({Path(path): self._write_csv}, None)

    def _write_csv(self, output: IO[str], _unused: None) -> None:
        _write_audit(
            output, self._report["case"], self._left, self._right, self._measures
        )


@dataclass(frozen=True)
class _ComparisonSource:
    read: Callable[[Path], bytes]
    working_directory: Path
    resolve_reference: Callable[[Path], Path]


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
        **(
            {"field_origins": dict(entry.field_origins)}
            if entry.field_origins is not None
            else {}
        ),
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
    target: str | None = None,
    start_year: int | None = None,
    term_years: int | None = None,
    quote_basis: str | None = None,
    audit_csv: str | Path | None = None,
) -> dict:
    """Refresh one project's measures from sparse edits or a second manifest.

    Supply exactly one alternative. With multiple base members, select a
    case ID explicitly. The alternative must use the same ID. Sparse edits
    can update fields on that member or its shared financial or named market
    inputs. Every supplied schedule replaces the whole field. A CSV path is
    relative to its declaring document.

    Request any of ``lcoe``, ``project-npv`` and ``capacity-break-even``.
    A capacity comparison uses one payment window and flat or indexed
    convention for both cases. Give a target or each case's sole capacity
    stream is selected. The alternative-minus-base delta is available
    when the results are comparable. Supply ``audit_csv`` for an annual
    side-by-side audit at a new destination. The CLI uses the same backend.
    """
    result = _compare_from_source(
        Path(base),
        _ComparisonSource(Path.read_bytes, Path.cwd(), Path.resolve),
        overrides=overrides,
        compare=compare,
        measures=measures,
        case=case,
        target=target,
        start_year=start_year,
        term_years=term_years,
        quote_basis=quote_basis,
    )
    if audit_csv is not None:
        result.write_audit_csv(audit_csv)
    return result.to_dict()


def _compare_from_source(
    base: Path,
    source: _ComparisonSource,
    **options: Unpack[ComparisonOptions],
) -> ComparisonResult:
    overrides, compare = options.get("overrides"), options.get("compare")
    if (overrides is None) == (compare is None):
        raise ValueError("Provide exactly one of overrides or compare.")
    measures = tuple(options.get("measures", ("project-npv",)))
    if (
        not measures
        or len(set(measures)) != len(measures)
        or set(measures) - _DECISIONS.keys()
    ):
        raise ValueError(
            "Choose distinct measures: lcoe, project-npv, capacity-break-even."
        )
    capacity = _capacity_request(
        measures,
        options.get("target"),
        options.get("start_year"),
        options.get("term_years"),
        options.get("quote_basis"),
    )
    read = cache(source.read)

    def read_text(path: Path) -> str:
        return read(path).decode("utf-8")

    financial, markets, cases, split = _manifest_inputs(base, read_text)
    name = _select_case(cases, options.get("case"))
    member = _object(cases[name], "case")
    baseline = _resolve(
        deepcopy(member),
        base.parent,
        financial,
        markets,
        {},
        read,
        read_text,
        split=split,
    )
    left = _evaluate(name, baseline, measures, capacity)
    if overrides is not None:
        origin = Path(overrides)
        updated = _apply_overlay(
            name,
            member,
            base,
            financial,
            markets,
            origin,
            read,
            read_text,
            measures=measures,
            reference_root=source.working_directory / origin.parent,
            split=split,
        )
        alternative, edits = updated
        _check_market_replacement(baseline, alternative)
    elif compare is not None:
        origin = Path(compare)
        alt_financial, alt_markets, alt_cases, alt_split = _manifest_inputs(
            origin, read_text
        )
        _select_case(alt_cases, name)
        alt_member = _object(alt_cases[name], "case")
        alternative = _resolve(
            deepcopy(alt_member),
            origin.parent,
            alt_financial,
            alt_markets,
            {},
            read,
            read_text,
            split=alt_split,
        )
        edits = _manifest_changes(
            _manifest_declarations(
                base,
                member,
                financial,
                markets,
                baseline,
                read_text,
                source.resolve_reference,
            ),
            _manifest_declarations(
                origin,
                alt_member,
                alt_financial,
                alt_markets,
                alternative,
                read_text,
                source.resolve_reference,
            ),
        )
    else:
        raise ValueError("Provide exactly one of overrides or compare.")

    right = _evaluate(name, alternative, measures, capacity)
    report = {
        "case": name,
        "assumptions_changed": edits,
        "base": {
            "scenario": "base",
            "manifest": str(base),
            "sources": _source_view(baseline),
            **left.report(measures),
        },
        "alternative": {
            "scenario": "alternative",
            "manifest": str(base if overrides is not None else origin),
            "overrides": str(origin) if overrides is not None else None,
            "sources": _source_view(alternative),
            **right.report(measures),
        },
        "measures": {measure: _DECISIONS[measure](left, right) for measure in measures},
    }
    return ComparisonResult(report, left, right, measures)


def _capacity_request(
    measures: tuple[str, ...],
    target: str | None,
    start_year: int | None,
    term_years: int | None,
    quote_basis: str | None,
) -> _CapacityRequest | None:
    if "capacity-break-even" not in measures:
        if any(x is not None for x in (target, start_year, term_years, quote_basis)):
            raise ValueError(
                "Capacity options require the capacity-break-even measure."
            )
        return None
    if quote_basis not in (None, "flat", "indexed"):
        raise ValueError("Capacity quote basis must be flat or indexed.")
    request = _CapacityRequest(target, start_year, term_years, quote_basis)
    request.years()
    return request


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
    *,
    measures: tuple[str, ...],
    reference_root: Path,
    split: _SplitCase | None,
) -> tuple[PortfolioEntry, list[dict]]:
    case_file, _ = _base_case(member, base.parent, read_text)
    amended, shared, curves, plant, edits = _overlay(
        name,
        member,
        case_file,
        financial,
        markets,
        _read(origin, read_text),
        origin,
        reference_root,
    )
    if (
        measures != ("lcoe",)
        and "shared_annual_costs" not in member
        and any(
            edit["field"].startswith(
                ("plant.", "scenario.", "financial.", "markets.", "case.market")
            )
            for edit in edits
        )
    ):
        raise ValueError(
            "Plant, operating, financial and market overrides require "
            "shared annual costs."
        )
    if measures == ("lcoe",) and any(
        edit["field"].startswith(("dcf.", "annual_receipts.")) for edit in edits
    ):
        raise ValueError("DCF and receipt overrides require a project measure.")
    entry = _resolve(
        deepcopy(amended),
        base.parent,
        shared,
        curves,
        {},
        read,
        read_text,
        case_file_plant_overrides=deepcopy(plant),
        split=split,
        edits=edits,
    )
    return entry, edits
