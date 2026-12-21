"""Preview and replay a deterministic review of independent plant cases."""

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from os.path import normpath
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from ._ledger import (
    _normalize_dated_costs,
    _operating_quantities,
    _resolve_annual_ledger,
    _validate_plant_and_finance,
)
from ._overrides import _fields
from ._pricing import ResolvedPricing, resolve_pricing
from ._receipts import _ReceiptStream, _streams
from ._review_market import _Market, _market_definitions
from ._split_case import (
    _DATED_FIELDS,
    _compose_split,
    _data_fields,
    _document,
    _identifier,
    _reference,
    _section,
    _SplitCase,
)
from .case import Case, _parse_sections, load_json_without_duplicates
from .dated import _finite, build_timeline, date_month, exact_date, inflation_levels
from .dcf import DCFProject
from .measures import _contract
from .portfolio import (
    _check_split_revenue_sources,
    _load_revenue_inputs,
    _resolve_shared_inputs,
    _validate_shared_market,
    _validate_split_member,
)
from .replay import _checksum, _json, _verified_sources
from .revenue_inputs import RevenueSchedule
from .scenario import (
    _MAX_LEDGER_YEARS,
    PRICE_FIELDS,
    FinancialAssumptions,
    PlantSpec,
    Scenario,
)

_MEASURES = {"lcoe", "project-npv", "capacity-break-even"}
_BENCHMARK = {"label", "discount_rate", "discount_rate_basis"}
_DATA_ERRORS = (OSError, TypeError, ValueError, OverflowError)
ReadBytes = Callable[[Path], bytes]


@dataclass(frozen=True)
class _Review:
    path: Path
    dated: dict
    measures: list[str]
    markets: dict[str, _Market]
    assets: dict
    benchmark: dict | None
    read: ReadBytes

    def text(self, path: Path) -> str:
        return self.read(path).decode("utf-8")


def _load_review(path: Path, read: ReadBytes) -> _Review:
    raw = _document(
        load_json_without_duplicates(read(path)),
        path,
        "lconrg.review",
        {"dated", "measures", "markets", "assets"},
        {"benchmark"},
    )
    measures = raw["measures"]
    if (
        not isinstance(measures, list)
        or not measures
        or any(not isinstance(item, str) or item not in _MEASURES for item in measures)
        or len(set(measures)) != len(measures)
    ):
        raise ValueError("measures must list distinct supported measure IDs.")
    dated = _section(raw["dated"], "dated", _DATED_FIELDS, set())
    _validate_dates(dated)
    assets = raw["assets"]
    if not isinstance(assets, dict) or not assets:
        raise ValueError("assets must declare at least one independent asset.")
    benchmark = _benchmark(raw["benchmark"]) if "benchmark" in raw else None
    return _Review(
        path,
        dated,
        measures,
        _market_definitions(raw["markets"], path, _text_reader(read)),
        assets,
        benchmark,
        read,
    )


def _text_reader(read: ReadBytes) -> Callable[[Path], str]:
    def text(path: Path) -> str:
        return read(path).decode("utf-8")

    return text


def _validate_dates(dated: dict) -> None:
    actuals = _section(
        dated["inflation_actuals"],
        "dated.inflation_actuals",
        {"source", "vintage", "months"},
        set(),
    )
    forecast = dated["inflation_forecast"]
    if not isinstance(forecast, dict):
        _check_forecast(forecast)
    elif not forecast:
        raise ValueError("dated.inflation_forecast must be pinned.")
    else:
        for year, rate in forecast.items():
            if len(year) != 4 or not year.isascii() or not year.isdecimal():
                raise ValueError(
                    "dated.inflation_forecast keys must be four-digit years."
                )
            _check_forecast(rate)
    valuation = exact_date(dated["valuation_date"], "valuation_date")
    timeline = build_timeline(dated, valuation.year)
    inflation_levels(
        {date_month(timeline.valuation), timeline.reporting_month},
        actuals=actuals,
        forecast=forecast,
    )


def _check_forecast(rate: object) -> None:
    if _finite(rate, "CPI forecast rate") <= -1:
        raise ValueError("CPI forecast rate must be greater than -100%.")


def _benchmark(raw: object) -> dict:
    benchmark = _section(raw, "benchmark", _BENCHMARK, set())
    if _identifier(benchmark["label"], "benchmark label") == "plant":
        raise ValueError("Benchmark label 'plant' is reserved for plant defaults.")
    if benchmark["discount_rate_basis"] not in ("real", "nominal"):
        raise ValueError("Benchmark discount_rate_basis must be real or nominal.")
    if _finite(benchmark["discount_rate"], "Benchmark hurdle") <= -1:
        raise ValueError("Benchmark hurdle must be greater than -100%.")
    return benchmark


@dataclass(frozen=True)
class _Asset:
    source: Path
    curves: list[str]
    variants: dict[str, dict]
    capacity_target: str | None


def _asset(review: _Review, name: str, raw: object) -> _Asset:
    _identifier(name, "asset ID")
    data = _section(
        raw,
        f"assets.{name}",
        {"case_file", "required_curves"},
        {"variants", "capacity_target"},
    )
    curves = data["required_curves"]
    if (
        not isinstance(curves, list)
        or any(
            not isinstance(field, str) or field not in PRICE_FIELDS for field in curves
        )
        or len(set(curves)) != len(curves)
    ):
        raise ValueError(
            f"Asset {name!r}: required_curves must list distinct market fields."
        )
    variants = _section_variants(data.get("variants", {}))
    source = _reference(data["case_file"], review.path, f"assets.{name}.case_file")
    target = (
        _identifier(data["capacity_target"], "capacity_target")
        if "capacity_target" in data
        else None
    )
    return _Asset(Path(normpath(source)), curves, variants, target)


def _section_variants(raw: object) -> dict[str, dict]:
    if not isinstance(raw, dict):
        raise ValueError("variants must be an object.")
    variants: dict[str, dict] = {"base": {}}
    for name, patch in raw.items():
        _identifier(name, "variant ID")
        if name == "base":
            raise ValueError("Variant ID 'base' is reserved.")
        variants[name] = _section(
            patch,
            f"variants.{name}",
            set(),
            {"plant", "scenario", "first_operating_date"},
        )
        if not variants[name]:
            raise ValueError(f"Variant {name!r} must declare an override.")
    return variants


def _split(review: _Review, asset: _Asset, *, receipts: bool) -> _SplitCase:
    split = _compose_split(
        asset.source,
        load_json_without_duplicates(review.read(asset.source)),
        review.text,
        review_dates=(review.path, review.dated),
        include_receipts=receipts,
    )
    if split.markets:
        raise ValueError(
            f"{split.origins['scenario']}: use review market bindings in place "
            "of the scenario's single-file market selection."
        )
    return split


def _member(
    review: _Review, split: _SplitCase, patch: dict, benchmark: dict | None
) -> tuple[dict, list[dict]]:
    member = deepcopy(split.member)
    edits: list[dict] = []
    for name, allowed in (
        ("plant", _data_fields(PlantSpec)),
        ("scenario", _data_fields(Scenario)),
    ):
        values = _section(patch.get(name, {}), f"variant.{name}", set(), allowed)
        member[name] = _fields(member[name], values, name, review.path, edits)
    financial = member["financial"]
    if "first_operating_date" in patch:
        financial["dated"] = _fields(
            financial["dated"],
            {"first_operating_date": patch["first_operating_date"]},
            "financial.dated",
            review.path,
            edits,
        )
    if patch and not edits:
        raise ValueError("A named variant must supply at least one override field.")
    _validate_split_member(member, {}, split, edits)
    if (
        financial.get("use_common_discount_rate")
        or {"discount_rate", "discount_rate_basis"} & member.get("dcf", {}).keys()
    ):
        raise ValueError(
            "Review defaults use plant hurdles. Put any common hurdle in benchmark."
        )
    if benchmark is not None:
        financial.update(
            use_common_discount_rate=True,
            discount_rate=benchmark["discount_rate"],
            discount_rate_basis=benchmark["discount_rate_basis"],
        )
    return member, edits


@dataclass(frozen=True)
class _PlannedCase:
    case: Case
    pricing: ResolvedPricing
    ledger: pd.DataFrame
    curves: dict
    changed: set[str]


def _plan_case(
    review: _Review,
    asset: _Asset,
    member: dict,
    market: _Market,
) -> _PlannedCase:
    scenarios = member["scenario"]
    declared = set(scenarios) | set(asset.curves)
    if (
        member["plant"].get("fuel_carbon_intensity_t_per_mwh", 0) > 0
        and "fuel_price_gbp_per_mwh" not in declared
    ):
        raise ValueError(
            "A plant with fuel carbon intensity requires a fuel price. "
            "Declare a required fuel curve or an explicit inline fuel price."
        )
    if conflict := set(asset.curves) & scenarios.keys():
        raise ValueError(
            f"Market inputs also declared inline: {', '.join(sorted(conflict))}."
        )
    case = _parse_sections(
        {key: member[key] for key in ("plant", "scenario", "financial")}, None
    )
    scenario, financial, curves, changed = _apply_curves(
        review, asset, market, case, member["financial"]
    )
    case = Case(case.plant, scenario, financial)
    pricing = resolve_pricing(case.plant, financial, scenario=scenario)
    ledger = _resolve_annual_ledger(case.plant, scenario, pricing)
    if pricing.timeline is None:
        raise ValueError("Review inputs require a dated timeline.")
    _normalize_dated_costs(ledger.copy(), pricing.active(ledger), pricing.timeline)
    return _PlannedCase(case, pricing, ledger, curves, changed)


def _apply_curves(
    review: _Review, asset: _Asset, market: _Market, case: Case, financial_raw: dict
) -> tuple[Scenario, FinancialAssumptions, dict, set[str]]:
    plant, scenario, financial = case.plant, case.scenario, case.financial
    initial = resolve_pricing(plant, financial, scenario=scenario)
    inputs = _validate_plant_and_finance(plant, initial.financial)
    years = range(inputs.start_year, inputs.start_year + inputs.lifetime)
    # Validate the ledger span before constructing any year-indexed inputs.
    if len(years) > _MAX_LEDGER_YEARS:
        raise ValueError("Plant lifetime exceeds the maximum ledger span.")
    _, quantities, _ = _operating_quantities(
        plant, scenario, inputs, pd.RangeIndex(years.start, years.stop)
    )
    curves, changed = {}, set()
    for field in asset.curves:
        if (curve := market.curves.get(field)) is None:
            raise ValueError(f"Missing required market curve {field!r}.")
        if not quantities[field].ne(0).any():
            continue
        profile = curve.window(field, years)
        _validate_shared_market(profile, financial_raw)
        scenario, financial = profile.apply(scenario, financial)
        curves[field] = {**curve.record(), "prices": profile.prices[field]}
        if market.parent is not None:
            parent = review.markets[market.parent].curves[field]
            prior = parent.window(field, years)
            active = quantities[field].ne(0)
            if (prior.price_basis, prior.price_base_year, prior.price_base_date) != (
                profile.price_basis,
                profile.price_base_year,
                profile.price_base_date,
            ) or any(
                prior.prices[field][year] != profile.prices[field][year]
                for year in active[active].index
            ):
                changed.add(field)
    return scenario, financial, curves, changed


def _receipt_streams(
    review: _Review, split: _SplitCase, planned: _PlannedCase
) -> dict[str, _ReceiptStream]:
    member = split.member
    if "annual_receipts" not in member:
        raise ValueError("This measure requires named project receipts.")
    case = planned.case
    dcf = member["dcf"]
    # Receipts use the declared cash basis. No DCF discounting or quote is run.
    project = DCFProject(
        currency=dcf["currency"],
        base_year=case.financial.base_year,
        discount_rate=0,
        cash_flow_basis=dcf["cash_flow_basis"],
    )
    block = member["annual_receipts"]
    schedules = _load_revenue_inputs(member, split.path.parent, {}, review.read, block)
    _check_split_revenue_sources(schedules, split, split.path.parent)
    configured = block["streams"]
    if missing := configured.keys() - {schedule.stream for schedule in schedules}:
        raise ValueError(f"Missing receipt schedules for {', '.join(sorted(missing))}.")
    shared = _resolve_shared_inputs(member, member["plant"], member["financial"])
    start = case.plant.start_year
    end = start + case.plant.lifetime_years
    years = set(range(start, end))
    selected = tuple(
        _receipt_window(schedule, configured[schedule.stream]["kind"], years)
        for schedule in schedules
    )
    return _streams(
        block,
        project,
        shared.dcf_real_price_base_year,
        planned.ledger["generation_mwh"].loc[start : end - 1],
        plant_mw=case.plant.capacity_mw,
        operating_years=years,
        schedules=selected,
        inflation_rate=None,
        timeline=planned.pricing.timeline,
    )


def _receipt_window(
    schedule: RevenueSchedule, kind: str, years: set[int]
) -> RevenueSchedule:
    # Capacity is bound to explicit payment terms, which can extend
    # beyond the plant's operating window.
    if kind == "capacity" or not isinstance(schedule.values, Mapping):
        return schedule
    if missing := sorted(years - schedule.values.keys()):
        raise ValueError(f"Receipt {schedule.stream!r} is missing years {missing}.")
    return replace(
        schedule,
        values={
            year: value for year, value in schedule.values.items() if year in years
        },
    )


def _hurdle_record(
    review: _Review, benchmark: dict | None, plant: dict, origins: dict[str, str]
) -> dict:
    inputs = plant if benchmark is None else benchmark
    rate = _finite(inputs["discount_rate"], "Discount rate")
    basis = inputs["discount_rate_basis"]
    if rate <= -1 or basis not in ("real", "nominal"):
        raise ValueError("Supply a hurdle above -100% and its real or nominal basis.")
    return {
        "discount_rate": rate,
        "discount_rate_basis": basis,
        "source": origins["plant.discount_rate"]
        if benchmark is None
        else str(review.path),
        "basis_source": origins["plant.discount_rate_basis"]
        if benchmark is None
        else str(review.path),
    }


def _case_record(planned: _PlannedCase) -> dict:
    pricing = planned.pricing
    return {
        "curves": planned.curves,
        "resolved": {
            "plant": asdict(planned.case.plant),
            "scenario": asdict(planned.case.scenario),
            "financial": asdict(pricing.financial),
            "cost_bases": {
                name: asdict(basis) for name, basis in pricing.costs.items()
            },
        },
    }


def _status(
    measure: str,
    market: _Market,
    planned: _PlannedCase,
    asset: _Asset,
    receipts: _SplitCase | str | None,
    review: _Review,
) -> dict:
    if measure == "lcoe" and not planned.ledger["generation_mwh"].ne(0).any():
        return {
            "status": "error",
            "reason": "LCOE requires positive lifetime generation.",
        }
    changed = planned.changed.copy()
    if measure != "lcoe":
        if not isinstance(receipts, _SplitCase):
            return {"status": "error", "reason": receipts or "Missing receipt inputs."}
        try:
            streams = _receipt_streams(review, receipts, planned)
            if measure == "capacity-break-even":
                _contract(streams, asset.capacity_target)
        except _DATA_ERRORS as exc:
            return {"status": "error", "reason": str(exc)}
        # Net market profit is supplied externally. The DCF excludes the
        # separate fuel and emissions costs already included in that receipt.
        if "market_profit" in streams:
            changed.difference_update(
                {"fuel_price_gbp_per_mwh", "carbon_price_gbp_per_tonne"}
            )
    if market.parent is not None and not changed:
        return {
            "status": "skipped",
            "reason": (
                "No changed market curve is used by this measure "
                f"relative to {market.parent!r}."
            ),
        }
    if measure != "lcoe":
        return {
            "status": "unsupported",
            "reason": "This dated measure is unsupported by the review preview.",
        }
    return {"status": "planned", "reason": None}


def _asset_splits(
    review: _Review, asset: _Asset
) -> tuple[_SplitCase | str, _SplitCase | str | None]:
    try:
        base = _split(review, asset, receipts=False)
    except _DATA_ERRORS as exc:
        return str(exc), None
    if review.measures == ["lcoe"]:
        return base, None
    try:
        return base, _split(review, asset, receipts=True)
    except _DATA_ERRORS as exc:
        return base, str(exc)


def _run_rows(review: _Review, name: str, asset: _Asset) -> list[dict]:
    base, receipts = _asset_splits(review, asset)
    rows = []
    benchmarks = [None, review.benchmark] if review.benchmark is not None else [None]
    for variant, patch in asset.variants.items():
        for market_name, market in review.markets.items():
            for benchmark in benchmarks:
                label = benchmark["label"] if benchmark is not None else "plant"
                context = (name, variant, market_name, label)
                rows.extend(
                    _measure_rows(
                        review, asset, base, receipts, context, patch, market, benchmark
                    )
                )
    return rows


def _measure_rows(
    review: _Review,
    asset: _Asset,
    base: _SplitCase | str,
    receipts: _SplitCase | str | None,
    context: tuple[str, str, str, str],
    patch: dict,
    market: _Market,
    benchmark: dict | None,
) -> list[dict]:
    asset_name, variant, market_name, label = context
    planned = None
    record: dict = {"hurdle": None}
    reason = base if isinstance(base, str) else None
    if isinstance(base, _SplitCase):
        try:
            member, edits = _member(review, base, patch, benchmark)
            origins = {
                field: normpath(source) for field, source in base.origins.items()
            }
            origins.update({edit["field"]: edit["source"] for edit in edits})
            record = {
                "hurdle": _hurdle_record(review, benchmark, member["plant"], origins),
                "field_origins": origins,
                "overrides": edits,
            }
            planned = _plan_case(review, asset, member, market)
            record.update(_case_record(planned))
            origins.update(
                {
                    f"scenario.{field}": curve["file"]
                    for field, curve in planned.curves.items()
                }
            )
        except _DATA_ERRORS as exc:
            reason = str(exc)
    common = {
        "asset": asset_name,
        "variant": variant,
        "market": market_name,
        "hurdle_label": label,
        "case_file": str(asset.source),
        **record,
    }
    rows = []
    for measure in review.measures:
        status = (
            _status(measure, market, planned, asset, receipts, review)
            if planned is not None
            else {"status": "error", "reason": reason}
        )
        row = {
            "id": "/".join(quote(key, safe="") for key in (*context, measure)),
            "measure": measure,
            **common,
            **status,
        }
        if measure != "lcoe" and isinstance(receipts, _SplitCase):
            row["receipts"] = {
                "definitions": receipts.member.get("annual_receipts"),
                "sources": {
                    key: normpath(receipts.path.parent / source)
                    for key, source in receipts.revenue_bindings.items()
                },
                "field_origins": {
                    key: normpath(value)
                    for key, value in receipts.origins.items()
                    if key.startswith("annual_receipts.")
                },
                "dcf": receipts.member.get("dcf"),
                "shared_annual_costs": receipts.member.get("shared_annual_costs"),
                "capacity_target": asset.capacity_target,
            }
        rows.append(row)
    return rows


def _plan(path: Path, read: ReadBytes) -> dict:
    review = _load_review(path, read)
    return {
        "format": "lconrg.review-plan",
        "schema_version": 1,
        "review_file": str(path),
        "dated": review.dated,
        "measures": review.measures,
        "benchmark": review.benchmark,
        "markets": {
            name: {
                "inherits": market.parent,
                "files": market.files,
                "curves": {
                    field: curve.record() for field, curve in market.curves.items()
                },
            }
            for name, market in review.markets.items()
        },
        "runs": [
            row
            for name, raw in review.assets.items()
            for row in _run_rows(review, name, _asset(review, name, raw))
        ],
    }


def _missing(name: str) -> FileNotFoundError:
    return FileNotFoundError(f"Input file is missing: {name}")


class _UncapturableSource(RuntimeError):
    """A source failure that prevents creating a verifiable snapshot."""


def capture_review(path: str | Path) -> dict:
    """Capture the review plan and exact UTF-8 input files for offline replay.

    Source names and diagnostics are relative to the review file directory
    except where the inputs explicitly declare absolute paths.
    """
    source = Path(path)
    sources: dict[str, dict[str, str] | None] = {}

    def read(location: Path) -> bytes:
        name = normpath(location)
        if name not in sources:
            try:
                data = (source.parent / name).read_bytes()
            except FileNotFoundError:
                sources[name] = None
            except OSError:
                raise _UncapturableSource(
                    f"Cannot read review input {name!r}."
                ) from None
            else:
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    raise _UncapturableSource(
                        f"Review input {name!r} must be UTF-8."
                    ) from None
                sources[name] = {"text": text, "sha256": _checksum(data)}
        record = sources[name]
        if record is None:
            raise _missing(name)
        return record["text"].encode("utf-8")

    try:
        plan = _plan(Path(source.name), read)
    except _UncapturableSource as exc:
        raise ValueError(str(exc)) from None
    plan["source_hashes"] = {
        name: record["sha256"] if record else None for name, record in sources.items()
    }
    payload = {
        "format": "lconrg.review-snapshot",
        "schema_version": 1,
        "plan": plan,
        "sources": sources,
    }
    return {**json.loads(_json(payload)), "sha256": _digest(payload)}


def _digest(payload: dict) -> str:
    return _checksum(_json(payload).encode("ascii"))


def preview_review(path: str | Path) -> dict:
    """Preview one review from files, without valuing the planned measures."""
    return capture_review(path)["plan"]


def replay_review(path: str | Path) -> dict:
    """Verify a review snapshot and recompute its plan from embedded inputs."""
    document = _document(
        load_json_without_duplicates(Path(path).read_bytes()),
        Path(Path(path).name),
        "lconrg.review-snapshot",
        {"plan", "sources", "sha256"},
        set(),
    )
    payload = {key: value for key, value in document.items() if key != "sha256"}
    if document["sha256"] != _digest(payload):
        raise ValueError("Review snapshot checksum mismatch.")
    recorded = document["sources"]
    plan = document["plan"]
    if (
        not isinstance(recorded, dict)
        or not isinstance(plan, dict)
        or not isinstance(plan.get("review_file"), str)
    ):
        raise ValueError("Invalid review snapshot.")
    sources = _verified_sources(
        {key: value for key, value in recorded.items() if value is not None}
    )
    consumed: set[str] = set()

    def read(location: Path) -> bytes:
        name = normpath(location)
        consumed.add(name)
        if name in recorded and recorded[name] is None:
            raise _missing(name)
        if name not in sources:
            raise ValueError(f"Review snapshot lacks input {name!r}.")
        return sources[name]

    resolved = _plan(Path(plan["review_file"]), read)
    resolved["source_hashes"] = {
        name: _checksum(sources[name]) if name in sources else None for name in consumed
    }
    if consumed != recorded.keys() or _json(resolved) != _json(plan):
        raise ValueError("Review snapshot does not reproduce the recorded plan.")
    return plan
