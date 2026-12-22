"""Weighted risk reporting for a financed conditional simulation."""

import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from itertools import accumulate
from math import isfinite, sqrt
from typing import TypeAlias

from .debt_workout import WorkoutPeriodResult
from .financing_stress import FinancingStressResult
from .simulation import (
    _ALGORITHM,
    SimulationDraw,
    SimulationFailure,
    SimulationResult,
    _derive_seed,
    _financing_hash,
    _hash,
    _risk_algorithm,
)

RiskNumber: TypeAlias = int | float | Decimal | Fraction
_Values: TypeAlias = list[tuple[Fraction, Fraction]]
_Groups: TypeAlias = dict[str, _Values]
_ZERO = Fraction()
_ONE = Fraction(1)


@dataclass(frozen=True, slots=True)
class RiskPercentile:
    """Weighted inverse-CDF value and its strict exceedance among measured draws."""

    percentile: Fraction
    value: Fraction
    calculated_only_strict_exceedance: Fraction


@dataclass(frozen=True, slots=True)
class RiskDiagnostics:
    """Sampling diagnostics for the measured weighted draws."""

    calculated_draw_count: int
    calculated_weight_effective_count: Fraction | None
    monte_carlo_mean_variance: Fraction | None


@dataclass(frozen=True, slots=True)
class RiskDriverAttribution:
    """Calculated-only variance decomposition and within-path driver associations."""

    between_market_path_variance: Fraction
    within_market_path_variance: Fraction
    within_path_driver_correlations: tuple[tuple[str, float | None], ...]


@dataclass(frozen=True, slots=True)
class RiskDistribution:
    """Distribution of a measure with explicit probability mass and basis."""

    name: str
    unit: str
    calculated_weight: Fraction
    failed_weight: Fraction
    undefined_weight: Fraction
    calculated_only_mean: Fraction | None
    calculated_only_percentiles: tuple[RiskPercentile, ...]
    diagnostics: RiskDiagnostics
    calculated_only_driver_attribution: RiskDriverAttribution | None


@dataclass(frozen=True, slots=True)
class RiskEventDate:
    """Observed first events on a close and cumulative unconditional bounds."""

    on: date
    observed_first_event_weight: Fraction
    unconditional_probability_bounds_by_date: tuple[Fraction, Fraction]


@dataclass(frozen=True, slots=True)
class RiskEvent:
    """A binary financing event, including bounds for any unknown draws."""

    observed_event_weight: Fraction
    calculated_weight: Fraction
    failed_weight: Fraction
    unconditional_probability_bounds: tuple[Fraction, Fraction]
    calculated_only_probability: Fraction | None
    timing: tuple[RiskEventDate, ...]
    diagnostics: RiskDiagnostics


@dataclass(frozen=True, slots=True)
class RiskDraw:
    """Per-draw audit including unweighted stresses and computational failures."""

    path_id: str
    draw_index: int
    path_weight: Decimal | None
    weight: Fraction | None
    failure: SimulationFailure | None
    project_return: Fraction | None
    lender_loss_minor: int | None
    peak_liquidity_deficit_minor: int | None
    peak_liquidity_deficit_on: date | None
    first_breach_on: date | None
    default_on: date | None
    drivers: tuple[tuple[str, Fraction], ...]


@dataclass(frozen=True, slots=True)
class SimulationRiskReport:
    """Calculated-only estimates, unconditional event bounds and draw audit."""

    simulation_manifest: str
    currency: str | None
    calculated_weight: Fraction
    failed_weight: Fraction
    max_missing_weight: Fraction
    draws: tuple[RiskDraw, ...]
    project_return: RiskDistribution
    lender_loss: RiskDistribution
    peak_liquidity_deficit: RiskDistribution
    covenant_breach: RiskEvent
    economic_default: RiskEvent
    lender_loss_tail_probability: Fraction
    calculated_only_lender_loss_expected_shortfall: Fraction | None


def _number(value: RiskNumber) -> Fraction:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, Decimal, Fraction)
    ):
        raise ValueError("Supply a finite numeric risk value.")
    if (isinstance(value, float) and not isfinite(value)) or (
        isinstance(value, Decimal) and not value.is_finite()
    ):
        raise ValueError("Supply a finite numeric risk value.")
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


def _label(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply a nonempty risk measure name, unit or driver name.")
    return value


@dataclass(frozen=True, slots=True)
class _Design:
    monte_carlo: bool
    draw_count: int
    paths: dict[str, tuple[Fraction | None, int]]
    risk_algorithm: str
    financing: str


def _design(result: SimulationResult) -> _Design:
    if not isinstance(result, SimulationResult):
        raise ValueError("Supply a financed SimulationResult.")
    try:
        metadata = json.loads(result.manifest)
        method = metadata["method"]
        checksum = metadata.pop("checksum")
        if (
            method in ("monte-carlo", "latin-hypercube")
            and metadata["algorithm"] == _ALGORITHM
            and checksum == _hash(metadata)
        ):
            paths = {
                path: (
                    Fraction(item["weight"]) if item["weight"] is not None else None,
                    _derive_seed(metadata["seed"], "path", path),
                )
                for path, item in metadata["paths"].items()
            }
            return _Design(
                method == "monte-carlo",
                metadata["draws_per_path"],
                paths,
                _risk_algorithm(method),
                metadata["financing"],
            )
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    raise ValueError("Supply the original valid financed simulation manifest.")


def _path_weight(draw: SimulationDraw) -> Fraction | None:
    weight = draw.weight
    original = draw.path_weight
    if original is None:
        if weight is not None:
            raise ValueError("Unweighted stresses must have no draw weight.")
        return None
    if (
        not isinstance(original, Decimal)
        or not original.is_finite()
        or not 0 <= original <= 1
        or not isinstance(weight, Fraction)
        or not 0 <= weight <= Fraction(original)
    ):
        raise ValueError("Supply original path and exact draw probability weights.")
    return Fraction(original)


def _validate_draw(draw: SimulationDraw, design: _Design) -> None:
    if not isinstance(draw, SimulationDraw) or (
        not isinstance(draw.path_id, str)
        or draw.path_id not in design.paths
        or type(draw.draw_index) is not int
        or not 0 <= draw.draw_index < design.draw_count
    ):
        raise ValueError("Supply financed draws with valid path IDs and draw indices.")
    original, path_seed = design.paths[draw.path_id]
    if _path_weight(draw) != original:
        raise ValueError(
            "Draws must match the original market weights in the manifest."
        )
    seed = _derive_seed(path_seed, "draw", draw.draw_index)
    if draw.path_seed != path_seed or draw.draw_seed != seed:
        raise ValueError(
            "A draw's seeds do not match the original simulation manifest."
        )
    if draw.failure is None:
        if not isinstance(draw.financing, FinancingStressResult):
            raise ValueError("Each calculated draw requires a financing ledger.")
    elif not isinstance(draw.failure, SimulationFailure) or draw.financing is not None:
        raise ValueError("A failed draw must carry a failure and no financing ledger.")
    risk = draw.risk
    if risk is None:
        if draw.failure is None or draw.failure.stage != "asset-risk":
            raise ValueError(
                "The draw is missing its calculated conditional asset risk."
            )
    elif (
        risk.path_id != draw.path_id
        or risk.path_weight != draw.path_weight
        or risk.seed != seed
        or risk.algorithm != design.risk_algorithm
    ):
        raise ValueError("A draw's asset risk does not match the simulation manifest.")


def _validate_draws(draws: tuple[SimulationDraw, ...], design: _Design) -> bool:
    identities: set[tuple[str, int]] = set()
    counts: dict[str, int] = defaultdict(int)
    totals: dict[str, Fraction] = defaultdict(Fraction)
    original_design = design.monte_carlo
    for draw in draws:
        _validate_draw(draw, design)
        identity = (draw.path_id, draw.draw_index)
        if identity in identities:
            raise ValueError("Duplicate simulation draw identity.")
        identities.add(identity)
        counts[draw.path_id] += 1
        if draw.weight is not None:
            totals[draw.path_id] += draw.weight
            original, _ = design.paths[draw.path_id]
            if original is not None and draw.weight * design.draw_count != original:
                original_design = False
    if (
        counts.keys() != design.paths.keys()
        or any(
            totals[path] != weight
            for path, (weight, _) in design.paths.items()
            if weight is not None
        )
        or sum(totals.values(), _ZERO) != _ONE
    ):
        raise ValueError(
            "Draws must preserve original path weights and total mass of one."
        )
    return original_design


def _closing_deficit(row: WorkoutPeriodResult) -> int:
    debt = row.facilities[0]
    return (
        max(0, -row.cash.closing_minor)
        + sum(reserve.shortfall_minor for reserve in row.reserves)
        + debt.closing_principal_due_minor
        + debt.closing_interest_due_minor
    )


def _audit(
    draw: SimulationDraw,
    project_return: Callable[[SimulationDraw], RiskNumber | None],
    drivers: tuple[tuple[str, Callable[[SimulationDraw], RiskNumber]], ...],
) -> RiskDraw:
    financing = draw.financing
    if financing is None:
        return RiskDraw(
            draw.path_id,
            draw.draw_index,
            draw.path_weight,
            draw.weight,
            draw.failure,
            None,
            None,
            None,
            None,
            None,
            None,
            (),
        )
    workouts = tuple(period.workout for period in financing.periods)
    if not workouts:
        raise ValueError("Each financing ledger requires at least one close.")
    final = workouts[-1].facilities[0]
    loss = (
        final.closing_principal_minor
        + final.closing_interest_due_minor
        + sum(
            row.facilities[0].principal_written_down_minor
            + row.facilities[0].interest_written_down_minor
            for row in workouts
        )
    )
    peak = max(workouts, key=_closing_deficit)
    deficit = _closing_deficit(peak)
    outcome = project_return(draw)
    return RiskDraw(
        draw.path_id,
        draw.draw_index,
        draw.path_weight,
        draw.weight,
        None,
        _number(outcome) if outcome is not None else None,
        loss,
        deficit,
        peak.end if deficit > 0 else None,
        next((row.end for row in workouts if row.covenant_breach), None),
        financing.default_on,
        tuple((key, _number(extract(draw))) for key, extract in drivers),
    )


def _mass(values: _Values) -> Fraction:
    return sum((weight for _, weight in values), _ZERO)


def _mean(values: _Values, mass: Fraction) -> Fraction:
    return sum((value * weight for value, weight in values), _ZERO) / mass


def _squared_deviations(values: _Values, mean: Fraction) -> Fraction:
    return sum((weight * (value - mean) ** 2 for value, weight in values), _ZERO)


def _diagnostics(
    groups: _Groups, values: _Values, mass: Fraction, monte_carlo: bool
) -> RiskDiagnostics:
    effective = (
        mass**2 / sum((weight**2 for _, weight in values), _ZERO) if mass else None
    )
    variance = None
    if (
        monte_carlo
        and mass == 1
        and all(
            len(group) >= 2 and all(weight == group[0][1] for _, weight in group)
            for group in groups.values()
        )
    ):
        variance = _ZERO
        for group in groups.values():
            path_mass = _mass(group)
            variance += (
                path_mass
                * _squared_deviations(group, _mean(group, path_mass))
                / (len(group) - 1)
            )
    return RiskDiagnostics(len(values), effective, variance)


def _groups(
    draws: tuple[RiskDraw, ...], extract: Callable[[RiskDraw], RiskNumber | None]
) -> tuple[_Groups, dict[str, list[RiskDraw]]]:
    groups: _Groups = defaultdict(list)
    rows: dict[str, list[RiskDraw]] = defaultdict(list)
    for draw in draws:
        if draw.failure is not None or not draw.weight:
            continue
        value = extract(draw)
        if value is not None:
            groups[draw.path_id].append((_number(value), draw.weight))
            rows[draw.path_id].append(draw)
    return groups, rows


def _attribution(
    groups: _Groups,
    rows: dict[str, list[RiskDraw]],
    mass: Fraction,
    mean: Fraction,
    driver_names: tuple[str, ...],
) -> RiskDriverAttribution:
    between = _ZERO
    within = _ZERO
    covariances = [_ZERO] * len(driver_names)
    driver_variances = [_ZERO] * len(driver_names)
    for path, values in groups.items():
        path_mass = _mass(values)
        path_mean = _mean(values, path_mass)
        between += path_mass * (path_mean - mean) ** 2
        within += _squared_deviations(values, path_mean)
        for index in range(len(driver_names)):
            scores = [
                (row.drivers[index][1], weight)
                for row, (_, weight) in zip(rows[path], values, strict=True)
            ]
            score_mean = _mean(scores, path_mass)
            driver_variances[index] += _squared_deviations(scores, score_mean)
            covariances[index] += sum(
                (
                    weight * (value - path_mean) * (score - score_mean)
                    for (value, weight), (score, _) in zip(values, scores, strict=True)
                ),
                _ZERO,
            )
    correlations = []
    for name, covariance, variance in zip(
        driver_names, covariances, driver_variances, strict=True
    ):
        correlation = None
        if within and variance:
            magnitude = sqrt(covariance**2 / (within * variance))
            correlation = -magnitude if covariance < 0 else magnitude
        correlations.append((name, correlation))
    return RiskDriverAttribution(between / mass, within / mass, tuple(correlations))


def _percentiles(
    ordered: _Values, mass: Fraction, levels: tuple[Fraction, ...]
) -> tuple[RiskPercentile, ...]:
    prefix = list(accumulate(weight for _, weight in ordered))
    values = [value for value, _ in ordered]
    results = []
    for level in levels:
        value = values[bisect_left(prefix, mass * level)]
        through_value = prefix[bisect_right(values, value) - 1]
        results.append(RiskPercentile(level, value, (mass - through_value) / mass))
    return tuple(results)


def _expected_shortfall(ordered: _Values, tail: Fraction) -> Fraction:
    remaining = tail
    loss = _ZERO
    for value, weight in reversed(ordered):
        used = min(weight, remaining)
        loss += value * used
        remaining -= used
        if not remaining:
            break
    return loss / tail


@dataclass(frozen=True, slots=True)
class _EstimateOptions:
    failed_weight: Fraction
    max_missing_weight: Fraction
    monte_carlo: bool
    percentiles: tuple[Fraction, ...]
    driver_names: tuple[str, ...]

    def allowed(self, mass: Fraction) -> bool:
        return mass > 0 and _ONE - mass <= self.max_missing_weight


def _distribution(
    name: str,
    unit: str,
    draws: tuple[RiskDraw, ...],
    extract: Callable[[RiskDraw], RiskNumber | None],
    options: _EstimateOptions,
    tail_probability: Fraction | None = None,
) -> tuple[RiskDistribution, Fraction | None]:
    groups, rows = _groups(draws, extract)
    values = [item for group in groups.values() for item in group]
    mass = _mass(values)
    diagnostics = _diagnostics(groups, values, mass, options.monte_carlo)
    mean = None
    percentiles: tuple[RiskPercentile, ...] = ()
    attribution = None
    shortfall = None
    if options.allowed(mass):
        ordered = sorted(values)
        mean = _mean(values, mass)
        percentiles = _percentiles(ordered, mass, options.percentiles)
        attribution = _attribution(groups, rows, mass, mean, options.driver_names)
        if tail_probability is not None:
            shortfall = _expected_shortfall(ordered, mass * tail_probability)
    return (
        RiskDistribution(
            name,
            unit,
            mass,
            options.failed_weight,
            _ONE - options.failed_weight - mass,
            mean,
            percentiles,
            diagnostics,
            attribution,
        ),
        shortfall,
    )


def _event(
    draws: tuple[RiskDraw, ...],
    extract: Callable[[RiskDraw], date | None],
    options: _EstimateOptions,
) -> RiskEvent:
    groups, _ = _groups(draws, lambda draw: int(extract(draw) is not None))
    values = [item for group in groups.values() for item in group]
    mass = _mass(values)
    observed: dict[date, Fraction] = defaultdict(Fraction)
    for draw in draws:
        on = extract(draw)
        if draw.weight and draw.failure is None and on is not None:
            observed[on] += draw.weight
    cumulative = _ZERO
    timing = []
    for on, weight in sorted(observed.items()):
        cumulative += weight
        timing.append(
            RiskEventDate(on, weight, (cumulative, cumulative + options.failed_weight))
        )
    return RiskEvent(
        cumulative,
        mass,
        options.failed_weight,
        (cumulative, cumulative + options.failed_weight),
        cumulative / mass if options.allowed(mass) else None,
        tuple(timing),
        _diagnostics(groups, values, mass, options.monte_carlo),
    )


def summarize_simulation_risk(
    result: SimulationResult,
    *,
    project_return: Callable[[SimulationDraw], RiskNumber | None],
    return_name: str,
    return_unit: str,
    percentiles: Sequence[RiskNumber] = (
        Fraction(1, 20),
        Fraction(1, 2),
        Fraction(19, 20),
    ),
    lender_loss_tail_probability: RiskNumber = Fraction(1, 20),
    max_missing_weight: RiskNumber = 0,
    drivers: Mapping[str, Callable[[SimulationDraw], RiskNumber]] | None = None,
) -> SimulationRiskReport:
    """Report conditional distributions without filling failed or undefined outcomes.

    The return mapping runs on calculated draws, including stresses and economic
    defaults. Return None for an undefined measure. Driver mappings return finite
    scores on that same draw basis. Exceptions in either mapping abort the report.
    """
    design = _design(result)
    draws = tuple(result.draws)
    monte_carlo = _validate_draws(draws, design)
    if not callable(project_return):
        raise ValueError("Supply a callable project return mapping.")
    return_name, return_unit = _label(return_name), _label(return_unit)
    driver_items = tuple(
        sorted((_label(name), extract) for name, extract in (drivers or {}).items())
    )
    if any(not callable(extract) for _, extract in driver_items):
        raise ValueError("Supply callable risk driver mappings.")
    levels = tuple(sorted({_number(value) for value in percentiles}))
    tail = _number(lender_loss_tail_probability)
    tolerance = _number(max_missing_weight)
    if (
        any(not 0 <= level <= 1 for level in levels)
        or not 0 < tail <= 1
        or not 0 <= tolerance < 1
    ):
        raise ValueError(
            "Percentiles, tail size or missing-weight tolerance outside range."
        )

    financings = [draw.financing for draw in draws if draw.financing is not None]
    terms = financings[0].terms if financings else None
    if terms is not None and (
        _financing_hash(terms) != design.financing
        or any(ledger.terms != terms for ledger in financings)
    ):
        raise ValueError("Each ledger requires the original frozen financing terms.")
    currency = terms.account.currency if terms is not None else None
    audit = tuple(
        _audit(draw, project_return, driver_items)
        for draw in sorted(draws, key=lambda row: (row.path_id, row.draw_index))
    )
    failed = sum((draw.weight for draw in audit if draw.failure and draw.weight), _ZERO)
    options = _EstimateOptions(
        failed, tolerance, monte_carlo, levels, tuple(name for name, _ in driver_items)
    )
    cash_unit = f"{currency} minor units" if currency is not None else "minor units"
    returns, _ = _distribution(
        return_name, return_unit, audit, lambda row: row.project_return, options
    )
    losses, shortfall = _distribution(
        "lender loss",
        cash_unit,
        audit,
        lambda row: row.lender_loss_minor,
        options,
        tail,
    )
    liquidity, _ = _distribution(
        "peak liquidity deficit",
        cash_unit,
        audit,
        lambda row: row.peak_liquidity_deficit_minor,
        options,
    )
    return SimulationRiskReport(
        result.manifest,
        currency,
        _ONE - failed,
        failed,
        tolerance,
        audit,
        returns,
        losses,
        liquidity,
        _event(audit, lambda row: row.first_breach_on, options),
        _event(audit, lambda row: row.default_on, options),
        tail,
        shortfall,
    )
