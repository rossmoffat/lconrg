"""Replayable conditional draws of an existing financed project."""

import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction
from functools import partial
from hashlib import sha256
from platform import python_version
from statistics import NormalDist
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ._split_case import _identifier
from .asset_risk import (
    _ALGORITHM as _MC_ALGORITHM,
)
from .asset_risk import (
    AssetRiskModel,
    ConditionalAssetRisk,
    _check_path_calendar,
    _conditional_draw,
    _conditioning,
    _seed_check,
)
from .financing_stress import (
    FinancingCashPeriod,
    FinancingStressResult,
    FrozenFinancing,
    replay_financing,
)
from .market_paths import MarketObservation, MarketPath, MarketPathSet

SamplingMethod = Literal["monte-carlo", "latin-hypercube"]
_ALGORITHM = "lconrg.financed-simulation.v1"
_NORMAL_QUANTILE = NormalDist().inv_cdf


@dataclass(frozen=True, slots=True)
class SimulationCash:
    """Deterministic project cash and future fixings for one financed draw."""

    periods: Sequence[FinancingCashPeriod]
    rate_fixings_bps: Mapping[date, int] | None = None


@dataclass(frozen=True, slots=True)
class SimulationInputs:
    """Fixed inputs and deterministic, caller-owned cash and resource mappings.

    Change scenario_id when the mapping code or any of its external inputs changes.
    For multiple workers, mappings must be thread-safe and order-independent.
    """

    market: MarketPathSet
    model: AssetRiskModel
    terms: FrozenFinancing
    build_cash: Callable[[MarketPath, ConditionalAssetRisk], SimulationCash]
    scenario_id: str
    demand_series: str | None = None
    weather_series: Sequence[str] = ()
    weather_resource: Callable[[MarketObservation], float] | None = None


@dataclass(frozen=True, slots=True)
class SimulationFailure:
    """A failed draw's stage and exception class, without exception text."""

    stage: Literal["asset-risk", "project-cash", "financing"]
    exception_type: str


@dataclass(frozen=True, slots=True)
class _DrawSource:
    manifest_id: str
    path_id: str
    draw_index: int
    risk: ConditionalAssetRisk | None
    financing: FinancingStressResult | None
    failure: SimulationFailure | None


@dataclass(frozen=True, slots=True)
class SimulationDraw:
    """One indexed conditional draw with the original path and exact draw weights."""

    path_id: str
    draw_index: int
    path_seed: int
    draw_seed: int
    path_weight: Decimal | None
    weight: Fraction | None
    risk: ConditionalAssetRisk | None
    financing: FinancingStressResult | None
    failure: SimulationFailure | None
    _source: _DrawSource | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    @property
    def status(self) -> Literal["completed", "economic-default", "failed"]:
        """Separate successful economic-default calculations from errors."""
        if self.failure is not None:
            return "failed"
        if self.financing is not None and self.financing.default_on is not None:
            return "economic-default"
        return "completed"


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """All draws in stable path ID and draw index order, with JSON replay metadata."""

    manifest: str
    draws: tuple[SimulationDraw, ...]

    @property
    def failed_weight(self) -> Fraction:
        """Return exact uncomputed probability mass, excluding stresses."""
        return self._weight("failed")

    @property
    def economic_default_weight(self) -> Fraction:
        """Return observed default mass, a lower bound if weighted draws failed."""
        return self._weight("economic-default")

    def _weight(self, status: str) -> Fraction:
        _validate_result(self)
        return sum(
            (
                row.weight
                for row in self.draws
                if row.weight is not None and row.status == status
            ),
            start=Fraction(),
        )


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value: object) -> str:
    return sha256(_json(value).encode()).hexdigest()


def _manifest_id(manifest: str) -> str:
    return sha256(manifest.encode()).hexdigest()


def _derive_seed(parent: int, namespace: str, key: str | int) -> int:
    return int(_hash([_ALGORITHM, parent, namespace, key])[:32], 16)


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def _positive(value: int, label: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer.")


def _snapshot_path(path: MarketPath) -> MarketPath:
    return replace(
        path,
        observations=tuple(
            replace(row, values=MappingProxyType(dict(row.values)))
            for row in path.observations
        ),
    )


def _snapshot(inputs: SimulationInputs) -> SimulationInputs:
    if not isinstance(inputs, SimulationInputs):
        raise ValueError("Supply SimulationInputs.")
    weather = _conditioning(
        inputs.market,
        inputs.model,
        inputs.demand_series,
        inputs.weather_series,
        inputs.weather_resource,
    )
    if not isinstance(inputs.terms, FrozenFinancing) or not callable(inputs.build_cash):
        raise ValueError("Supply frozen financing and a deterministic cash mapping.")
    _identifier(inputs.scenario_id, "Simulation scenario ID")
    market = inputs.market
    weighted = tuple(map(_snapshot_path, market.weighted_paths))
    stresses = tuple(map(_snapshot_path, market.stresses))
    weights = [path.weight for path in weighted]
    if (
        not weighted
        or any(
            not isinstance(w, Decimal) or not w.is_finite() or not 0 <= w <= 1
            for w in weights
        )
        or any(p.weight is not None for p in stresses)
        or sum(Fraction(w) for w in weights if w is not None) != 1
    ):
        raise ValueError(
            "Weighted market paths must sum to one and stresses must be unweighted."
        )
    market = replace(
        market,
        series=MappingProxyType(dict(market.series)),
        source_hashes=MappingProxyType(dict(market.source_hashes)),
        weighted_paths=weighted,
        stresses=stresses,
    )
    seen = set()
    for path in (*weighted, *stresses):
        _identifier(path.path_id, "Market path ID")
        if path.path_id in seen:
            raise ValueError(f"Duplicate market path ID {path.path_id!r}.")
        seen.add(path.path_id)
        _check_path_calendar(market, path)
    return replace(inputs, market=market, weather_series=weather)


def _model_hash(model: AssetRiskModel) -> str:
    return _hash(
        [
            model.assumption_id,
            [
                (
                    factor.kind,
                    type(factor.distribution).__name__,
                    asdict(factor.distribution),
                )
                for factor in model.factors
            ],
            model.correlation,
            model.persistence,
            model.residual_scope,
            model._root,
        ]
    )


def _financing_hash(terms: FrozenFinancing) -> str:
    return sha256(terms.to_json().encode()).hexdigest()


def _risk_algorithm(method: SamplingMethod) -> str:
    return _MC_ALGORITHM if method == "monte-carlo" else f"{_ALGORITHM}.latin-hypercube"


@dataclass(frozen=True, slots=True)
class _Design:
    method: SamplingMethod
    draw_count: int
    paths: dict[str, tuple[Fraction | None, int]]
    financing: str
    manifest_id: str


def _result_design(manifest: str) -> _Design:
    try:
        metadata = json.loads(manifest)
        method = metadata["method"]
        checksum = metadata.pop("checksum")
        if (
            method not in ("monte-carlo", "latin-hypercube")
            or metadata["algorithm"] != _ALGORITHM
            or checksum != _hash(metadata)
            or manifest != _json(metadata | {"checksum": checksum})
        ):
            raise ValueError
        seed, count = metadata["seed"], metadata["draws_per_path"]
        _seed_check(seed)
        _positive(count, "Draws per path")
        _identifier(metadata["scenario_id"], "Simulation scenario ID")
        paths = {}
        for path_id, item in metadata["paths"].items():
            _identifier(path_id, "Market path ID")
            weight = Fraction(item["weight"]) if item["weight"] is not None else None
            path_seed = _derive_seed(seed, "path", path_id)
            if item["seed"] != path_seed or (
                weight is not None and not 0 <= weight <= 1
            ):
                raise ValueError
            paths[path_id] = weight, path_seed
        if sum(weight for weight, _ in paths.values() if weight is not None) != 1:
            raise ValueError
        return _Design(
            method, count, paths, metadata["financing"], _manifest_id(manifest)
        )
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            "Supply the original valid financed simulation manifest."
        ) from exc


def _validate_draw(draw: SimulationDraw, design: _Design) -> None:
    if not isinstance(draw, SimulationDraw) or (
        not isinstance(draw.path_id, str)
        or draw.path_id not in design.paths
        or type(draw.draw_index) is not int
        or not 0 <= draw.draw_index < design.draw_count
    ):
        raise ValueError("Supply financed draws with valid path IDs and draw indices.")
    source = draw._source
    if not isinstance(source, _DrawSource) or source.manifest_id != design.manifest_id:
        raise ValueError(
            "Draws must come from the original simulation manifest and scenario."
        )
    if (source.path_id, source.draw_index) != (draw.path_id, draw.draw_index):
        raise ValueError("A draw's identity does not match its original source.")
    original_weight, path_seed = design.paths[draw.path_id]
    if original_weight is None:
        if draw.path_weight is not None or draw.weight is not None:
            raise ValueError("Unweighted stresses must have no path or draw weight.")
    elif (
        not isinstance(draw.path_weight, Decimal)
        or not draw.path_weight.is_finite()
        or Fraction(draw.path_weight) != original_weight
        or not isinstance(draw.weight, Fraction)
        or draw.weight != original_weight / design.draw_count
    ):
        raise ValueError(
            "Use the original exact path and per-draw probability weights."
        )
    seed = _derive_seed(path_seed, "draw", draw.draw_index)
    if draw.path_seed != path_seed or draw.draw_seed != seed:
        raise ValueError(
            "A draw's seeds do not match the original simulation manifest."
        )
    _validate_outcome(draw, source, _risk_algorithm(design.method))


def _validate_outcome(
    draw: SimulationDraw, source: _DrawSource, algorithm: str
) -> None:
    if source.failure != draw.failure:
        raise ValueError("A draw's failure does not match its original outcome.")
    if source.risk is not draw.risk or source.financing is not draw.financing:
        raise ValueError("Use each draw's original asset risk and financing ledger.")
    if draw.failure is None:
        if not isinstance(draw.financing, FinancingStressResult):
            raise ValueError("Each calculated draw requires a financing ledger.")
    elif not isinstance(draw.failure, SimulationFailure) or draw.financing is not None:
        raise ValueError("A failed draw must carry a failure and no financing ledger.")
    risk = draw.risk
    if draw.failure is not None and draw.failure.stage == "asset-risk":
        if risk is not None:
            raise ValueError(
                "An asset-risk failure must have no calculated asset risk."
            )
    elif (
        not isinstance(risk, ConditionalAssetRisk)
        or risk.path_id != draw.path_id
        or risk.path_weight != draw.path_weight
        or risk.seed != draw.draw_seed
        or risk.algorithm != algorithm
    ):
        raise ValueError("A draw's asset risk does not match the simulation manifest.")


def _validate_result(result: SimulationResult) -> tuple[bool, FrozenFinancing | None]:
    if not isinstance(result, SimulationResult) or not isinstance(result.draws, tuple):
        raise ValueError("Supply a financed SimulationResult with a tuple of draws.")
    design = _result_design(result.manifest)
    identities: set[tuple[str, int]] = set()
    terms = None
    for draw in result.draws:
        _validate_draw(draw, design)
        identity = draw.path_id, draw.draw_index
        if identity in identities:
            raise ValueError("Duplicate simulation draw identity.")
        identities.add(identity)
        if draw.financing is not None:
            ledger_terms = draw.financing.terms
            if terms is None:
                if (
                    not isinstance(ledger_terms, FrozenFinancing)
                    or _financing_hash(ledger_terms) != design.financing
                ):
                    raise ValueError(
                        "Each ledger requires the original frozen financing terms."
                    )
                terms = ledger_terms
            elif ledger_terms != terms:
                raise ValueError(
                    "Each ledger requires the original frozen financing terms."
                )
    if len(identities) != len(design.paths) * design.draw_count:
        raise ValueError("Simulation result is missing planned draw identities.")
    return design.method == "monte-carlo", terms


def _plan(
    inputs: SimulationInputs,
    seed: int,
    method: SamplingMethod,
    count: int,
) -> tuple[tuple[MarketPath, ...], str]:
    _seed_check(seed)
    _positive(count, "Draws per path")
    if method not in ("monte-carlo", "latin-hypercube"):
        raise ValueError("Unknown simulation sampling method.")
    market = inputs.market
    decimal = getcontext()
    paths = tuple(
        sorted(
            (*market.weighted_paths, *market.stresses), key=lambda path: path.path_id
        )
    )
    payload = {
        "algorithm": _ALGORITHM,
        "runtime": {
            "python": python_version(),
            "numpy": np.__version__,
            "decimal_context": [
                decimal.prec,
                decimal.rounding,
                decimal.Emin,
                decimal.Emax,
                decimal.capitals,
                decimal.clamp,
                [item.__name__ for item, enabled in decimal.traps.items() if enabled],
            ],
            "numpy_errors": np.geterr(),
        },
        "method": method,
        "seed": seed,
        "draws_per_path": count,
        "scenario_id": inputs.scenario_id,
        "risk_model": _model_hash(inputs.model),
        "financing": _financing_hash(inputs.terms),
        "demand_series": inputs.demand_series,
        "weather_series": tuple(inputs.weather_series),
        "market": {
            "source": market.source_id,
            "vintage": market.vintage,
            "as_of": market.as_of.isoformat(),
            "source_hashes": dict(market.source_hashes),
            "calendar": [
                market.calendar.frequency,
                market.calendar.start.isoformat(),
                market.calendar.end.isoformat(),
            ],
            "series": {key: asdict(row) for key, row in market.series.items()},
        },
        "paths": {
            path.path_id: {
                "weight": str(path.weight) if path.weight is not None else None,
                "seed": _derive_seed(seed, "path", path.path_id),
                "observations": _hash(
                    [
                        (row.on.isoformat(), dict(row.values))
                        for row in path.observations
                    ]
                ),
            }
            for path in paths
        },
    }
    return paths, _json(payload | {"checksum": _hash(payload)})


def _strata(
    path_seed: int, dimensions: int, count: int, draw_index: int | None = None
) -> NDArray[np.int64]:
    # Generate the same column permutations for a full run and a single replay.
    design = np.empty((count if draw_index is None else 1, dimensions), dtype=np.int64)
    for dimension in range(dimensions):
        shuffled = _rng(_derive_seed(path_seed, "strata", dimension)).permutation(count)
        design[:, dimension] = shuffled if draw_index is None else shuffled[draw_index]
    return design


def _lhs_innovations(
    strata: NDArray[np.int64],
    seed: int,
    count: int,
    shape: tuple[int, int],
) -> NDArray[np.float64]:
    uniforms = (strata + _rng(seed).random(strata.size)) / count
    # Round any boundary value inward so it remains in its assigned stratum.
    with np.errstate(under="ignore"):
        lower = np.nextafter(strata / count, 1.0)
    upper = np.nextafter((strata + 1) / count, 0.0)
    np.clip(uniforms, lower, upper, out=uniforms)
    return np.fromiter(
        map(_NORMAL_QUANTILE, uniforms), dtype=np.float64, count=strata.size
    ).reshape(shape)


def _draw(
    inputs: SimulationInputs,
    path: MarketPath,
    path_seed: int,
    count: int,
    manifest_id: str,
    index: int,
    strata: NDArray[np.int64] | None,
) -> SimulationDraw:
    seed = _derive_seed(path_seed, "draw", index)
    weight = Fraction(path.weight) / count if path.weight is not None else None
    risk = financing = failure = None
    stage: Literal["asset-risk", "project-cash", "financing"] = "asset-risk"
    try:
        innovations = None
        if strata is not None:
            shape = len(path.observations), len(inputs.model.factors)
            innovations = _lhs_innovations(strata, seed, count, shape)
        risk = _conditional_draw(
            inputs.market,
            path,
            inputs.model,
            seed,
            inputs.demand_series,
            tuple(inputs.weather_series),
            inputs.weather_resource,
            innovations=innovations,
            algorithm=_risk_algorithm(
                "monte-carlo" if strata is None else "latin-hypercube"
            ),
        )
        stage = "project-cash"
        cash = inputs.build_cash(path, risk)
        if not isinstance(cash, SimulationCash):
            raise ValueError("The cash mapping must return SimulationCash.")
        stage = "financing"
        financing = replay_financing(
            inputs.terms, cash_path=cash.periods, rate_fixings_bps=cash.rate_fixings_bps
        )
    except MemoryError:
        raise
    except Exception as exc:
        failure = SimulationFailure(stage, type(exc).__name__)
    return SimulationDraw(
        path.path_id,
        index,
        path_seed,
        seed,
        path.weight,
        weight,
        risk,
        financing,
        failure,
        _source=_DrawSource(manifest_id, path.path_id, index, risk, financing, failure),
    )


def simulate(
    inputs: SimulationInputs,
    *,
    seed: int,
    draws_per_path: int,
    method: SamplingMethod = "monte-carlo",
    batch_size: int = 64,
    workers: int = 1,
) -> SimulationResult:
    """Run every weighted path and stress through the same frozen financing."""
    _positive(batch_size, "Batch size")
    _positive(workers, "Workers")
    inputs = _snapshot(inputs)
    paths, manifest = _plan(inputs, seed, method, draws_per_path)
    manifest_id = _manifest_id(manifest)
    output: list[SimulationDraw] = []
    context = copy_context()
    decimal = getcontext().copy()
    numpy_errors = np.geterr()
    numpy_callback = np.geterrcall()

    def calculate(
        draw: Callable[[int, NDArray[np.int64] | None], SimulationDraw],
        index: int,
        ranks: NDArray[np.int64] | None,
    ) -> SimulationDraw:
        def evaluate() -> SimulationDraw:
            previous_callback = np.geterrcall()
            np.seterrcall(numpy_callback)
            try:
                with localcontext(decimal), np.errstate(**numpy_errors):
                    return draw(index, ranks)
            finally:
                np.seterrcall(previous_callback)

        return context.copy().run(evaluate)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for path in paths:
            path_seed = _derive_seed(seed, "path", path.path_id)
            design = None
            if method == "latin-hypercube":
                dimensions = len(path.observations) * len(inputs.model.factors)
                design = _strata(path_seed, dimensions, draws_per_path)
            run = partial(
                calculate,
                partial(_draw, inputs, path, path_seed, draws_per_path, manifest_id),
            )
            for start in range(0, draws_per_path, batch_size):
                indices = range(start, min(start + batch_size, draws_per_path))
                strata = (design[i] if design is not None else None for i in indices)
                if workers == 1:
                    output.extend(map(run, indices, strata))
                else:
                    output.extend(executor.map(run, indices, strata))
    return SimulationResult(manifest, tuple(output))


def replay_simulation_draw(
    inputs: SimulationInputs,
    manifest: str | SimulationResult,
    *,
    path_id: str,
    draw_index: int,
) -> SimulationDraw:
    """Replay one draw from a validated result or canonical JSON and original inputs.

    Pass the result to verify its original manifest, complete design and failures.
    A JSON manifest on its own describes a replay plan without a set of outcomes.
    """
    if isinstance(manifest, SimulationResult):
        _validate_result(manifest)
        manifest = manifest.manifest
    inputs = _snapshot(inputs)
    try:
        saved = json.loads(manifest)
        seed, method, count = saved["seed"], saved["method"], saved["draws_per_path"]
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Invalid simulation replay manifest.") from exc
    paths, expected = _plan(inputs, seed, method, count)
    if manifest != expected:
        raise ValueError("Replay manifest does not match simulation inputs or runtime.")
    if type(draw_index) is not int or not 0 <= draw_index < count:
        raise ValueError("Draw index is outside the replay design.")
    path = next((row for row in paths if row.path_id == path_id), None)
    if path is None:
        raise ValueError("Unknown replay market path ID.")
    path_seed = _derive_seed(seed, "path", path_id)
    strata = None
    if method == "latin-hypercube":
        dimensions = len(path.observations) * len(inputs.model.factors)
        strata = _strata(path_seed, dimensions, count, draw_index)[0]
    previous_callback = np.geterrcall()
    try:
        with localcontext(), np.errstate(**np.geterr()):
            return copy_context().run(
                _draw,
                inputs,
                path,
                path_seed,
                count,
                _manifest_id(manifest),
                draw_index,
                strata,
            )
    finally:
        np.seterrcall(previous_callback)
