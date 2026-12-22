"""Sample explicit asset risks conditional on an external market path."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import StrEnum
from math import erfc, isfinite, sqrt
from numbers import Real
from types import MappingProxyType
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from ._split_case import _identifier
from .market_paths import MarketObservation, MarketPath, MarketPathSet

_SQRT_TWO = sqrt(2)
_ALGORITHM = "lconrg.asset-risk.gaussian-ar1-pcg64.v1"
_T = TypeVar("_T")


class AssetRiskKind(StrEnum):
    """Incremental asset exposures and conditional quantity residuals."""

    CONSTRUCTION_COST = "construction_cost"
    CONSTRUCTION_DELAY = "construction_delay"
    OUTAGE = "outage"
    DEGRADATION = "degradation"
    MAINTENANCE = "maintenance"
    COUNTERPARTY = "counterparty"
    DEMAND_RESIDUAL = "demand_residual"
    RESOURCE_RESIDUAL = "resource_residual"


_LOSSES = {AssetRiskKind.OUTAGE, AssetRiskKind.DEGRADATION, AssetRiskKind.COUNTERPARTY}
_RESIDUALS = {AssetRiskKind.DEMAND_RESIDUAL, AssetRiskKind.RESOURCE_RESIDUAL}


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite real number.") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite real number.")
    return number


def _ordered(values: Sequence[_T], label: str) -> tuple[_T, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be an ordered sequence.")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class UniformRisk:
    """Uniform between finite bounds, with equal bounds giving a constant."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        """Validate ordered bounds."""
        lower = _finite(self.lower, "Uniform lower bound")
        upper = _finite(self.upper, "Uniform upper bound")
        if lower > upper or not isfinite(upper - lower):
            raise ValueError("Uniform bounds must be ordered with finite width.")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def _draw(self, latent: float) -> float:
        probability = erfc(-latent / _SQRT_TWO) / 2
        return self.lower + (self.upper - self.lower) * probability


@dataclass(frozen=True, slots=True)
class BernoulliRisk:
    """Return an explicit severity with the event probability, or zero."""

    probability: float
    severity: float

    def __post_init__(self) -> None:
        """Validate event parameters."""
        probability = _finite(self.probability, "Event probability")
        severity = _finite(self.severity, "Event severity")
        if not 0 <= probability <= 1:
            raise ValueError("Event probability must be in [0, 1].")
        object.__setattr__(self, "probability", probability)
        object.__setattr__(self, "severity", severity)

    def _draw(self, latent: float) -> float:
        tail = latent if self.severity >= 0 else -latent
        if self.probability == 1 or erfc(tail / _SQRT_TWO) / 2 < self.probability:
            return self.severity
        return 0.0


@dataclass(frozen=True, slots=True)
class AssetRiskFactor:
    """One risk kind with a caller-supplied marginal in that kind's units."""

    kind: AssetRiskKind
    distribution: UniformRisk | BernoulliRisk

    def __post_init__(self) -> None:
        """Validate the marginal's support against the risk kind."""
        kind = AssetRiskKind(self.kind)
        object.__setattr__(self, "kind", kind)
        marginal = self.distribution
        if isinstance(marginal, UniformRisk):
            lower, upper = marginal.lower, marginal.upper
        elif isinstance(marginal, BernoulliRisk):
            lower, upper = min(0.0, marginal.severity), max(0.0, marginal.severity)
        else:
            raise ValueError(f"{kind}: unsupported risk distribution.")

        if kind == AssetRiskKind.CONSTRUCTION_DELAY and (
            not isinstance(marginal, BernoulliRisk) or not upper.is_integer()
        ):
            raise ValueError("Construction delay requires whole-period event severity.")
        if kind in _RESIDUALS:
            if lower < -1:
                raise ValueError(f"{kind}: residual cannot reduce quantity below zero.")
        elif lower < 0 or (kind in _LOSSES and upper > 1):
            raise ValueError(f"{kind}: marginal is outside the supported range.")


def _correlation_root(
    entries: tuple[tuple[float, ...], ...], size: int
) -> tuple[NDArray[np.float64], float]:
    if len(entries) != size or any(len(row) != size for row in entries):
        raise ValueError("Risk correlation shape must match the ordered factors.")
    if not size:
        return np.empty((0, 0)), 0.0
    matrix = np.asarray(entries, dtype=np.float64)
    if not np.all(matrix.diagonal() == 1) or not np.array_equal(matrix, matrix.T):
        raise ValueError("Risk correlation must be symmetric with a unit diagonal.")
    if np.any(np.abs(matrix) > 1):
        raise ValueError("Risk correlation entries must be in [-1, 1].")
    aliases = _perfect_dependence(matrix)
    try:
        values, vectors = np.linalg.eigh(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Risk correlation eigendecomposition failed.") from exc
    tolerance = 8 * np.finfo(np.float64).eps * size * max(1.0, float(values[-1]))
    adjustment = max(0.0, -float(values[0]))
    if adjustment > tolerance:
        raise ValueError("Risk correlation must be positive semidefinite.")
    root = vectors * np.sqrt(np.maximum(values, 0))
    for row, canonical, sign in aliases:
        root[row] = sign * root[canonical]
    return root, adjustment


def _perfect_dependence(
    matrix: NDArray[np.float64],
) -> list[tuple[int, int, float]]:
    # Perfectly dependent variables have equal or opposite correlation rows.
    # Enforce this identity so null-space roundoff cannot split binary events.
    aliases = []
    for row in range(len(matrix)):
        peers = np.flatnonzero(np.abs(matrix[row, :row]) == 1)
        if peers.size:
            canonical = int(peers[0])
            sign = float(matrix[row, canonical])
            if not np.array_equal(matrix[row], sign * matrix[canonical]):
                raise ValueError("Perfect correlation has incompatible rows.")
            aliases.append((row, canonical, sign))
    return aliases


@dataclass(frozen=True, slots=True)
class AssetRiskModel:
    """Explicit latent dependence and marginals for a single asset."""

    assumption_id: str
    factors: tuple[AssetRiskFactor, ...]
    correlation: tuple[tuple[float, ...], ...]
    persistence: float = 0.0
    residual_scope: str | None = None
    _root: tuple[tuple[float, ...], ...] = field(init=False, repr=False, compare=False)
    _roundoff: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate and snapshot the assumptions and ordered factor loadings."""
        _identifier(self.assumption_id, "Asset risk assumption ID")
        factors = _ordered(self.factors, "Asset risk factors")
        if any(not isinstance(factor, AssetRiskFactor) for factor in factors):
            raise ValueError("Each risk factor must be an AssetRiskFactor.")
        kinds = {factor.kind for factor in factors}
        if len(kinds) != len(factors):
            raise ValueError("An asset risk kind can appear only once.")
        if kinds & _RESIDUALS and self.residual_scope != "excluded-from-market-path":
            raise ValueError("Residuals require scope 'excluded-from-market-path'.")
        if not kinds & _RESIDUALS and self.residual_scope is not None:
            raise ValueError(
                "Residual scope applies only to declared residual factors."
            )
        correlation = tuple(
            tuple(_finite(value, "Correlation entry") for value in _ordered(row, "Row"))
            for row in _ordered(self.correlation, "Risk correlation")
        )
        persistence = _finite(self.persistence, "Risk persistence")
        if not -1 <= persistence <= 1:
            raise ValueError("Risk persistence must be in [-1, 1].")
        root, roundoff = _correlation_root(correlation, len(factors))
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "correlation", correlation)
        object.__setattr__(self, "persistence", persistence)
        object.__setattr__(self, "_root", tuple(tuple(map(float, row)) for row in root))
        object.__setattr__(self, "_roundoff", roundoff)


@dataclass(frozen=True, slots=True)
class AssetRiskPeriod:
    """Period draws in model-factor order and optional conditional quantities."""

    on: date
    draws: tuple[float, ...]
    baseline_demand_mwh: float | None
    demand_mwh: float | None
    baseline_resource_mwh: float | None
    resource_mwh: float | None


@dataclass(frozen=True, slots=True)
class ConditionalAssetRisk:
    """One conditional draw path with input, source and sampling provenance."""

    path_id: str
    path_weight: Decimal | None
    market_source_id: str
    market_vintage: str
    market_as_of: date
    market_source_hashes: tuple[tuple[str, str], ...]
    model: AssetRiskModel
    seed: int
    algorithm: str
    numpy_version: str
    correlation_roundoff: float
    demand_series: str | None
    weather_series: tuple[str, ...]
    periods: tuple[AssetRiskPeriod, ...]


def _market_path(market: MarketPathSet, path_id: str) -> MarketPath:
    _identifier(path_id, "Market path ID")
    matches = [
        path
        for path in (*market.weighted_paths, *market.stresses)
        if path.path_id == path_id
    ]
    if len(matches) != 1 or not matches[0].observations:
        raise ValueError(f"Supply one nonempty market path with ID {path_id!r}.")
    path = matches[0]
    _check_path_calendar(market, path)
    return path


def _check_path_calendar(market: MarketPathSet, path: MarketPath) -> None:
    calendar = market.calendar
    start = calendar._index(calendar.start)
    if (
        not path.observations
        or len(path.observations) != calendar._index(calendar.end) - start + 1
        or any(
            calendar._index(observation.on) != start + position
            for position, observation in enumerate(path.observations)
        )
    ):
        raise ValueError("Observations must cover the market calendar in date order.")


def _binding(market: MarketPathSet, series_id: str, kind: str) -> str:
    _identifier(series_id, f"{kind} series ID")
    series = market.series.get(series_id)
    if (
        series is None
        or series.kind != kind
        or (kind == "demand" and series.unit != "MWh")
    ):
        raise ValueError(f"{series_id!r} must identify a supplied {kind} series.")
    return series_id


def _weather_binding(
    market: MarketPathSet,
    weather_series: Sequence[str],
    response: Callable[[MarketObservation], float] | None,
) -> tuple[str, ...]:
    weather = tuple(
        _binding(market, key, "weather")
        for key in _ordered(weather_series, "Weather series")
    )
    if len(set(weather)) != len(weather):
        raise ValueError("Conditioning weather series must be distinct.")
    if (response is None and weather) or (
        response is not None and (not callable(response) or not weather)
    ):
        raise ValueError(
            "Supply both weather series and a deterministic resource response."
        )
    return weather


def _latent(seed: int, periods: int, model: AssetRiskModel) -> NDArray[np.float64]:
    size = len(model.factors)
    if not size:
        return np.empty((periods, 0))
    rng = np.random.Generator(np.random.PCG64(seed))
    return _correlate(rng.standard_normal((periods, size)), model)


def _correlate(
    innovations: NDArray[np.float64], model: AssetRiskModel
) -> NDArray[np.float64]:
    if not model.factors:
        return innovations
    root = np.asarray(model._root, dtype=np.float64)
    series = innovations @ root.T
    persistence = model.persistence
    scale = sqrt((1 - persistence) * (1 + persistence))
    for index in range(1, len(series)):
        series[index] = persistence * series[index - 1] + scale * series[index]
    return series


def _quantity(baseline: object, change: float, label: str) -> tuple[float, float]:
    base = _finite(baseline, f"Baseline {label}")
    if base < 0:
        raise ValueError(f"Baseline {label} must be nonnegative.")
    result = base if change == 0 else base * (1 + change)
    if not isfinite(result):
        raise ValueError(f"Conditional {label} exceeds the finite quantity range.")
    return base, result


def _observed(observation: MarketObservation, series_id: str) -> float:
    if series_id not in observation.values:
        raise ValueError(f"Missing {series_id!r} observation on {observation.on}.")
    return _finite(observation.values[series_id], "Market observation")


def _period(
    observation: MarketObservation,
    factors: tuple[AssetRiskFactor, ...],
    latent: NDArray[np.float64],
    demand_series: str | None,
    weather_series: tuple[str, ...],
    weather_resource: Callable[[MarketObservation], float] | None,
) -> AssetRiskPeriod:
    draws = {
        factor.kind: factor.distribution._draw(float(value))
        for factor, value in zip(factors, latent, strict=True)
    }
    base_demand = demand = base_resource = resource = None
    if demand_series is not None:
        base_demand, demand = _quantity(
            _observed(observation, demand_series),
            draws.get(AssetRiskKind.DEMAND_RESIDUAL, 0.0),
            "demand MWh",
        )
    if weather_resource is not None:
        weather = MappingProxyType(
            {key: _observed(observation, key) for key in weather_series}
        )
        base_resource, resource = _quantity(
            weather_resource(MarketObservation(observation.on, weather)),
            draws.get(AssetRiskKind.RESOURCE_RESIDUAL, 0.0),
            "resource MWh",
        )
    return AssetRiskPeriod(
        observation.on,
        tuple(draws.values()),
        base_demand,
        demand,
        base_resource,
        resource,
    )


def sample_asset_risk(
    market: MarketPathSet,
    path_id: str,
    model: AssetRiskModel,
    *,
    seed: int,
    demand_series: str | None = None,
    weather_series: Sequence[str] = (),
    weather_resource: Callable[[MarketObservation], float] | None = None,
) -> ConditionalAssetRisk:
    """Sample fixed market observations with caller-supplied asset assumptions.

    Demand uses the supplied period MWh. A deterministic resource response
    receives the date and declared weather series and returns period MWh.
    Only corresponding residual factors can alter these quantities.
    Invalid inputs or failed responses raise without returning partial results.
    """
    _seed_check(seed)
    weather = _conditioning(
        market, model, demand_series, weather_series, weather_resource
    )
    path = _market_path(market, path_id)
    return _conditional_draw(
        market, path, model, seed, demand_series, weather, weather_resource
    )


def _seed_check(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("Risk seed must be an unsigned 128-bit integer.")


def _conditioning(
    market: MarketPathSet,
    model: AssetRiskModel,
    demand_series: str | None,
    weather_series: Sequence[str],
    weather_resource: Callable[[MarketObservation], float] | None,
) -> tuple[str, ...]:
    if not isinstance(market, MarketPathSet) or not isinstance(model, AssetRiskModel):
        raise ValueError("Supply a validated MarketPathSet and an AssetRiskModel.")
    weather = _weather_binding(market, weather_series, weather_resource)
    if demand_series is not None:
        _binding(market, demand_series, "demand")
    bindings = {
        AssetRiskKind.DEMAND_RESIDUAL: demand_series is not None,
        AssetRiskKind.RESOURCE_RESIDUAL: weather_resource is not None,
    }
    if any(not bindings.get(factor.kind, True) for factor in model.factors):
        raise ValueError("Each residual requires its matching conditional baseline.")

    return weather


def _conditional_draw(
    market: MarketPathSet,
    path: MarketPath,
    model: AssetRiskModel,
    seed: int,
    demand_series: str | None,
    weather: tuple[str, ...],
    weather_resource: Callable[[MarketObservation], float] | None,
    *,
    innovations: NDArray[np.float64] | None = None,
    algorithm: str = _ALGORITHM,
) -> ConditionalAssetRisk:
    series = (
        _latent(seed, len(path.observations), model)
        if innovations is None
        else _correlate(innovations, model)
    )
    return ConditionalAssetRisk(
        path.path_id,
        path.weight,
        market.source_id,
        market.vintage,
        market.as_of,
        tuple(sorted(market.source_hashes.items())),
        model,
        seed,
        algorithm,
        np.__version__,
        model._roundoff,
        demand_series,
        weather,
        tuple(
            _period(
                observation,
                model.factors,
                latent,
                demand_series,
                weather,
                weather_resource,
            )
            for observation, latent in zip(path.observations, series, strict=True)
        ),
    )
