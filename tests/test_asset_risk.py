import json
from decimal import Decimal
from math import asin, log, pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from lconrg import (
    AssetRiskFactor,
    AssetRiskKind,
    AssetRiskModel,
    BernoulliRisk,
    UniformRisk,
    capture_market_paths,
    load_market_paths,
    replay_market_paths,
    sample_asset_risk,
)

MANIFEST = Path(__file__).resolve().parents[1] / "docs/examples/risk/market_paths.json"
RESIDUAL = "excluded-from-market-path"


@pytest.fixture
def market():
    return load_market_paths(MANIFEST)


def test_zero_residual_reproduces_weather_and_market_replay(tmp_path, market):
    model = AssetRiskModel(
        "zero-residual-control",
        (
            AssetRiskFactor(AssetRiskKind.DEMAND_RESIDUAL, BernoulliRisk(0, -1)),
            AssetRiskFactor(AssetRiskKind.RESOURCE_RESIDUAL, UniformRisk(0, 0)),
        ),
        ((1, -1), (-1, 1)),
        persistence=-1,
        residual_scope=RESIDUAL,
    )

    def response(observation):
        assert tuple(observation.values) == ("wind",)
        return observation.values["wind"] ** 2 / 8

    arguments = {
        "demand_series": "gb-demand",
        "weather_series": ("wind",),
        "weather_resource": response,
    }
    result = sample_asset_risk(market, "windy", model, seed=1701, **arguments)
    assert result.path_weight == Decimal("0.75")
    assert result.market_source_hashes == tuple(sorted(market.source_hashes.items()))
    assert [period.draws for period in result.periods] == [(0, 0), (0, 0)]
    assert [period.resource_mwh for period in result.periods] == [24.5, 45.125]
    assert [period.demand_mwh for period in result.periods] == [104, 98]
    assert [period.resource_mwh for period in result.periods] == [
        period.baseline_resource_mwh for period in result.periods
    ]
    assert [period.demand_mwh for period in result.periods] == [
        period.baseline_demand_mwh for period in result.periods
    ]

    snapshot = tmp_path / "market.json"
    snapshot.write_text(json.dumps(capture_market_paths(MANIFEST)), encoding="utf-8")
    replayed = replay_market_paths(snapshot)
    assert sample_asset_risk(replayed, "windy", model, seed=1701, **arguments) == result
    stress = sample_asset_risk(replayed, "high-gas", model, seed=1701, **arguments)
    assert stress.path_weight is None
    assert [row.resource_mwh for row in stress.periods] == [3.125, 2]


def test_explicit_increments_and_conditional_quantity(market):
    draws = (0.2, 2, 0.1, 0.05, 0.3, 0.25, -0.5, 0.5)
    factors = tuple(
        AssetRiskFactor(kind, BernoulliRisk(1, value))
        for kind, value in zip(AssetRiskKind, draws, strict=True)
    )
    result = sample_asset_risk(
        market,
        "calm",
        AssetRiskModel(
            "increments", factors, tuple(map(tuple, np.eye(8))), 1, RESIDUAL
        ),
        demand_series="gb-demand",
        weather_series=("wind",),
        weather_resource=lambda observation: observation.values["wind"] ** 2 / 8,
        seed=0,
    )
    assert [period.draws for period in result.periods] == [draws, draws]
    assert [period.demand_mwh for period in result.periods] == [60.5, 62.5]
    assert [period.resource_mwh for period in result.periods] == [0.75, 0.1875]


@pytest.mark.parametrize("correlation", [-1.0, 1.0])
@pytest.mark.parametrize("persistence", [-1.0, 1.0])
def test_singular_dependence_and_seed(market, correlation, persistence):
    factors = (
        AssetRiskFactor(AssetRiskKind.OUTAGE, UniformRisk(0, 1)),
        AssetRiskFactor(AssetRiskKind.DEGRADATION, UniformRisk(0, 1)),
    )
    model = AssetRiskModel(
        "singular", factors, ((1, correlation), (correlation, 1)), persistence
    )
    result = sample_asset_risk(market, "windy", model, seed=11)
    assert sample_asset_risk(market, "windy", model, seed=11) == result
    assert sample_asset_risk(market, "windy", model, seed=12).periods != result.periods
    for row in result.periods:
        first, second = row.draws
        assert second == pytest.approx(
            first if correlation == 1 else 1 - first, abs=1e-14
        )
    first, second = (row.draws[0] for row in result.periods)
    assert second == pytest.approx(first if persistence == 1 else 1 - first, abs=1e-14)


def test_perfect_dependence_keeps_binary_events_identical(market):
    kinds = (
        AssetRiskKind.CONSTRUCTION_COST,
        AssetRiskKind.OUTAGE,
        AssetRiskKind.DEGRADATION,
        AssetRiskKind.MAINTENANCE,
        AssetRiskKind.COUNTERPARTY,
    )
    factors = tuple(
        AssetRiskFactor(kind, BernoulliRisk(0.182638445, 1)) for kind in kinds
    )
    model = AssetRiskModel("exact-coincidence", factors, ((1,) * 5,) * 5, 1)
    result = sample_asset_risk(market, "calm", model, seed=1)
    assert len(set(result.periods[0].draws)) == 1
    assert result.periods[1].draws == result.periods[0].draws


def test_independent_moment_and_lag_controls(market):
    factors = (
        AssetRiskFactor(AssetRiskKind.OUTAGE, BernoulliRisk(0.5, 1)),
        AssetRiskFactor(AssetRiskKind.COUNTERPARTY, BernoulliRisk(0.5, 1)),
        AssetRiskFactor(AssetRiskKind.DEGRADATION, UniformRisk(0, 1)),
    )
    cross, lag = -0.6, 0.7
    model = AssetRiskModel(
        "moments", factors, ((1, cross, 0), (cross, 1, 0), (0, 0, 1)), lag
    )
    count = 12_000
    draws = np.asarray(
        [
            [
                row.draws
                for row in sample_asset_risk(market, "calm", model, seed=seed).periods
            ]
            for seed in range(17_000, 17_000 + count)
        ]
    )
    first, second, uniform = draws[:, 0, :].T
    next_first, next_second, next_uniform = draws[:, 1, :].T

    def event_product(rho):
        return 0.25 + asin(rho) / (2 * pi)

    controls = (
        (first, 0.5),
        (second, 0.5),
        (uniform, 0.5),
        (uniform**2, 1 / 3),
        (first * second, event_product(cross)),
        (first * next_first, event_product(lag)),
        (first * next_second, event_product(cross * lag)),
        (uniform * next_uniform, 0.25 + asin(lag / 2) / (2 * pi)),
    )
    # One [0, 1] statistic per independent path. Control familywise error.
    tolerance = sqrt(log(2 * len(controls) / 1e-6) / (2 * count))
    for values, expected in controls:
        assert values.mean() == pytest.approx(expected, rel=0, abs=tolerance)


@pytest.mark.parametrize(
    "matrix",
    [
        ((1, 0),),
        ((1, 0, 0), (0.2, 1, 0), (0, 0, 1)),
        ((0.9, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((1, 1.01, 0), (1.01, 1, 0), (0, 0, 1)),
        ((1, float("nan"), 0), (float("nan"), 1, 0), (0, 0, 1)),
        ((1, 1, 0.1), (1, 1, 0), (0.1, 0, 1)),
        ((1, -0.6, -0.6), (-0.6, 1, -0.6), (-0.6, -0.6, 1)),
    ],
)
def test_invalid_correlation(matrix):
    kinds = (
        AssetRiskKind.OUTAGE,
        AssetRiskKind.COUNTERPARTY,
        AssetRiskKind.DEGRADATION,
    )
    factors = tuple(AssetRiskFactor(kind, UniformRisk(0, 1)) for kind in kinds)
    with pytest.raises(ValueError, match="[Cc]orrelation"):
        AssetRiskModel("bad-matrix", factors, matrix)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: UniformRisk(float("inf"), 2),
        lambda: UniformRisk(2, 1),
        lambda: BernoulliRisk(-0.1, 0.5),
        lambda: BernoulliRisk(0.5, True),
        lambda: AssetRiskFactor("power-price", UniformRisk(0, 1)),
        lambda: AssetRiskFactor(AssetRiskKind.OUTAGE, object()),
        lambda: AssetRiskFactor(AssetRiskKind.OUTAGE, UniformRisk(0, 1.1)),
        lambda: AssetRiskFactor(
            AssetRiskKind.CONSTRUCTION_DELAY, BernoulliRisk(1, 0.5)
        ),
        lambda: AssetRiskFactor(AssetRiskKind.DEMAND_RESIDUAL, UniformRisk(-1.01, 1)),
        lambda: AssetRiskModel("bad-lag", (), (), 1.01),
    ],
)
def test_unsupported_assumptions(factory):
    with pytest.raises(ValueError):
        factory()


def test_missing_conditioning_and_failed_response(market):
    empty = AssetRiskModel("empty", (), ())
    factor = AssetRiskFactor(AssetRiskKind.RESOURCE_RESIDUAL, UniformRisk(-1, -1))
    with pytest.raises(ValueError, match="Residuals require scope"):
        AssetRiskModel("missing-scope", (factor,), ((1,),))
    model = AssetRiskModel("residual", (factor,), ((1,),), residual_scope=RESIDUAL)
    with pytest.raises(ValueError, match="matching conditional baseline"):
        sample_asset_risk(market, "calm", model, seed=0)
    with pytest.raises(ValueError, match="unsigned"):
        sample_asset_risk(market, "calm", empty, seed=True)
    with pytest.raises(ValueError, match="supplied demand"):
        sample_asset_risk(market, "calm", empty, seed=0, demand_series="wind")
    with pytest.raises(ValueError, match="finite"):
        sample_asset_risk(
            market,
            "calm",
            model,
            seed=0,
            weather_series=("wind",),
            weather_resource=lambda _: float("nan"),
        )

    def invalid_response(observation):
        if observation.on.day == 29:
            raise RuntimeError("missing resource conversion")
        return 36

    with pytest.raises(RuntimeError, match="missing resource conversion"):
        sample_asset_risk(
            market,
            "calm",
            model,
            seed=0,
            weather_series=("wind",),
            weather_resource=invalid_response,
        )
