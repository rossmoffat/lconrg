import json
from contextvars import ContextVar
from dataclasses import replace
from decimal import ROUND_DOWN, Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from docs.examples.risk.financed_simulation import MATURITY, reference_inputs
from lconrg import (
    AssetRiskFactor,
    AssetRiskKind,
    AssetRiskModel,
    FinancingCashPeriod,
    SimulationCash,
    UniformRisk,
    replay_financing,
    replay_simulation_draw,
    sample_asset_risk,
    simulate,
)


@pytest.fixture
def inputs():
    return reference_inputs()


@pytest.mark.parametrize("method", ["monte-carlo", "latin-hypercube"])
def test_financed_reference_and_replay(inputs, method):
    terms = inputs.terms.to_json()
    options = {"seed": 175, "draws_per_path": 3, "method": method}
    serial = simulate(inputs, **options)
    assert serial.failed_weight == 0
    assert serial.economic_default_weight == Fraction(1, 4)
    assert sum(row.weight for row in serial.draws if row.weight is not None) == 1
    assert len({row.draw_seed for row in serial.draws}) == 9
    for row in serial.draws:
        due = row.financing.periods[0].workout
        debt = due.facilities[0]
        paid, unpaid, weight = {
            "calm": (75, 25, Fraction(1, 12)),
            "high-gas": (0, 100, None),
            "windy": (100, 0, Fraction(1, 4)),
        }[row.path_id]
        assert (debt.scheduled_principal_minor, debt.scheduled_interest_minor) == (
            100,
            0,
        )
        assert (debt.principal_paid_minor, debt.closing_principal_minor) == (
            paid,
            unpaid,
        )
        assert row.weight == weight
        assert row.financing.default_on == (MATURITY if unpaid else None)
        assert row.financing.terms is inputs.terms
        assert (
            replay_simulation_draw(
                inputs, serial.manifest, path_id=row.path_id, draw_index=row.draw_index
            )
            == row
        )
    assert inputs.terms.to_json() == terms


@pytest.mark.parametrize("method", ["monte-carlo", "latin-hypercube"])
def test_sampling_batch_order_and_failed_draw(inputs, method):
    model = AssetRiskModel(
        "outage", (AssetRiskFactor(AssetRiskKind.OUTAGE, UniformRisk(0, 1)),), ((1,),)
    )
    inputs = replace(inputs, model=model)
    settings = {"seed": 2**128 - 1, "draws_per_path": 17, "method": method}
    first = simulate(inputs, **settings)
    failed = next(row for row in first.draws if row.path_id == "windy")

    def build_cash(path, risk):
        if risk.seed == failed.draw_seed:
            raise ValueError("private input")
        return inputs.build_cash(path, risk)

    trial = replace(inputs, build_cash=build_cash, scenario_id="one-failed-draw")
    serial = simulate(trial, **settings, batch_size=1)
    reordered = replace(trial.market, weighted_paths=trial.market.weighted_paths[::-1])
    assert serial == simulate(
        replace(trial, market=reordered), **settings, workers=4, batch_size=7
    )
    assert serial == simulate(trial, **settings, workers=2, batch_size=30)
    assert serial.failed_weight == Fraction(3, 68)
    assert serial.economic_default_weight == Fraction(1, 4)
    for row in serial.draws:
        original = next(
            path
            for path in (*inputs.market.weighted_paths, *inputs.market.stresses)
            if path.path_id == row.path_id
        )
        if row.status == "failed":
            assert row.draw_seed == failed.draw_seed
            assert row.financing is None
            assert row.failure.stage == "project-cash"
            assert "private input" not in repr(row.failure)
        else:
            cash = inputs.build_cash(original, row.risk)
            assert row.financing == replay_financing(
                inputs.terms, cash_path=cash.periods
            )
        if method == "monte-carlo":
            assert row.risk == sample_asset_risk(
                inputs.market, row.path_id, model, seed=row.draw_seed
            )
        assert (
            replay_simulation_draw(
                trial, serial.manifest, path_id=row.path_id, draw_index=row.draw_index
            )
            == row
        )
    if method == "latin-hypercube":
        for path in {row.path_id for row in serial.draws}:
            for period in range(2):
                ranks = sorted(
                    int(17 * row.risk.periods[period].draws[0])
                    for row in serial.draws
                    if row.path_id == path
                )
                assert ranks == list(range(17))


def test_workers_and_replay_use_caller_numeric_context(inputs):
    flag = ContextVar("cash-context", default=0)

    def build_cash(path, risk):
        if path.path_id == "high-gas":
            np.log(-1.0)
        cash = int(Decimal("99.9").to_integral_value()) + flag.get()
        return SimulationCash((FinancingCashPeriod(MATURITY, cash),))

    configured = replace(inputs, build_cash=build_cash)
    options = {"seed": 0, "draws_per_path": 4, "method": "latin-hypercube"}
    token = flag.set(-1)
    try:
        with localcontext() as context, np.errstate(invalid="raise"):
            context.rounding = ROUND_DOWN
            serial = simulate(configured, **options)
            assert serial == simulate(configured, **options, workers=3)
            for row in serial.draws:
                assert (
                    replay_simulation_draw(
                        configured,
                        serial.manifest,
                        path_id=row.path_id,
                        draw_index=row.draw_index,
                    )
                    == row
                )
                if row.path_id == "high-gas":
                    assert row.failure.exception_type == "FloatingPointError"
                else:
                    assert row.financing.periods[0].workout.cfads_minor == 98
    finally:
        flag.reset(token)
    with pytest.raises(ValueError, match="runtime"):
        replay_simulation_draw(
            configured, serial.manifest, path_id="calm", draw_index=0
        )


@pytest.mark.parametrize(
    "change",
    [
        {"seed": True},
        {"seed": -1},
        {"seed": 2**128},
        {"draws_per_path": 0},
        {"draws_per_path": 1.0},
        {"method": "unsupported"},
        {"batch_size": 0},
        {"batch_size": True},
        {"workers": 0},
        {"workers": False},
    ],
)
def test_invalid_design(inputs, change):
    with pytest.raises(ValueError):
        simulate(inputs, **({"seed": 0, "draws_per_path": 1} | change))


@pytest.mark.parametrize(
    "change", [{"method": "latin-hypercube"}, {"draws_per_path": 2}]
)
def test_manifest_detects_changed_design(inputs, change):
    result = simulate(inputs, seed=0, draws_per_path=1)
    changed = json.dumps(
        json.loads(result.manifest) | change, sort_keys=True, separators=(",", ":")
    )
    with pytest.raises(ValueError, match="manifest"):
        replay_simulation_draw(inputs, changed, path_id="calm", draw_index=0)


def test_manifest_validates_inputs_and_selection(inputs):
    result = simulate(inputs, seed=0, draws_per_path=1)
    for path_id, index in (("unknown", 0), ("calm", -1), ("calm", 1), ("calm", True)):
        with pytest.raises(ValueError):
            replay_simulation_draw(
                inputs, result.manifest, path_id=path_id, draw_index=index
            )
    altered = replace(inputs, scenario_id="new-cash-mapping-version")
    with pytest.raises(ValueError, match="manifest"):
        replay_simulation_draw(altered, result.manifest, path_id="calm", draw_index=0)
