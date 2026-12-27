from pathlib import Path
from runpy import run_path

import pytest

from lconrg import replay_simulation_draw, simulate

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "docs/examples/validation/performance.py"
)


@pytest.mark.parametrize("monthly", [False, True])
@pytest.mark.parametrize("probability", [0.0, 0.25, 1.0])
def test_performance_fixture_sampling_boundaries_and_replay(monthly, probability):
    example = run_path(str(EXAMPLE))
    inputs = example["simulation_inputs"](monthly=monthly, probability=probability)
    count = 16
    result = simulate(inputs, seed=189, draws_per_path=count, method="latin-hypercube")

    assert result.failed_weight == 0
    assert len(result.draws) == count
    periods = 360 if monthly else 30
    assert all(len(draw.risk.periods) == periods for draw in result.draws)
    for column in range(periods):
        assert (
            sum(draw.risk.periods[column].draws == (0.5,) for draw in result.draws)
            == count * probability
        )
    assert all(len(draw.financing.periods) == 30 for draw in result.draws)
    for draw in result.draws:
        example["check_draw_cash"](draw.risk, draw.financing)
    if probability in (0, 1):
        assert result.economic_default_weight == probability
        observations = periods // 30
        first = result.draws[0].financing.periods[0].workout
        assert first.cfads_minor == (100 if probability == 0 else 50) * observations
        assert first.facilities[0].principal_paid_minor == (
            (80 if probability == 0 else 50) * observations
        )
    assert (
        replay_simulation_draw(inputs, result.manifest, path_id="base", draw_index=15)
        == result.draws[-1]
    )


def test_performance_fixture_rejects_an_invalid_outage_probability():
    example = run_path(str(EXAMPLE))
    with pytest.raises(ValueError, match=r"probability must be in \[0, 1\]"):
        example["simulation_inputs"](monthly=True, probability=1.01)
