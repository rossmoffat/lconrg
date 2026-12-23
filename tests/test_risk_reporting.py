from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from docs.examples.risk.financed_simulation import MATURITY, reference_inputs
from lconrg import (
    FinancingCashPeriod,
    SimulationCash,
    SimulationDraw,
    SimulationResult,
    replay_simulation_draw,
    simulate,
    summarize_simulation_risk,
)


def _report(result, **options):
    return summarize_simulation_risk(
        result,
        project_return=lambda draw: draw.financing.periods[0].workout.cfads_minor - 100,
        return_name="synthetic operating surplus",
        return_unit="GBP pence",
        **options,
    )


def test_reporting_complete_paths_and_stress():
    inputs = reference_inputs()
    result = simulate(inputs, seed=176, draws_per_path=3)
    report = _report(result, percentiles=(0, Fraction(3, 4), 1))
    assert report == _report(
        simulate(inputs, seed=176, draws_per_path=3, workers=2, batch_size=2),
        percentiles=(0, Fraction(3, 4), 1),
    )
    assert report.economic_default.unconditional_probability_bounds == (
        Fraction(1, 4),
        Fraction(1, 4),
    )
    assert report.lender_loss.calculated_only_mean == Fraction(25, 4)
    assert report.calculated_only_lender_loss_expected_shortfall == 25
    assert [row.value for row in report.lender_loss.calculated_only_percentiles] == [
        0,
        0,
        25,
    ]
    assert [
        row.calculated_only_strict_exceedance
        for row in report.lender_loss.calculated_only_percentiles
    ] == [Fraction(1, 4)] * 2 + [0]
    assert report.lender_loss.diagnostics.monte_carlo_mean_variance == 0
    assert all(
        row.lender_loss_minor == 100 for row in report.draws if row.weight is None
    )


def test_missing_mass_threshold_event_bounds_and_fractional_tail():
    inputs = reference_inputs()
    seed = 176
    runs = simulate(inputs, seed=seed, draws_per_path=3)
    failed = next(row for row in runs.draws if row.path_id == "windy")

    def cash(path, risk):
        if risk.seed == failed.draw_seed:
            raise ValueError("Unavailable cash")
        return inputs.build_cash(path, risk)

    result = simulate(replace(inputs, build_cash=cash), seed=seed, draws_per_path=3)
    withheld = _report(result, max_missing_weight=Fraction(249, 1000))
    assert withheld.failed_weight == Fraction(1, 4)
    assert withheld.economic_default.unconditional_probability_bounds == (
        Fraction(1, 4),
        Fraction(1, 2),
    )
    assert withheld.economic_default.calculated_only_probability is None
    assert withheld.calculated_only_lender_loss_expected_shortfall is None
    failed_row = next(row for row in withheld.draws if row.failure is not None)
    assert failed_row.default_on is None
    assert failed_row.lender_loss_minor is None
    allowed = _report(
        result,
        max_missing_weight=Fraction(1, 4),
        lender_loss_tail_probability=Fraction(1, 2),
    )
    assert allowed.economic_default.calculated_only_probability == Fraction(1, 3)
    assert allowed.calculated_only_lender_loss_expected_shortfall == Fraction(50, 3)
    assert allowed.lender_loss.diagnostics.monte_carlo_mean_variance is None


def test_reject_inconsistent_manifest_and_draw_identities():
    inputs = reference_inputs()
    result = simulate(inputs, seed=176, draws_per_path=3)
    lhs = simulate(inputs, seed=176, draws_per_path=3, method="latin-hypercube")
    other_seed = simulate(inputs, seed=177, draws_per_path=3)
    other_terms = simulate(
        replace(inputs, terms=replace(inputs.terms, opening_cash_minor=1)),
        seed=176,
        draws_per_path=3,
    )
    counterfeit = replace(
        result,
        draws=(
            result.draws[0],
            replace(result.draws[0], draw_index=1),
            *result.draws[2:],
        ),
    )
    for mismatch in (
        replace(lhs, manifest=result.manifest),
        replace(result, manifest=other_seed.manifest),
        replace(result, manifest=other_terms.manifest),
        counterfeit,
    ):
        with pytest.raises(ValueError):
            _report(mismatch)


@pytest.mark.parametrize("method", ["monte-carlo", "latin-hypercube"])
def test_original_draw_plan_and_failed_mass(method):
    inputs = reference_inputs()
    market = inputs.market
    calm, windy = (
        next(path for path in market.weighted_paths if path.path_id == name)
        for name in ("calm", "windy")
    )
    market = replace(
        market,
        weighted_paths=(
            replace(calm, weight=Decimal("0.70")),
            replace(windy, weight=Decimal("0.30")),
            replace(calm, path_id="zero-audit", weight=Decimal(0)),
        ),
    )
    inputs = replace(inputs, market=market, scenario_id="report-validation-reference")
    run = {"seed": 295, "method": method}
    success = simulate(inputs, draws_per_path=10, **run)
    target = next(draw for draw in success.draws if draw.path_id == "calm")

    def cash(path, risk):
        if risk.seed == target.draw_seed:
            raise ValueError("Synthetic unavailable project cash")
        return inputs.build_cash(path, risk)

    scenario = replace(inputs, build_cash=cash, scenario_id="report-validation-failure")
    result = simulate(scenario, draws_per_path=10, **run)
    parallel = simulate(scenario, draws_per_path=10, workers=3, batch_size=3, **run)
    assert result == parallel
    assert len(result.draws) == 40
    assert result.failed_weight == Fraction(7, 100)
    withheld = _report(result)
    assert withheld.calculated_weight == Fraction(93, 100)
    assert withheld.failed_weight == Fraction(7, 100)
    # Calm defaults with 25p unpaid. Windy pays in full. The 100p stress and
    # the zero-weight calm clone contribute no mass to these controls.
    allowed = _report(result, max_missing_weight=Fraction(7, 100))
    assert allowed.economic_default.unconditional_probability_bounds == (
        Fraction(63, 100),
        Fraction(70, 100),
    )
    assert allowed.calculated_only_lender_loss_expected_shortfall == 25
    assert withheld.calculated_only_lender_loss_expected_shortfall is None
    assert (
        _report(SimulationResult(result.manifest, tuple(reversed(result.draws))))
        == withheld
    )
    assert _report(parallel) == withheld

    six = simulate(scenario, draws_per_path=6, **run)
    assert six.failed_weight == Fraction(7, 60)
    for draw in result.draws:
        assert (
            replay_simulation_draw(
                scenario, parallel, path_id=draw.path_id, draw_index=draw.draw_index
            )
            == draw
        )
    replay_args = {"path_id": target.path_id, "draw_index": target.draw_index}
    assert replay_simulation_draw(
        scenario, result.manifest, **replay_args
    ).weight == Fraction(7, 100)
    assert replay_simulation_draw(
        scenario, six.manifest, **replay_args
    ).weight == Fraction(7, 60)

    other_scenario = replace(scenario, scenario_id="different-source-scenario")
    other = simulate(other_scenario, draws_per_path=10, **run)
    with pytest.raises(ValueError, match="does not match simulation inputs"):
        replay_simulation_draw(other_scenario, result, **replay_args)

    failed = next(draw for draw in result.draws if draw.failure is not None)
    assert failed.weight == Fraction(7, 100)
    sibling = next(
        draw
        for draw in result.draws
        if draw.path_id == failed.path_id and draw != failed
    )
    assert sibling.weight == Fraction(7, 100)
    assert sibling.risk is not None
    assert sibling.financing is not None
    zero_row = next(draw for draw in result.draws if draw.path_id == "zero-audit")
    stress = next(draw for draw in result.draws if draw.path_id == "high-gas")
    assert zero_row.path_weight == zero_row.weight == 0
    assert stress.path_weight is stress.weight is None

    def changed(draw: SimulationDraw, replacement: SimulationDraw) -> SimulationResult:
        return replace(
            result,
            draws=tuple(replacement if row == draw else row for row in result.draws),
        )

    def omit(draw):
        return replace(result, draws=tuple(row for row in result.draws if row != draw))

    def forbidden(*_args):
        pytest.fail("An inconsistent result reached an outcome callback")

    reallocated = tuple(
        replace(row, weight=Fraction(14, 100)) if row == sibling else row
        for row in omit(failed).draws
    )
    shifted = changed(failed, replace(failed, weight=Fraction(6, 100)))
    shifted = replace(
        shifted,
        draws=tuple(
            replace(row, weight=Fraction(8, 100)) if row == sibling else row
            for row in shifted.draws
        ),
    )
    for invalid, message in (
        (replace(result, draws=reallocated), "path and per-draw"),
        (omit(failed), "missing planned draw"),
        (omit(zero_row), "missing planned draw"),
        (omit(stress), "missing planned draw"),
        (replace(result, manifest=six.manifest), "original simulation manifest"),
        (replace(result, manifest=other.manifest), "original simulation manifest"),
        (changed(failed, other.draws[0]), "original simulation manifest"),
        (changed(failed, sibling), "Duplicate simulation draw identity"),
        (
            changed(failed, replace(failed, draw_index=10)),
            "valid path IDs and draw indices",
        ),
        (shifted, "path and per-draw"),
        (changed(stress, replace(stress, weight=Fraction())), "Unweighted stresses"),
        (
            changed(
                sibling,
                replace(sibling, risk=replace(sibling.risk, market_source_id="other")),
            ),
            "original asset risk and financing ledger",
        ),
        (
            changed(
                sibling,
                replace(sibling, financing=replace(sibling.financing, periods=())),
            ),
            "original asset risk and financing ledger",
        ),
        (
            changed(failed, replace(failed, failure=None, financing=target.financing)),
            "original outcome",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            summarize_simulation_risk(
                invalid,
                project_return=forbidden,
                return_name="unused",
                return_unit="GBP pence",
            )
        with pytest.raises(ValueError, match=message):
            replay_simulation_draw(
                replace(scenario, build_cash=forbidden), invalid, **replay_args
            )
        with pytest.raises(ValueError, match=message):
            _ = invalid.failed_weight


def test_undefined_return_does_not_remove_calculated_financing_weight():
    inputs = reference_inputs()
    result = simulate(inputs, seed=176, draws_per_path=3)
    report = summarize_simulation_risk(
        result,
        project_return=lambda draw: None if draw.path_id == "calm" else -1,
        return_name="synthetic return",
        return_unit="GBP pence",
        max_missing_weight=Fraction(1, 4),
    )
    assert report.project_return.calculated_weight == Fraction(3, 4)
    assert report.project_return.undefined_weight == Fraction(1, 4)
    assert report.project_return.failed_weight == 0
    assert report.project_return.calculated_only_mean == -1
    assert report.lender_loss.calculated_weight == 1


def test_all_weighted_draws_fail():
    inputs = reference_inputs()

    def cash(path, risk):
        if path.weight is not None:
            raise ValueError("Unavailable cash")
        return SimulationCash((FinancingCashPeriod(MATURITY, 0),))

    report = _report(
        simulate(replace(inputs, build_cash=cash), seed=176, draws_per_path=1)
    )
    assert report.calculated_weight == 0
    assert report.failed_weight == 1
    assert report.economic_default.unconditional_probability_bounds == (0, 1)
    assert report.economic_default.timing == ()
    assert report.lender_loss.calculated_only_percentiles == ()
    assert report.calculated_only_lender_loss_expected_shortfall is None
