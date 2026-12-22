from dataclasses import replace
from fractions import Fraction

import pytest

from docs.examples.risk.financed_simulation import MATURITY, reference_inputs
from lconrg import (
    FinancingCashPeriod,
    SimulationCash,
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
