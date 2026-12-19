"""Exercise the Focus widget contract without Streamlit session state."""

from dataclasses import replace

from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.focus_attribution import cost_attribution
from lconrg_app.focus_examples import STARTING_PAIR, example_portfolio
from lconrg_app.focus_presenters import focus_details
from lconrg_app.focus_readout import cost_payload
from lconrg_app.portfolio import Portfolio
from lconrg_app.studio_finance import comparable


def _evaluate(portfolio):
    result = evaluate_case(portfolio, STARTING_PAIR)
    assert isinstance(result, ValidCase)
    return result


def test_focus_details_preserve_widget_keys_and_normalize_selections():
    case = _evaluate(example_portfolio())
    details = focus_details(case, case, None, str, (case.key,), 1900, "invalid", [])
    assert details["year"] is None
    assert details["years"][0] == 2030
    assert details["driver"] in details["drivers"]
    assert details["price_basis_short"] == "Nominal GBP"
    assert [quote["delta"] for quote in details["quotes"]] == [0, 0, 0]
    assert all(len(row) == 3 for row in details["drivers"]["gas"]["rows"])


def test_srmc_requires_matching_delivery_window_independently_of_lcoe():
    case = _evaluate(example_portfolio())
    inputs = case.effective_inputs
    inputs = replace(
        inputs,
        plant=replace(inputs.plant, start_year=2031, lifetime_years=24),
        scenario=replace(
            inputs.scenario,
            fuel_price_gbp_per_mwh={
                year: price
                for year, price in inputs.scenario.fuel_price_gbp_per_mwh.items()
                if year >= 2031
            },
        ),
    )
    later = _evaluate(Portfolio({case.key: inputs}))
    quotes = cost_payload(later, case, None, str, None)
    assert quotes[0]["delta"] is not None
    assert quotes[1]["value"] is not None
    assert quotes[1]["delta"] is None
    assert quotes[2]["delta"] is not None
    bridge = cost_attribution(case, later)
    assert bridge is not None
    assert bridge.lcoe is not None
    assert bridge.srmc is None
    assert cost_payload(later, case, None, str, 2031)[1]["delta"] is not None


def test_flat_nominal_comparison_uses_output_terms_over_source_year():
    case = _evaluate(example_portfolio())
    inputs = case.effective_inputs
    inputs = replace(inputs, financial=replace(inputs.financial, price_base_year=2030))
    rebased_source = _evaluate(Portfolio({case.key: inputs}))
    assert comparable(case, rebased_source)
