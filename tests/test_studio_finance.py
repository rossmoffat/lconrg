from dataclasses import replace

from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.focus_examples import STARTING_PAIR, example_portfolio
from lconrg_app.portfolio import Portfolio
from lconrg_app.studio_finance import comparable, price_basis


def _evaluate(**changes):
    key = STARTING_PAIR
    case = example_portfolio().case_for(key)
    assert case is not None
    new = replace(case, financial=replace(case.financial, **changes))
    value = evaluate_case(Portfolio({key: new}), key)
    assert isinstance(value, ValidCase)
    return value


def test_explicit_constant_money_basis_allows_real_sample_comparisons():
    real = dict(
        inflation_rate=None,
        price_basis="real",
        discount_rate_basis="real",
        price_base_year=2024,
        base_year=2024,
    )
    base = _evaluate(**real)
    alternative = _evaluate(**real, discount_rate=0.089)
    different_year = _evaluate(**(real | {"price_base_year": 2023}))
    unknown = _evaluate(**(real | {"price_base_year": None}))
    nominal_rate = _evaluate(**(real | {"discount_rate_basis": "nominal"}))
    mixed = _evaluate(
        **real, price_basis_overrides={"fuel_price_gbp_per_mwh": "nominal"}
    )
    assert price_basis(base) == "Real 2024 GBP per net MWh"
    assert comparable(base, alternative)
    assert not comparable(base, different_year)
    assert not comparable(base, _evaluate())
    assert all(price_basis(value) is None for value in (unknown, nominal_rate, mixed))
