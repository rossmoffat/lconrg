import json
from dataclasses import replace
from pathlib import Path

import pytest

from lconrg_app.brief import render_brief
from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.focus_examples import STARTING_PAIR, example_portfolio
from lconrg_app.portfolio import Portfolio
from lconrg_app.snapshot import load_snapshot
from lconrg_app.studio_finance import comparable, price_basis, result_discount_label
from studio_tests.studio_visual_helpers import focus_data

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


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


def test_dated_finance_displays_applied_assumptions_and_reconciles_stub():
    payload = {
        "plant": {
            "capacity_mw": 1,
            "efficiency": 1,
            "start_year": 2024,
            "lifetime_years": 1,
            "capital_cost_gbp": {"2024": 200},
            "fixed_opex_gbp": 100,
            "price_base_date": "2023-12",
            "discount_rate": 0.08,
            "discount_rate_basis": "real",
        },
        "scenario": {"load_factor": 1, "hours_in_year": 366},
        "financial": {
            "base_year": 2023,
            "discount_rate": 0.06,
            "discount_rate_basis": "real",
            "dated": {
                "valuation_date": "2023-12-19",
                "reporting_price_date": "2023-12",
                "year_end": "03-31",
                "first_operating_date": "2024-01-01",
                "inflation_actuals": {
                    "source": "uk_cpi",
                    "vintage": "2024-02-14",
                    "months": {"2023-12": 100, "2024-01": 102},
                },
                "inflation_forecast": 0.02,
            },
        },
    }
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[3] / "streamlit_app.py")
    )
    app.query_params["preview"] = "focus"
    app.run()
    app.file_uploader(key="studio_files").set_value(
        [("dated__reference.json", json.dumps(payload).encode(), "application/json")]
    ).run()
    app.button(key="studio_stage_import").click().run()
    app.button(key="studio_load_import").click().run()
    assert not app.exception

    financial_table = next(
        t.value for t in app.table if "Valuation date" in t.value.values
    )
    rows = financial_table.set_index("Model input")["Effective value"]
    assert rows["Discount rate"] == "8.00% real · plant"
    assert rows["Valuation date"] == "2023-12-19"
    assert rows["Financial year end"] == "03-31"
    assert rows["Reporting price month"] == "2023-12"
    assert rows["Output monetary basis"] == "Flat nominal GBP per net MWh"
    assert "fixed_opex_gbp: real 2023-12" in rows["Effective input price basis by cost"]
    assert rows["Inflation conversion"] == (
        "Monthly UK CPI actuals through 2024-01 · "
        "2.00% annual forecast, applied monthly"
    )

    fixed = focus_data(app)["quotes"][2]
    caps = dict(fixed["parts"])
    uplift = 1.02 * (1.02 ** (2 / 12))
    assert caps["Annualised CAPEX"] == pytest.approx(200 * uplift / (1000 * 91 / 366))
    assert caps["Fixed O&M"] == pytest.approx(100 * uplift / 1000)
    assert sum(caps.values()) == pytest.approx(fixed["value"])

    app.radio(key="studio_view").set_value("Brief").run()
    app.button(key="studio_brief_freeze").click().run()
    assert not app.exception
    snapshot = app.session_state["studio_brief_frozen"]
    page = render_brief(load_snapshot(snapshot.data))
    assert "Flat nominal GBP/net MWh" in page
    for label in (
        "8.00% real · plant",
        "2023-12-19",
        "03-31",
        rows["Inflation conversion"],
    ):
        assert label in page
    assert "Not applied" not in page


def test_discount_label_uses_shared_hurdle_when_requested():
    case = _evaluate().effective_inputs
    plant = replace(case.plant, discount_rate=0.08, discount_rate_basis="real")
    finance = replace(
        case.financial,
        discount_rate=0.06,
        discount_rate_basis="real",
        inflation_rate=0.02,
        use_common_discount_rate=True,
    )

    def applied_label(terms):
        effective = replace(case, plant=plant, financial=terms)
        cell = evaluate_case(Portfolio({STARTING_PAIR: effective}), STARTING_PAIR)
        assert isinstance(cell, ValidCase)
        return result_discount_label(cell)

    assert applied_label(finance) == (
        "6.00% real · portfolio · 8.12% nominal equivalent"
    )
    assert applied_label(replace(finance, use_common_discount_rate=False)) == (
        "8.00% real · plant · 10.16% nominal equivalent"
    )
