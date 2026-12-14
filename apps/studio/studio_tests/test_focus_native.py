"""Accounting and portable draft checks for the native three-cost Focus."""

from dataclasses import replace

import pytest

from lconrg_app.evaluation import ValidCase
from lconrg_app.focus_drafts import FocusDraft, dump_draft, load_draft
from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, WIND, example_portfolio
from lconrg_app.focus_metrics import focus_metrics
from lconrg_app.portfolio import CaseKey, Portfolio
from lconrg_app.revisions import (
    LoadShift,
    PriceShift,
    PriceYearEdit,
    Workspace,
    driver_values,
)
from studio_tests.studio_cases import synthetic_ccgt

KEY = CaseKey(CCGT, REFERENCE)


def test_real_three_cost_accounting_and_year_weighting():
    workspace = Workspace(example_portfolio(), fuelled_technologies={CCGT, ENGINES})
    cell = workspace.current.cases[KEY]
    assert isinstance(cell, ValidCase)
    base = focus_metrics(cell)
    sample = focus_metrics(cell, 2030)
    assert sample.srmc == pytest.approx((28.0 + 65.0 * 0.185) / 0.55 + 0.5)
    assert sum(sample.fixed_parts.values()) == pytest.approx(sample.fixed, rel=1e-12)
    assert sum(sample.srmc_parts.values()) == pytest.approx(sample.srmc)
    assert base.pv_cost / base.pv_net_mwh == pytest.approx(base.lcoe)
    assert focus_metrics(cell, 2028).srmc is None
    assert workspace.apply(PriceShift(REFERENCE, "gas", 1.25))
    changed = workspace.current.cases[KEY]
    assert isinstance(changed, ValidCase)
    updated = focus_metrics(changed)
    assert updated.srmc > base.srmc
    assert updated.fixed == base.fixed


def test_carbon_uses_shared_exact_scope_and_undo():
    workspace = Workspace(example_portfolio(), fuelled_technologies={CCGT, ENGINES})
    assert workspace.apply(PriceYearEdit(REFERENCE, "carbon", 2033, 90.123456))
    assert workspace.current.changed_keys == (KEY, CaseKey(ENGINES, REFERENCE))
    cells = workspace.current.cases
    wind_key = CaseKey(WIND, REFERENCE)
    assert (
        cells[wind_key].result.lcoe_gbp_per_mwh
        == workspace.pinned.cases[wind_key].result.lcoe_gbp_per_mwh
    )
    profile = driver_values(cells[KEY].effective_inputs, "carbon")
    assert profile[2033] == 90.123456 and profile[2032] == 65.0
    assert workspace.undo()
    assert (
        driver_values(workspace.current.cases[KEY].effective_inputs, "carbon")[2033]
        == 65.0
    )


def test_load_shift_preserves_shape_and_portable_restore_preserves_anchor():
    case = synthetic_ccgt()
    annual = {year: (0.6 if year == 2030 else 0.8) for year in range(2030, 2055)}
    case = replace(case, scenario=replace(case.scenario, load_factor=annual))
    workspace = Workspace(Portfolio({KEY: case}), fuelled_technologies={CCGT})
    assert not workspace.apply(LoadShift(KEY, 1.26))
    assert "2031" in workspace.draft.error
    assert workspace.apply(LoadShift(KEY, 0.8))
    workspace.rebase()
    assert workspace.apply(LoadShift(KEY, 0.9))
    opening, pricing, working = workspace.recovery_portfolios()
    raw = dump_draft(
        FocusDraft(opening, pricing, working, {CCGT}, KEY, 2032, "load", (KEY, case, 0))
    )
    reopened = load_draft(raw)
    assert reopened.delivery_year == 2032 and reopened.driver == "load"
    assert reopened.peer == (KEY, case, 0)
    recovered = Workspace(
        reopened.opening,
        fuelled_technologies=reopened.fuelled,
        restored_pricing=reopened.pricing,
        restored_working=reopened.working,
    )
    assert not recovered.can_undo
    current = recovered.current.cases[KEY]
    assert (
        current.result.lcoe_gbp_per_mwh
        == workspace.current.cases[KEY].result.lcoe_gbp_per_mwh
    )
    profile = driver_values(current.effective_inputs, "load")
    assert profile[2030] == pytest.approx(0.432) and profile[2031] == pytest.approx(
        0.576
    )
    recovered.reset()
    assert (
        driver_values(recovered.current.cases[KEY].effective_inputs, "load") == annual
    )
    assert recovered.undo()
    assert (
        driver_values(recovered.current.cases[KEY].effective_inputs, "load") == profile
    )
    with pytest.raises(ValueError, match="integrity"):
        load_draft(raw.replace(b'"2030":0.6', b'"2030":0.7', 1))
