"""Appending is additive across opening, pricing, working and Undo states."""

from dataclasses import replace

import pytest

from lconrg_app.evaluation import ValidCase
from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, example_portfolio
from lconrg_app.portfolio import CaseKey, Portfolio, TechnologyId
from lconrg_app.revisions import LoadShift, PriceShift, Workspace

CCGT_KEY = CaseKey(CCGT, REFERENCE)
NEW = CaseKey(TechnologyId("new-engine"), REFERENCE)
FUELS = frozenset({CCGT, ENGINES})


def _lcoe(workspace, key=CCGT_KEY):
    value = workspace.current.cases[key]
    assert isinstance(value, ValidCase)
    return value.result.lcoe_gbp_per_mwh


def test_append_retains_baseline_edits_revisions_and_undo_scope():
    portfolio = example_portfolio()
    template = portfolio.case_for(CCGT_KEY)
    workspace = Workspace(portfolio, fuelled_technologies=FUELS)
    opening = _lcoe(workspace)
    assert workspace.apply(PriceShift(REFERENCE, "gas", 1.2))
    gas = _lcoe(workspace)
    workspace.rebase()
    assert workspace.apply(LoadShift(CCGT_KEY, 0.9))
    both = _lcoe(workspace)
    revision = workspace.revision_number
    price_revision = workspace.pricing_baseline.number
    incoming = Portfolio({NEW: template})
    workspace.append(incoming, fuelled_technologies=FUELS | {NEW.technology_id})
    assert workspace.revision_number == revision
    assert workspace.pricing_baseline.number == price_revision
    assert _lcoe(workspace) == both and _lcoe(workspace, NEW) == opening
    fork = workspace.fork_for_refresh()
    assert fork.undo()
    assert _lcoe(fork) == gas and _lcoe(fork, NEW) == opening
    assert fork.undo()
    assert fork.pricing_baseline.number == 0
    assert fork.undo()
    assert _lcoe(fork) == opening and _lcoe(fork, NEW) == opening
    workspace.reset()
    assert _lcoe(workspace) == opening and _lcoe(workspace, NEW) == opening
    assert workspace.undo()
    assert _lcoe(workspace) == both and _lcoe(workspace, NEW) == opening


def test_append_collision_or_invalid_case_does_not_change_live_states():
    portfolio = example_portfolio()
    template = portfolio.case_for(CCGT_KEY)
    workspace = Workspace(portfolio, fuelled_technologies=FUELS)
    assert workspace.apply(PriceShift(REFERENCE, "gas", 1.2))
    previous = _lcoe(workspace)
    with pytest.raises(ValueError, match="already exists"):
        workspace.append(Portfolio({CCGT_KEY: template}), fuelled_technologies=FUELS)
    with pytest.raises(ValueError, match="cannot change the fuel scope"):
        workspace.append(Portfolio({NEW: template}), fuelled_technologies=set())
    bad = replace(template, scenario=replace(template.scenario, load_factor=0))
    with pytest.raises(ValueError, match="Lifetime discounted generation"):
        workspace.append(Portfolio({NEW: bad}), fuelled_technologies=FUELS)
    assert workspace.revision_number == 1
    assert _lcoe(workspace) == previous
    assert NEW not in workspace.current.cases
    assert workspace.undo()
    assert NEW not in workspace.current.cases
