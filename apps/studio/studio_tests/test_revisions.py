"""Headless tests for Studio edits, cache and revision publication."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pandas as pd
import pytest

from lconrg import Case
from lconrg_app import revisions
from lconrg_app.evaluation import InvalidCase, ValidCase
from lconrg_app.portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from lconrg_app.revisions import GasEdit, LoadEdit, Revision, Workspace
from studio_tests.studio_cases import synthetic_ccgt

REF = ScenarioId("reference")
SHOCK = ScenarioId("shock")
CCGT = TechnologyId("ccgt")
ENGINES = TechnologyId("engines")
WIND = TechnologyId("wind")
ACTIVE = CaseKey(CCGT, REF)
ENGINE_REF = CaseKey(ENGINES, REF)
WIND_REF = CaseKey(WIND, REF)
CCGT_SHOCK = CaseKey(CCGT, SHOCK)
FUELLED = frozenset({CCGT, ENGINES})


def _value(revision: Revision, key: CaseKey = ACTIVE) -> float:
    case = revision.cases[key]
    assert isinstance(case, ValidCase)
    return case.result.lcoe_gbp_per_mwh


def _inputs(revision: Revision, key: CaseKey = ACTIVE) -> Case:
    case = revision.cases[key]
    assert isinstance(case, ValidCase)
    return case.effective_inputs


def _book() -> Portfolio:
    ccgt = synthetic_ccgt()
    engines = replace(ccgt, plant=replace(ccgt.plant, efficiency=0.42))
    wind = replace(
        ccgt,
        plant=replace(ccgt.plant, fuel_carbon_intensity_t_per_mwh=0.0),
        scenario=replace(ccgt.scenario, fuel_price_gbp_per_mwh=0.0),
    )
    return Portfolio(
        {
            ACTIVE: ccgt,
            ENGINE_REF: engines,
            WIND_REF: wind,
            CCGT_SHOCK: synthetic_ccgt(gas_multiplier=1.5),
        }
    )


def test_shared_gas_and_case_load_publish_only_affected_cells(monkeypatch):
    workspace = Workspace(_book(), fuelled_technologies=FUELLED)
    seen = []
    evaluate = revisions.evaluate_case

    def count(portfolio, key):
        seen.append(key)
        return evaluate(portfolio, key)

    monkeypatch.setattr(revisions, "evaluate_case", count)
    baseline = workspace.pinned
    assert _value(baseline) == pytest.approx(86.79049231032488)
    assert workspace.apply(GasEdit(REF, 1.25))
    shared = workspace.current
    assert shared.number == 1
    assert shared.changed_keys == (ACTIVE, ENGINE_REF)
    assert seen == [ACTIVE, ENGINE_REF]
    assert _value(shared, ENGINE_REF) != _value(baseline, ENGINE_REF)
    assert _value(shared, WIND_REF) == _value(baseline, WIND_REF)
    assert _value(shared, CCGT_SHOCK) == _value(baseline, CCGT_SHOCK)
    assert shared.gas_multipliers == {REF: 1.25}
    loaded_curve = _inputs(baseline).scenario.fuel_price_gbp_per_mwh
    edited_curve = _inputs(shared).scenario.fuel_price_gbp_per_mwh
    assert isinstance(loaded_curve, dict)
    assert edited_curve == {year: price * 1.25 for year, price in loaded_curve.items()}
    assert _value(shared) == pytest.approx(98.53165842274461)
    seen.clear()
    assert workspace.apply(LoadEdit(ACTIVE, 0.48))
    local = workspace.current
    assert local.number == 2
    assert local.changed_keys == (ACTIVE,)
    assert seen == [ACTIVE]
    assert _value(local) == pytest.approx(102.89720629699703)
    assert _inputs(local).scenario.fuel_price_gbp_per_mwh == edited_curve
    assert _inputs(local).scenario.load_factor == 0.48
    assert _value(local, ENGINE_REF) == _value(shared, ENGINE_REF)
    assert _value(workspace.pinned) == _value(baseline)
    assert workspace.undo()
    restored = workspace.current
    assert restored.number == 3
    assert restored.changed_keys == (ACTIVE,)
    assert _inputs(restored) == _inputs(shared)
    assert _value(restored) == _value(shared)
    assert workspace.undo()
    assert workspace.current.number == 4
    assert workspace.current.changed_keys == (ACTIVE, ENGINE_REF)
    assert _inputs(workspace.current) == _inputs(baseline)
    assert _value(workspace.current) == _value(baseline)
    assert seen == [ACTIVE]


def test_repeated_shared_edit_is_absolute_and_noop_is_not_a_revision():
    workspace = Workspace(_book(), fuelled_technologies=FUELLED)
    assert workspace.apply(GasEdit(REF, 1.25))
    assert workspace.apply(GasEdit(REF, 1.25))
    assert workspace.current.number == 1
    assert workspace.apply(GasEdit(REF, 1.5))
    prices = _inputs(workspace.current).scenario.fuel_price_gbp_per_mwh
    assert isinstance(prices, dict)
    assert prices[2030] == 42.0
    assert workspace.apply(GasEdit(REF, 1.0))
    assert _inputs(workspace.current) == _inputs(workspace.pinned)


def test_bad_drafts_keep_last_valid_inputs_and_result():
    workspace = Workspace(_book(), fuelled_technologies=FUELLED)
    assert workspace.apply(GasEdit(REF, 1.25))
    before = workspace.current
    assert not workspace.apply(LoadEdit(ACTIVE, 0.0))
    draft = workspace.draft
    assert draft is not None and draft.error is not None
    assert draft.edit == LoadEdit(ACTIVE, 0.0)
    assert "generation" in draft.error.lower()
    assert workspace.current.number == before.number
    assert _inputs(workspace.current) == _inputs(before)
    assert _value(workspace.current) == _value(before)
    assert workspace.apply(LoadEdit(ACTIVE, 0.48))
    assert workspace.draft is None
    assert workspace.current.number == before.number + 1


def test_shared_edit_does_not_publish_partial_success():
    valid = synthetic_ccgt()
    invalid = replace(valid, scenario=replace(valid.scenario, load_factor=0.0))
    workspace = Workspace(
        Portfolio({ACTIVE: valid, ENGINE_REF: invalid}), fuelled_technologies=FUELLED
    )
    assert isinstance(workspace.current.cases[ENGINE_REF], InvalidCase)
    assert not workspace.apply(GasEdit(REF, 1.25))
    current = workspace.current
    assert current.number == 0 and not current.gas_multipliers
    assert _value(current) == _value(workspace.pinned)
    assert workspace.draft is not None


def test_stale_work_cannot_publish_after_newer_edit(monkeypatch):
    workspace = Workspace(_book(), fuelled_technologies=FUELLED)
    started, resume = Event(), Event()
    evaluate = revisions.evaluate_case

    def wait_on_gas(portfolio, key):
        case = portfolio.case_for(key)
        assert case is not None
        if case.scenario.fuel_price_gbp_per_mwh == (
            synthetic_ccgt(gas_multiplier=1.25).scenario.fuel_price_gbp_per_mwh
        ):
            started.set()
            assert resume.wait(timeout=5)
        return evaluate(portfolio, key)

    monkeypatch.setattr(revisions, "evaluate_case", wait_on_gas)
    old = workspace.begin(GasEdit(REF, 1.25))
    with ThreadPoolExecutor(max_workers=1) as pool:
        finished = pool.submit(workspace.commit, old)
        try:
            assert started.wait(timeout=5)
            assert workspace.apply(LoadEdit(ACTIVE, 0.48))
        finally:
            resume.set()
        assert not finished.result(timeout=5)
    current = workspace.current
    assert current.number == 1
    assert not current.gas_multipliers
    assert _inputs(current).scenario.load_factor == 0.48
    assert _inputs(current).scenario.fuel_price_gbp_per_mwh == (
        _inputs(workspace.pinned).scenario.fuel_price_gbp_per_mwh
    )


def test_cache_is_bounded_reuses_inputs_and_isolates_sessions(monkeypatch):
    seen = []
    evaluate = revisions.evaluate_case

    def count(portfolio, key):
        seen.append(key)
        return evaluate(portfolio, key)

    monkeypatch.setattr(revisions, "evaluate_case", count)
    portfolio = Portfolio({ACTIVE: synthetic_ccgt()})
    first = Workspace(portfolio, fuelled_technologies=FUELLED, cache_size=2)
    assert first.apply(LoadEdit(ACTIVE, 0.48))
    assert first.apply(LoadEdit(ACTIVE, 0.60))
    assert seen == [ACTIVE, ACTIVE]
    assert first.apply(LoadEdit(ACTIVE, 0.52))
    assert first.cache_entries == 2
    assert first.apply(LoadEdit(ACTIVE, 0.48))
    assert seen == [ACTIVE] * 4
    second = Workspace(portfolio, fuelled_technologies=FUELLED, cache_size=2)
    assert seen == [ACTIVE] * 5
    assert _inputs(second.current).scenario.load_factor == 0.60
    detached = first.current.cases[ACTIVE]
    assert isinstance(detached, ValidCase)
    detached.result.annual_cashflows.loc[2030, "fuel_gbp"] = -1.0
    reread = first.current.cases[ACTIVE]
    assert isinstance(reread, ValidCase)
    assert reread.result.annual_cashflows.loc[2030, "fuel_gbp"] > 0.0


def test_invalid_series_does_not_reuse_valid_case_cache():
    base = synthetic_ccgt()
    valid_profile = pd.Series(base.scenario.fuel_price_gbp_per_mwh)
    duplicate = pd.concat([valid_profile, valid_profile.loc[[2030]]])
    valid = replace(
        base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=valid_profile)
    )
    bad = replace(
        base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=duplicate)
    )
    book = Portfolio({ACTIVE: valid, ENGINE_REF: bad})
    workspace = Workspace(book, fuelled_technologies=FUELLED)
    assert isinstance(workspace.current.cases[ACTIVE], ValidCase)
    assert isinstance(workspace.current.cases[ENGINE_REF], InvalidCase)


def test_boolean_edits_are_not_treated_as_numbers():
    workspace = Workspace(_book(), fuelled_technologies=FUELLED)
    assert not workspace.apply(GasEdit(REF, True))
    assert not workspace.apply(LoadEdit(ACTIVE, True))
    assert workspace.current.number == 0
    assert workspace.apply(LoadEdit(ACTIVE, 1.0))
    assert _inputs(workspace.current).scenario.load_factor == 1.0


def test_widget_identity_checks_do_not_copy_ledgers(monkeypatch):
    workspace = Workspace(_book(), fuelled_technologies=FUELLED)
    assert workspace.apply(GasEdit(REF, 1.25))
    workspace.rebase()
    assert workspace.apply(GasEdit(REF, 1.5))
    working = workspace.current.number
    pricing = workspace.pricing_baseline.number
    assert pricing != working

    def unexpected_copy(*args):
        pytest.fail("Reading the revision number should not copy the portfolio")

    monkeypatch.setattr(revisions, "deepcopy", unexpected_copy)
    assert workspace.revision_number == working
    assert workspace.pricing_revision_number == pricing
