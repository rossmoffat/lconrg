"""Frozen three-cost readout survives edits without changing legacy briefs."""

import json

import pytest

from lconrg_app.brief import frozen_cost_table, render_brief
from lconrg_app.focus_metrics import focus_metrics
from lconrg_app.portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from lconrg_app.revisions import PriceShift, Workspace
from lconrg_app.snapshot import freeze_snapshot, load_snapshot
from studio_tests.test_studio_snapshot import KEY, NOW, result, with_digest


def test_frozen_focus_readout_preserves_real_dispatch_year_and_baseline():
    case = result()
    workspace = Workspace(
        Portfolio({KEY: case.effective_inputs}),
        fuelled_technologies={KEY.technology_id},
    )
    assert workspace.apply(PriceShift(KEY.scenario_id, "gas", 1.2))
    working = workspace.current.cases[KEY]
    baseline = workspace.pricing_baseline.cases[KEY]
    model = focus_metrics(working, 2030)
    snapshot = freeze_snapshot(
        working,
        revision_number=workspace.current.number,
        delivery_year=2030,
        pricing_baseline=baseline,
        pricing_revision=workspace.pricing_baseline.number,
        created=NOW,
    )
    table = frozen_cost_table(load_snapshot(snapshot.data).details())
    assert table is not None
    title, rows = table
    assert "Dispatch delivery: 2030" in title
    assert [row[2] for row in rows] == [
        f"£{model.lcoe:,.2f}/MWh",
        f"£{model.srmc:,.2f}/MWh",
        f"£{model.fixed:,.2f}/kW/year",
    ]
    assert workspace.undo()
    assert workspace.apply(PriceShift(KEY.scenario_id, "gas", 1.4))
    assert frozen_cost_table(snapshot.details()) == table
    assert "Frozen cost readout" in render_brief(snapshot)
    legacy = freeze_snapshot(case, revision_number=0, created=NOW)
    assert frozen_cost_table(load_snapshot(legacy.data).details()) is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("delivery_year", 2099, "operating year"), ("pricing_revision", 3, "later")],
)
def test_frozen_focus_rejects_inconsistent_context(field, value, message):
    frozen = freeze_snapshot(
        result(), revision_number=2, pricing_baseline=result(), pricing_revision=1
    )
    envelope = json.loads(frozen.data)
    envelope["payload"][field] = value
    with pytest.raises(ValueError, match=message):
        load_snapshot(with_digest(envelope))


def test_pricing_baseline_cannot_be_a_different_case():
    other_key = CaseKey(TechnologyId("other"), ScenarioId("reference"))
    with pytest.raises(ValueError, match="match the selected case"):
        freeze_snapshot(
            result(),
            revision_number=1,
            pricing_baseline=result(key=other_key),
            pricing_revision=0,
        )
