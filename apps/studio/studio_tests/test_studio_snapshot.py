"""Immutable Studio snapshots, exact replay and printable Brief contracts."""

import csv
import json
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from io import StringIO

import pandas as pd
import pytest

from lconrg import Case, load_case
from lconrg_app.brief import frozen_cost_table, render_brief
from lconrg_app.evaluation import ValidCase, evaluate_case
from lconrg_app.historical import load_historical_snapshot
from lconrg_app.portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from lconrg_app.revisions import GasEdit, LoadEdit, Workspace, input_terms
from lconrg_app.snapshot import (
    MAX_SNAPSHOT_BYTES,
    export_cli_case,
    export_ledger,
    freeze_snapshot,
    load_snapshot,
    reopen_snapshot,
)
from studio_tests.studio_cases import synthetic_ccgt

KEY = CaseKey(TechnologyId("ccgt"), ScenarioId("reference"))
NOW = datetime(2026, 12, 12, 16, tzinfo=UTC)


def result(case=None, key=KEY):
    evaluated = evaluate_case(Portfolio({key: case or synthetic_ccgt()}), key)
    assert isinstance(evaluated, ValidCase)
    return evaluated


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")


def with_digest(envelope):
    """Recompute a digest to test independent semantic verification."""
    envelope["sha256"] = sha256(canonical(envelope["payload"])).hexdigest()
    return canonical(envelope)


def test_snapshot_replays_cli_case_and_reconciles_ledger(tmp_path):
    current = result(synthetic_ccgt(gas_multiplier=1.25, load_factor=0.48))
    pinned = result()
    digest = sha256(b"forecast bytes, not a filename").hexdigest()
    frozen = freeze_snapshot(
        current,
        revision_number=2,
        comparator=pinned,
        created=NOW,
        source_digests=[digest],
    )
    persisted = load_snapshot(frozen.data)
    assert persisted == frozen
    payload = persisted.details()
    assert payload["created_utc"] == "2026-12-12T16:00:00Z"
    assert payload["source_digests"] == [digest]
    assert payload["comparison"] == "comparable"
    assert payload["active"]["result"]["lcoe"] == pytest.approx(102.89720629699703)
    assert payload["comparator"]["result"]["lcoe"] == pytest.approx(86.79049231032488)
    assert payload["comparator"]["inputs"]["scenario"]["load_factor"] == 0.6
    assert b"market_data_csv" not in frozen.data
    assert b"filename" not in frozen.data
    exported_case = tmp_path / "effective-case.json"
    exported_case.write_bytes(export_cli_case(frozen))
    assert load_case(exported_case) == current.effective_inputs
    replayed = evaluate_case(reopen_snapshot(persisted), KEY)
    assert isinstance(replayed, ValidCase)
    assert replayed.result.lcoe_gbp_per_mwh == current.result.lcoe_gbp_per_mwh
    pd.testing.assert_frame_equal(
        replayed.result.annual_cashflows, current.result.annual_cashflows
    )
    ledger = list(csv.DictReader(StringIO(export_ledger(frozen).decode())))
    assert ledger[0]["annual_lcoe_gbp_per_mwh"] == ""
    cost = sum(float(row["discounted_cost_gbp"]) for row in ledger)
    net = sum(float(row["discounted_generation_mwh"]) for row in ledger)
    assert cost / net == pytest.approx(current.result.lcoe_gbp_per_mwh, rel=1e-12)


def test_snapshot_bytes_survive_edits_undo_and_mutating_input_views():
    base = synthetic_ccgt()
    workspace = Workspace(
        Portfolio({KEY: base}), fuelled_technologies={KEY.technology_id}
    )
    retained = workspace.current.cases[KEY]
    assert isinstance(retained, ValidCase)
    frozen = freeze_snapshot(retained, revision_number=0, created=NOW)
    copy = frozen.details()
    copy["active"]["inputs"]["scenario"]["fuel_price_gbp_per_mwh"]["2030"] = 0.0
    base.scenario.fuel_price_gbp_per_mwh[2030] = 1.0
    draft = Workspace(reopen_snapshot(frozen), fuelled_technologies={KEY.technology_id})
    assert draft.apply(GasEdit(KEY.scenario_id, 1.25))
    assert draft.apply(LoadEdit(KEY, 0.48))
    assert draft.undo()
    assert draft.undo()
    assert load_snapshot(frozen.data) == frozen
    assert (
        frozen.details()["active"]["inputs"]["scenario"]["fuel_price_gbp_per_mwh"][
            "2030"
        ]
        == 28.0
    )
    assert workspace.current.number == 0
    assert draft.current.number == 4


def test_annual_pandas_input_and_per_field_monetary_basis_are_portable(tmp_path):
    baseline = synthetic_ccgt()
    curve = pd.Series(baseline.scenario.fuel_price_gbp_per_mwh, dtype=float)
    active = result(
        Case(
            baseline.plant,
            replace(baseline.scenario, fuel_price_gbp_per_mwh=curve),
            replace(
                baseline.financial,
                price_basis_overrides={"carbon_price_gbp_per_tonne": "real"},
            ),
        )
    )
    frozen = freeze_snapshot(active, revision_number=5, created=NOW)
    curve.iloc[0] = 99.0
    exported = tmp_path / "annual.json"
    exported.write_bytes(export_cli_case(frozen))
    portable = load_case(exported)
    assert portable.scenario.fuel_price_gbp_per_mwh[2030] == 28.0
    assert portable.financial.price_basis_overrides == {
        "carbon_price_gbp_per_tonne": "real"
    }
    assert result(portable).result.lcoe_gbp_per_mwh == active.result.lcoe_gbp_per_mwh


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda p: p.update(schema=999), "schema"),
        (lambda p: p["engine"].update(version="0.0"), "engine version"),
        (lambda p: p["active"]["result"].update(lcoe=0.0), "reconcile"),
        (
            lambda p: p["active"]["inputs"]["scenario"].update(
                market_data_csv="/secret/file.csv"
            ),
            "cannot reference any file",
        ),
        (
            lambda p: p["active"]["inputs"]["plant"].update(lifetime_years=2**50),
            "lifetime_years",
        ),
        (lambda p: p.update(comparison="comparable"), "incompatible comparison"),
    ],
)
def test_semantic_validation_after_digest_check(change, expected):
    envelope = json.loads(
        freeze_snapshot(result(), revision_number=0, created=NOW).data
    )
    change(envelope["payload"])
    with pytest.raises(ValueError, match=expected):
        load_snapshot(with_digest(envelope))


def test_tamper_size_and_duplicate_json_keys_fail():
    snapshot = freeze_snapshot(result(), revision_number=0, created=NOW)
    envelope = json.loads(snapshot.data)
    envelope["payload"]["context"] = "Tampered"
    with pytest.raises(ValueError, match="hash does not match"):
        load_snapshot(canonical(envelope))
    with pytest.raises(ValueError, match="oversized"):
        load_snapshot(b" " * (MAX_SNAPSHOT_BYTES + 1))
    with pytest.raises(ValueError, match="Repeated JSON key"):
        load_snapshot(b'{"sha256":"x","sha256":"y","payload":{}}')


def test_refuses_to_freeze_a_result_with_a_mutated_ledger():
    evaluated = result()
    evaluated.result.annual_cashflows.loc[2030, "discounted_generation_mwh"] = 0
    with pytest.raises(ValueError, match="does not reconcile"):
        freeze_snapshot(evaluated, revision_number=0)


def test_html_keeps_snapshot_result_and_escapes_untrusted_labels():
    current = result(synthetic_ccgt(gas_multiplier=1.25, load_factor=0.48))
    frozen = freeze_snapshot(
        current,
        revision_number=4,
        comparator=result(),
        active_label='<script>alert("x")</script>',
        comparator_label="Gas & steam",
        active_role="<b>Dispatchable</b>",
        context="<img src=x onerror=alert(1)>",
        created=NOW,
    )
    doc = render_brief(frozen)
    assert "£102.90" in doc and "+16.11 £/net MWh" in doc
    assert "Frozen R04" in doc and frozen.content_hash in doc
    assert "&lt;script&gt;" in doc and "Gas &amp; steam" in doc
    assert "<script>" not in doc and "<img" not in doc
    assert "&lt;b&gt;Dispatchable&lt;/b&gt;" in doc
    assert 'scope="row"' in doc and "Ledger reconciliation" in doc
    assert 'role="img"' in doc and "GBP/MWh fuel (HHV)" in doc
    assert "@media print" in doc and "@page" in doc
    assert "not equivalent" in doc and "market_data_csv" not in doc


def test_html_withholds_difference_when_financial_conventions_differ():
    base = synthetic_ccgt()
    later = replace(base, financial=replace(base.financial, base_year=2030))
    frozen = freeze_snapshot(
        result(later), revision_number=2, comparator=result(), comparability=True
    )
    assert frozen.details()["comparison"] == "withheld"
    doc = render_brief(frozen)
    assert "Delta withheld" in doc and "vs comparator." not in doc


def test_brief_freeze_is_session_local_in_streamlit():
    testing = pytest.importorskip("streamlit.testing.v1")

    def app():
        from lconrg_app.brief_view import render_brief_panel
        from studio_tests.test_studio_snapshot import result

        render_brief_panel(result(), revision_number=0)

    first, second = (testing.AppTest.from_function(app).run() for _ in range(2))
    first.button(key="studio_brief_freeze").click().run()
    assert not first.exception and not second.exception
    assert "studio_brief_frozen" in first.session_state
    assert "studio_brief_frozen" not in second.session_state
    assert len(first.get("download_button")) == 4
    assert len(second.get("download_button")) == 0


def test_flat_gas_curve_renders_a_visible_trace_without_duplicate_axis_bounds():
    base = synthetic_ccgt()
    annual = dict.fromkeys(range(2030, 2055), 25.0)
    flat = replace(base, scenario=replace(base.scenario, fuel_price_gbp_per_mwh=annual))
    doc = render_brief(freeze_snapshot(result(flat), revision_number=0, created=NOW))
    assert '<polyline points="68.0,56.0 ' in doc
    assert ">26.00</text>" in doc and ">24.00</text>" in doc
    assert "2030: 25.00 · 2054: 25.00" in doc


def test_source_pricing_survives_portable_snapshot():
    base = synthetic_ccgt()
    source_aware = Case(
        replace(
            base.plant,
            price_base_year=2019,
            price_base_year_overrides={"fixed_opex_gbp": 2020},
            discount_rate=0.07,
            discount_rate_basis="real",
        ),
        base.scenario,
        replace(
            base.financial,
            reporting_price_base_year=2024,
            price_base_year_overrides={"fuel_price_gbp_per_mwh": 2021},
            price_basis_overrides={"fuel_price_gbp_per_mwh": "real"},
        ),
    )
    assert input_terms(source_aware, "fuel_price_gbp_per_mwh") == ("real", 2021)
    cell = result(source_aware)
    assert cell.result.pricing_metadata.discount_rate_source == "plant"
    snapshot = load_snapshot(freeze_snapshot(cell, revision_number=0, created=NOW).data)
    replayed = evaluate_case(reopen_snapshot(snapshot), KEY)
    assert isinstance(replayed, ValidCase)
    assert replayed.result.pricing_metadata == cell.result.pricing_metadata
    assert replayed.result.lcoe_gbp_per_mwh == cell.result.lcoe_gbp_per_mwh


def test_dated_pricing_round_trips_a_pinned_cpi_curve():
    base = synthetic_ccgt()
    dated = Case(
        replace(base.plant, price_base_date="2024-12"),
        base.scenario,
        replace(
            base.financial,
            inflation_rate=None,
            dated={
                "valuation_date": f"{base.financial.base_year}-12-31",
                "reporting_price_date": "2024-12",
                "year_end": "03-31",
                "inflation_actuals": {
                    "source": "uk_cpi",
                    "vintage": "example",
                    "months": {"2024-12": 100, "2025-01": 101},
                },
                "inflation_forecast": 0.02,
            },
        ),
    )
    current = result(dated)
    carried = load_snapshot(
        freeze_snapshot(current, revision_number=0, created=NOW).data
    )
    assert "tariffs" in carried.details()["active"]["result"]
    assert load_historical_snapshot(carried.data).data == carried.data
    old = json.loads(carried.data)
    del old["payload"]["active"]["result"]["tariffs"]
    old_data = with_digest(old)
    assert load_snapshot(old_data).data == old_data
    assert load_historical_snapshot(old_data).data == old_data
    assert "Inflation-linked:" in render_brief(carried)
    replayed = evaluate_case(reopen_snapshot(carried), KEY)
    assert isinstance(replayed, ValidCase)
    assert replayed.result.pricing_metadata == current.result.pricing_metadata
    pd.testing.assert_frame_equal(
        replayed.result.annual_cashflows, current.result.annual_cashflows
    )


def test_historical_snapshot_preserves_original_bytes_and_skips_engine(monkeypatch):
    active = result()
    frozen = freeze_snapshot(
        active,
        revision_number=2,
        pricing_baseline=active,
        pricing_revision=1,
        comparator=active,
        delivery_year=2030,
        created=NOW,
    )
    envelope = json.loads(frozen.data)
    envelope["payload"]["engine"]["version"] = "0.0.1"
    with_digest(envelope)
    original = json.dumps(envelope, indent=2).encode()

    def fail_on_evaluation(*args, **kwargs):
        pytest.fail("Opening history evaluated an engine case.")

    monkeypatch.setattr("lconrg_app.snapshot.calculate_lcoe", fail_on_evaluation)
    restored = load_historical_snapshot(original)
    assert restored.data == original
    assert restored.content_hash == envelope["sha256"]
    assert restored.details()["engine"]["version"] == "0.0.1"
    assert (
        restored.details()["active"]["result"] == frozen.details()["active"]["result"]
    )
    draft = reopen_snapshot(restored)
    assert draft.keys() == (KEY,)
    assert draft.case_for(KEY) == active.effective_inputs
    with pytest.raises(ValueError, match="engine version"):
        load_snapshot(original)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda payload: payload.update(schema=999), "schema"),
        (lambda payload: payload.update(units={}), "units"),
        (lambda payload: payload.update(comparison="comparable"), "comparison"),
        (
            lambda payload: payload["active"]["result"]["ledger"]["columns"].append(
                "generation_mwh"
            ),
            "ledger columns",
        ),
        (
            lambda payload: payload["active"]["result"]["ledger"]["rows"][0].pop(),
            "ledger row",
        ),
        (lambda payload: payload["active"]["result"].update(lcoe=0), "reconcile"),
    ],
)
def test_historical_snapshot_rejects_invalid_record_with_matching_hash(change, message):
    envelope = json.loads(
        freeze_snapshot(result(), revision_number=0, created=NOW).data
    )
    change(envelope["payload"])
    with pytest.raises(ValueError, match=message):
        load_historical_snapshot(with_digest(envelope))


def test_frozen_cost_table_uses_each_measures_comparison_guard():
    case = synthetic_ccgt()
    active = result(case)
    baseline = result(replace(case, financial=replace(case.financial, base_year=2028)))
    snapshot = freeze_snapshot(
        active,
        revision_number=1,
        pricing_baseline=baseline,
        pricing_revision=0,
        delivery_year=2030,
        created=NOW,
    )
    _description, rows = frozen_cost_table(snapshot.details())
    assert [row[3] for row in rows] == ["Withheld", "Unchanged", "Withheld"]


def _archive_view():
    import streamlit as st

    from lconrg_app.brief_view import _reopen

    def new_draft(portfolio):
        st.session_state.draft_test = portfolio

    _reopen(new_draft)


def test_archive_view_requires_explicit_action_to_reopen():
    from streamlit.testing.v1 import AppTest

    envelope = json.loads(
        freeze_snapshot(result(), revision_number=0, created=NOW).data
    )
    envelope["payload"]["engine"]["version"] = "0.0.1"
    raw = with_digest(envelope)
    app = AppTest.from_function(_archive_view).run()
    app.file_uploader(key="studio_brief_upload").set_value(
        [("prior.json", raw, "application/json")]
    ).run()
    app.button(key="studio_brief_history_open").click().run()
    assert not app.exception
    assert "draft_test" not in app.session_state
    assert "studio_brief_frozen" not in app.session_state
    assert any("engine 0.0.1" in caption.value for caption in app.caption)
    app.button(key="studio_brief_open_draft").click().run()
    assert not app.exception
    assert app.session_state["draft_test"].keys() == (KEY,)
    assert app.session_state["studio_brief_historical"].data == raw
