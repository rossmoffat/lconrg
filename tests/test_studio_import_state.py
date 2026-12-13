"""Audit regressions driven through the Studio Streamlit entrypoint."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from lconrg_app.portfolio import CaseKey, ScenarioId, TechnologyId
from tests.studio_cases import synthetic_ccgt
from tests.studio_visual_helpers import action, quote_values

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ENTRY = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
NEW = CaseKey(TechnologyId("append-tech"), ScenarioId("central"))


def _open_focus():
    app = AppTest.from_file(ENTRY)
    app.query_params["preview"] = "focus"
    return app.run()


def _upload(app):
    data = json.dumps(asdict(synthetic_ccgt())).encode()
    app.file_uploader(key="studio_files").set_value(
        [("append-tech__central.json", data, "application/json")]
    ).run()


def _stage_and_load(app):
    app.button(key="studio_stage_import").click().run()
    app.button(key="studio_load_import").click().run()
    assert not app.exception


def test_append_preserves_desnz_scope_pricing_selection_and_undo():
    app = _open_focus()
    app.button(key="studio_load_desnz").click().run()
    opened = quote_values(app)[0]
    assert opened == "£141.20/MWh"
    action(app, "shift", driver="gas", value="10")
    assert quote_values(app)[0] == "£145.51/MWh"
    revision = app.session_state["studio_workspace"].revision_number
    active = app.session_state["studio_active"]
    peer = app.session_state["studio_pin"]
    _upload(app)
    assert app.checkbox(key="studio_import_append").value
    _stage_and_load(app)
    assert quote_values(app)[0] == "£145.51/MWh"
    workspace = app.session_state["studio_workspace"]
    assert workspace.revision_number == revision
    assert workspace.pricing_baseline.number == 0
    assert app.session_state["studio_active"] == active
    assert app.session_state["studio_pin"] is peer
    assert app.session_state["studio_source_kind"] == "desnz"
    assert app.session_state["studio_sources"][NEW].origin == "uploaded"
    assert NEW in workspace.current.cases
    action(app, "undo")
    assert quote_values(app)[0] == "£141.20/MWh"
    assert NEW in workspace.current.cases


def test_replace_edited_demo_requires_explicit_confirmation_and_can_cancel():
    app = _open_focus()
    action(app, "shift", driver="gas", value="20")
    _upload(app)
    app.checkbox(key="studio_import_append").uncheck().run()
    _stage_and_load(app)
    assert quote_values(app)[0] == "£96.18/MWh"
    assert app.button(key="studio_confirm_replace")
    assert any(
        btn.proto.label == "Download working draft"
        for btn in app.get("download_button")
    )
    app.button(key="studio_cancel_replace").click().run()
    assert quote_values(app)[0] == "£96.18/MWh"
    assert app.session_state["studio_workspace"].can_undo
    assert "studio_pending_replace" not in app.session_state
    assert app.session_state.studio_files
    assert not app.checkbox(key="studio_import_append").value


def test_missing_browser_draft_notice_is_not_overwritten_by_new_autosave(monkeypatch):
    from lconrg_app import focus

    monkeypatch.setattr(focus, "save_refresh", lambda *args: "Draft saved")
    app = AppTest.from_file(ENTRY)
    app.query_params["preview"] = "focus"
    app.query_params["workspace"] = "expired-or-other-browser-link"
    app.run()
    assert not app.exception
    assert quote_values(app)[0] == "£86.79/MWh"
    assert "Draft saved" in [caption.value for caption in app.caption]
    for _ in range(2):
        notice = (
            "This draft isn’t available in this browser. "
            "You’re viewing a fresh example."
        )
        assert notice in [warning.value for warning in app.warning]
        app.run()
    assert app.file_uploader(key="studio_draft_upload")
