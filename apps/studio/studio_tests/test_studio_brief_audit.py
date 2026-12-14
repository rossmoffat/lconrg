"""Exercise atomic decision-context submissions and stale Brief handoffs."""

import pytest

from lconrg_app.brief import render_brief
from lconrg_app.snapshot import load_snapshot


def _brief_app():
    import streamlit as st

    from lconrg_app.brief_view import render_brief_panel
    from lconrg_app.evaluation import evaluate_case
    from lconrg_app.focus_examples import (
        ENGINES,
        REFERENCE,
        STARTING_PAIR,
        example_portfolio,
    )
    from lconrg_app.portfolio import CaseKey

    key = (
        CaseKey(ENGINES, REFERENCE)
        if st.session_state.get("test_other_case", False)
        else STARTING_PAIR
    )
    cell = evaluate_case(example_portfolio(), key)
    render_brief_panel(
        cell,
        revision_number=st.session_state.get("test_revision", 1),
        workspace_id=st.session_state.get("test_workspace", "one"),
        active_label="Gas engines / Reference"
        if key.technology_id == ENGINES
        else None,
    )


def _fresh_app():
    return (
        pytest.importorskip("streamlit.testing.v1")
        .AppTest.from_function(_brief_app)
        .run()
    )


def _download_labels(app):
    return [node.proto.label for node in app.get("download_button")]


def test_brief_form_freezes_exact_multiline_context_and_displays_preview():
    app = _fresh_app()
    notes = "Shift <bid> threshold\n\nKeep plant commitments."
    app.text_area(key="studio_brief_context").set_value(notes)
    app.button(key="studio_brief_freeze").click().run()
    assert not app.exception
    snapshot = app.session_state["studio_brief_frozen"]
    assert load_snapshot(snapshot.data).details()["context"] == notes
    assert "Shift &lt;bid&gt; threshold\n\nKeep plant commitments." in render_brief(
        snapshot
    )
    assert any(notes == item.value for item in app.text)
    assert "Download printable brief" in _download_labels(app)


@pytest.mark.parametrize(
    ("field", "value"),
    [("test_revision", 2), ("test_other_case", True), ("test_workspace", "two")],
)
def test_stale_download_depends_on_revision_case_and_workspace(field, value):
    app = _fresh_app()
    app.text_area(key="studio_brief_context").set_value("Frozen decision")
    app.button(key="studio_brief_freeze").click().run()
    frozen = app.session_state["studio_brief_frozen"]
    before = render_brief(frozen)
    app.session_state[field] = value
    app.run()
    assert not app.exception
    assert "Download frozen R01" in _download_labels(app)
    assert "Download printable brief" not in _download_labels(app)
    assert any("doesn't match" in warning.value for warning in app.warning)
    assert app.session_state["studio_brief_frozen"].data == frozen.data
    assert render_brief(app.session_state["studio_brief_frozen"]) == before
    if field == "test_other_case":
        assert any(item.value == "Gas engines / Reference" for item in app.text)
        assert any(item.value == "ccgt / reference" for item in app.text)
