"""Inspect the component payload and drive its real v2 event boundary in AppTest."""

import json
from uuid import uuid4


def studio_html(app):
    return "\n".join(node.value for node in app.get("html"))


def focus_data(app):
    widgets = app.get("bidi_component")
    return json.loads(widgets[0].proto.json) if widgets else {}


def studio_quotes(app):
    return [
        (
            q["label"],
            f"£{q['value']:,.2f}/{q['unit'].removeprefix('£/')}"
            if q["value"] is not None
            else "Not available",
        )
        for q in focus_data(app).get("quotes", [])
    ]


def quote_values(app):
    return [value for _, value in studio_quotes(app)]


def action(app, kind, **fields):
    # AppTest doesn't execute JavaScript. Send the same wire event as the
    # browser; Playwright separately checks the actual shadow DOM and UI.
    component = app.get("bidi_component")[0].proto
    state = app._tree.get_widget_states()
    payload = dict(nonce=uuid4().hex, context=focus_data(app)["context"], kind=kind)
    payload.update(fields)
    state.widgets.add(
        id=f"$$STREAMLIT_INTERNAL_KEY_{component.id}__events",
        json_trigger_value=json.dumps([{"event": "action", "value": payload}]),
    )
    return app._run(state)
