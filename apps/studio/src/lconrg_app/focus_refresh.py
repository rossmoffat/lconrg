"""Native Streamlit facade for browser-bound refresh recovery."""

from dataclasses import dataclass

import streamlit as st

from .refresh_store import DraftStore, Ticket
from .revisions import Workspace

WORKSPACE_PARAM = "workspace"
MAX_CONTEXT_BYTES = 2 * 1024**2
_MAX_SLOT_BYTES = 48 * 1024**2
_TICKET_KEY = "_studio_refresh_ticket"
_CONTEXT_KEY = "_studio_refresh_saved_context"


@dataclass(frozen=True)
class RefreshCopy:
    """An independent workspace plus opaque app-supplied draft metadata."""

    workspace: Workspace
    context: bytes


@st.cache_resource(show_spinner=False)
def _store() -> DraftStore[RefreshCopy]:
    return DraftStore()


def _owner(store: DraftStore[RefreshCopy]) -> bytes | None:
    cookie = st.context.cookies.get("_streamlit_xsrf")
    if not isinstance(cookie, str):
        return None
    user = st.user
    subject = ""
    if user.get("is_logged_in") is True:
        value = user.get("sub")
        if not isinstance(value, str) or not value:
            return None
        issuer = user.get("iss", "")
        subject = f"{issuer}\0{value}"
    return store.owner_for(cookie, subject)


def forget_refresh_binding() -> None:
    """Discard this session's handle, leaving any existing saved record untouched."""
    st.session_state.pop(_TICKET_KEY, None)
    st.session_state.pop(_CONTEXT_KEY, None)


def load_refresh() -> RefreshCopy | None:
    """Restore by URL handle and native browser identity on a fresh session."""
    keys = st.query_params.get_all(WORKSPACE_PARAM)
    if len(keys) != 1:
        return None
    store = _store()
    owner = _owner(store)
    if owner is None or (found := store.read(owner, keys[0])) is None:
        return None
    fork = found.value.workspace.fork_for_refresh()
    st.session_state[_TICKET_KEY] = found.ticket
    st.session_state[_CONTEXT_KEY] = (fork, fork.revision_number, found.value.context)
    return RefreshCopy(fork, found.value.context)


def save_refresh(workspace: Workspace, context: bytes) -> str | None:
    """Commit a bounded autosave; return a user-facing result if available."""
    store = _store()
    owner = _owner(store)
    if owner is None:
        return None
    if len(context) > MAX_CONTEXT_BYTES:
        return "Draft too large to auto-save. Download it instead."
    ticket: Ticket | None = st.session_state.get(_TICKET_KEY)
    signature = (workspace, workspace.revision_number, context)
    if st.session_state.get(_CONTEXT_KEY) == signature and ticket is not None:
        if (saved := store.read(owner, ticket.workspace_id)) is not None:
            in_url = st.query_params.get(WORKSPACE_PARAM) == ticket.workspace_id
            if in_url or saved.ticket == ticket:
                if not in_url:
                    st.query_params[WORKSPACE_PARAM] = ticket.workspace_id
                return None
    weight = workspace.refresh_weight() + len(context)
    if weight > _MAX_SLOT_BYTES:
        return "Draft too large to auto-save. Download it instead."
    next_ticket = store.save(
        owner,
        RefreshCopy(workspace.fork_for_refresh(), context),
        weight,
        ticket,
    )
    st.session_state[_TICKET_KEY] = next_ticket
    st.session_state[_CONTEXT_KEY] = signature
    if st.query_params.get(WORKSPACE_PARAM) != next_ticket.workspace_id:
        st.query_params[WORKSPACE_PARAM] = next_ticket.workspace_id
    return "Draft saved"
