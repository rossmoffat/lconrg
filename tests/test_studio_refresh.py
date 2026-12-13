"""Browser-owner boundaries, bounded lifetime and checkpoint recovery."""

import pytest

from lconrg_app.focus_examples import CCGT, ENGINES, REFERENCE, example_portfolio
from lconrg_app.portfolio import CaseKey
from lconrg_app.refresh_store import DraftStore, browser_token
from lconrg_app.revisions import LoadShift, PriceShift, Workspace

TOKEN = bytes(range(16))
KEY = CaseKey(CCGT, REFERENCE)


def _masked(token, mask):
    return (
        f"2|{mask.hex()}|"
        f"{bytes(value ^ mask[i % 4] for i, value in enumerate(token)).hex()}|1234"
    )


def test_masked_xsrf_cookie_can_rotate_without_changing_owner():
    first, next_value = (_masked(TOKEN, seed) for seed in (b"abcd", b"9876"))
    assert first != next_value
    assert browser_token(first) == browser_token(next_value) == TOKEN
    assert browser_token(TOKEN.hex()) == TOKEN
    assert not any(
        browser_token(value)
        for value in (
            "",
            "2|00|00|0",
            "2|abcdef00|" + "z" * 32 + "|23",
            "x" * 32,
        )
    )
    store = DraftStore[bytes]()
    owner = store.owner_for(first, "issuer:user")
    assert owner is not None
    assert store.owner_for(next_value, "issuer:user") == owner
    assert store.owner_for(next_value, "issuer:different-user") != owner


def test_copied_workspace_id_does_not_read_or_overwrite_another_browser():
    store = DraftStore[bytes]()
    alice = store.owner_for(TOKEN.hex())
    bob = store.owner_for(bytes(reversed(TOKEN)).hex())
    assert alice is not None and bob is not None
    first = store.save(alice, b"alice-revision", 20)
    assert len(first.workspace_id) == 32 and "alice" not in first.workspace_id
    assert store.read(bob, first.workspace_id) is None
    other = store.save(bob, b"bob-revision", 20, first)
    assert other.workspace_id != first.workspace_id
    assert store.read(alice, first.workspace_id).value == b"alice-revision"


def test_stale_write_forks_and_exact_write_replaces_atomically():
    store = DraftStore[bytes]()
    owner = b"one-browser"
    first = store.save(owner, b"opening", 20)
    changed = store.save(owner, b"gas", 20, first)
    stale = store.save(owner, b"load", 20, first)
    assert changed.workspace_id == first.workspace_id
    assert changed.generation == 2
    assert stale.workspace_id != changed.workspace_id
    assert store.read(owner, changed.workspace_id).value == b"gas"
    assert store.read(owner, stale.workspace_id).value == b"load"


def test_budget_owner_limit_and_idle_expiry():
    now = 0.0
    store = DraftStore[bytes](
        ttl_s=60, max_bytes=10, max_per_owner=2, clock=lambda: now
    )
    first = store.save(b"A", b"first", 3)
    second = store.save(b"A", b"second", 3)
    third = store.save(b"A", b"third", 3)
    assert store.read(b"A", first.workspace_id) is None
    store.save(b"B", b"other", 5)
    assert store.read(b"A", second.workspace_id) is None
    assert store.read(b"A", third.workspace_id) is not None
    now = 60
    assert store.read(b"A", third.workspace_id) is None
    with pytest.raises(ValueError, match="budget"):
        store.save(b"A", b"too-large", 11)


def test_refresh_fork_holds_exact_revisions_and_undo_is_isolated():
    original = Workspace(example_portfolio(), fuelled_technologies={CCGT, ENGINES})
    assert original.apply(PriceShift(REFERENCE, "gas", 1.20))
    original.rebase()
    assert original.apply(LoadShift(KEY, 0.90))
    point = original.current.cases[KEY].result.lcoe_gbp_per_mwh
    locked_revision = original.pricing_baseline.number
    fork = original.fork_for_refresh()
    assert fork.revision_number == original.revision_number
    assert fork.pricing_baseline.number == locked_revision
    assert fork.current.cases[KEY].result.lcoe_gbp_per_mwh == point
    assert fork.undo() and original.revision_number == 3
    assert fork.current.cases[KEY].result.lcoe_gbp_per_mwh != point
    assert fork.undo() and fork.pricing_baseline.number == 0
    fork.reset()
    assert original.pricing_baseline.number == locked_revision
    assert original.current.cases[KEY].result.lcoe_gbp_per_mwh == point
    assert fork.refresh_weight() > 0


def test_native_owner_handles_missing_anonymous_login_flag(monkeypatch):
    from types import SimpleNamespace

    from lconrg_app import focus_refresh as app

    stub = SimpleNamespace(
        context=SimpleNamespace(cookies={"_streamlit_xsrf": TOKEN.hex()}),
        user={},
    )
    monkeypatch.setattr(app, "st", stub)
    store = DraftStore()
    anonymous = app._owner(store)
    assert anonymous is not None
    stub.user = {"is_logged_in": True, "iss": "https://issuer.invalid", "sub": "user"}
    assert app._owner(store) not in {anonymous, None}
    stub.user = {"is_logged_in": True}
    assert app._owner(store) is None
