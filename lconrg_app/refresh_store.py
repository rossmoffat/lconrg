"""Bounded process-local autosaves scoped to a browser and an opaque link."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest, digest
from re import compile as pattern
from secrets import token_bytes, token_urlsafe
from threading import Lock
from time import monotonic
from typing import Generic, TypeVar

_T = TypeVar("_T")
_WORKSPACE_ID = pattern(r"[A-Za-z0-9_-]{32}")
_HEX = pattern(r"[0-9A-Fa-f]+")


def browser_token(cookie: str) -> bytes | None:
    """Recover the stable token from a bounded Streamlit XSRF cookie shape."""
    value = cookie.strip("\"'") if isinstance(cookie, str) else ""
    if len(value) == 32 and _HEX.fullmatch(value):
        return bytes.fromhex(value)
    if len(value) > 68:
        return None
    fields = value.split("|")
    if len(fields) != 4 or fields[0] != "2":
        return None
    mask, masked, stamp = fields[1:]
    if (
        len(mask) != 8
        or len(masked) != 32
        or not _HEX.fullmatch(mask)
        or not _HEX.fullmatch(masked)
        or not stamp.isascii()
        or not stamp.isdecimal()
    ):
        return None
    mask_bytes = bytes.fromhex(mask)
    return bytes(
        value ^ mask_bytes[i % 4] for i, value in enumerate(bytes.fromhex(masked))
    )


@dataclass(frozen=True)
class Ticket:
    """A local session's checked-out autosave slot and its write generation."""

    workspace_id: str
    generation: int


@dataclass(frozen=True)
class Entry(Generic[_T]):
    """Keep a single immutable draft value and its expiry metadata."""

    ticket: Ticket
    value: _T
    owner: bytes
    weight: int
    last_used: float


class DraftStore(Generic[_T]):
    """Store bounded, owner-bound drafts in one server process, never on disk."""

    def __init__(
        self,
        *,
        ttl_s: float = 6 * 3600,
        max_entries: int = 128,
        max_bytes: int = 128 * 1024**2,
        max_per_owner: int = 12,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        """Allocate an isolated thread-safe cache with idle expiration."""
        if min(ttl_s, max_entries, max_bytes, max_per_owner) <= 0:
            raise ValueError("Refresh store limits must be positive.")
        self._ttl_s, self._cap, self._budget = ttl_s, max_entries, max_bytes
        self._max_per_owner = max_per_owner
        self._clock = clock
        self._items: OrderedDict[str, Entry[_T]] = OrderedDict()
        self._size = 0
        self._secret = token_bytes(32)
        self._lock = Lock()

    def owner_for(self, cookie: str, identity: str = "") -> bytes | None:
        """Bind an installed XSRF token and optional login identity to this process."""
        value = browser_token(cookie)
        if value is None or len(identity) > 1024:
            return None
        identity_hash = sha256(identity.encode("utf-8")).digest()
        return digest(
            self._secret, b"lconrg-refresh-1\0" + value + identity_hash, "sha256"
        )

    def _discard(self, key: str) -> None:
        self._size -= self._items.pop(key).weight

    def _expire(self, now: float) -> None:
        while self._items:
            oldest = next(iter(self._items.values()))
            if now - oldest.last_used < self._ttl_s:
                break
            self._discard(oldest.ticket.workspace_id)

    def read(self, owner: bytes, workspace_id: str) -> Entry[_T] | None:
        """Read an authorised slot without disclosing whether another owner has it."""
        if not _WORKSPACE_ID.fullmatch(workspace_id):
            return None
        with self._lock:
            now = self._clock()
            self._expire(now)
            current = self._items.get(workspace_id)
            if current is None or not compare_digest(current.owner, owner):
                return None
            read = Entry(
                current.ticket, current.value, current.owner, current.weight, now
            )
            self._items[workspace_id] = read
            self._items.move_to_end(workspace_id)
            return read

    def _insert(self, entry: Entry[_T]) -> Entry[_T]:
        self._items[entry.ticket.workspace_id] = entry
        self._size += entry.weight
        owned = [
            key
            for key, existing in self._items.items()
            if compare_digest(existing.owner, entry.owner)
        ]
        for key in owned[: -self._max_per_owner]:
            self._discard(key)
        while len(self._items) > self._cap or self._size > self._budget:
            self._discard(next(iter(self._items)))
        return entry

    def save(
        self,
        owner: bytes,
        value: _T,
        weight: int,
        previous: Ticket | None = None,
    ) -> Ticket:
        """Publish one atomic version; a stale tab gets a separate workspace link."""
        if not 0 < weight <= self._budget:
            raise ValueError("Draft exceeds the refresh-store budget.")
        with self._lock:
            now = self._clock()
            self._expire(now)
            existing = (
                self._items.get(previous.workspace_id) if previous is not None else None
            )
            if (
                existing is not None
                and previous == existing.ticket
                and compare_digest(existing.owner, owner)
            ):
                self._discard(existing.ticket.workspace_id)
                ticket = Ticket(
                    existing.ticket.workspace_id, existing.ticket.generation + 1
                )
            else:
                key = token_urlsafe(24)
                while key in self._items:
                    key = token_urlsafe(24)
                ticket = Ticket(key, 1)
            return self._insert(Entry(ticket, value, owner, weight, now)).ticket
