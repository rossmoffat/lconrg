"""Reconcile settled cash by entity, account and currency."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from numbers import Integral

from .dated import _require_date
from .fx import _require_currency


def _require_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a nonempty string without outer whitespace.")


def _minor_units(value: int, label: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer number of minor units.")
    return int(value)


@dataclass(frozen=True, order=True, slots=True)
class CashAccount:
    """Identify a cash account by entity, account ID and GBP, EUR or USD currency."""

    entity_id: str
    account_id: str
    currency: str

    def __post_init__(self) -> None:
        """Validate the account dimensions."""
        _require_id(self.entity_id, "Entity ID")
        _require_id(self.account_id, "Account ID")
        _require_currency(self.currency)


@dataclass(frozen=True, slots=True)
class CashPosting:
    """A signed nominal cash movement in the account's minor units on settlement."""

    posting_id: str
    account: CashAccount
    on: date
    amount_minor: int
    accrual_id: str | None = None
    transfer_id: str | None = None

    def __post_init__(self) -> None:
        """Validate a posting and its optional accrual or transfer reference."""
        _require_id(self.posting_id, "Posting ID")
        if not isinstance(self.account, CashAccount):
            raise ValueError("Posting account must be a CashAccount.")
        _require_date(self.on, "Settlement date")
        amount = _minor_units(self.amount_minor, "Posting amount")
        if amount == 0:
            raise ValueError("Posting amount must be nonzero.")
        object.__setattr__(self, "amount_minor", amount)
        if self.accrual_id is not None:
            _require_id(self.accrual_id, "Accrual ID")
        if self.transfer_id is not None:
            _require_id(self.transfer_id, "Transfer ID")
            if self.accrual_id is not None:
                raise ValueError("A transfer cannot settle an accrued line.")


@dataclass(frozen=True, slots=True)
class CashBalance:
    """Opening balance and gross settled cash movements in native minor units."""

    account: CashAccount
    opening_minor: int
    receipts_minor: int
    payments_minor: int

    @property
    def closing_minor(self) -> int:
        """Return opening plus gross receipts less gross payments."""
        return self.opening_minor + self.receipts_minor - self.payments_minor


def _validate_transfers(transfers: Mapping[str, list[CashPosting]]) -> None:
    for transfer_id, legs in transfers.items():
        if len(legs) != 2:
            raise ValueError(f"Transfer {transfer_id!r} must have exactly two legs.")
        first, second = legs
        if (
            first.account == second.account
            or first.on != second.on
            or (first.amount_minor > 0) == (second.amount_minor > 0)
        ):
            raise ValueError(
                f"Transfer {transfer_id!r} requires opposite signs, "
                "distinct accounts and one settlement date."
            )
        if (
            first.account.currency == second.account.currency
            and first.amount_minor != -second.amount_minor
        ):
            raise ValueError(
                f"Same-currency transfer {transfer_id!r} does not balance."
            )


def reconcile_cash(
    opening_balances: Mapping[CashAccount, int],
    postings: Iterable[CashPosting],
    *,
    start: date,
    end: date,
) -> tuple[CashBalance, ...]:
    """Reconcile a complete inclusive settlement period in native minor units.

    Declare an opening balance for each account, including zero-balance accounts.
    Posting IDs and transfer IDs identify movements within the supplied period.
    Each entity's accrual ID may be settled once in the supplied postings.
    Cross-currency transfers use both supplied executed amounts.
    Return every declared account ordered by entity, account ID and currency.
    """
    _require_date(start, "Period start")
    _require_date(end, "Period end")
    if end < start:
        raise ValueError("Period end precedes period start.")

    openings = {}
    for account, amount in opening_balances.items():
        if not isinstance(account, CashAccount):
            raise ValueError("Opening balance keys must be CashAccount objects.")
        openings[account] = _minor_units(amount, "Opening balance")

    entries = tuple(postings)
    _validate_postings(entries, openings, start, end)

    receipts: Counter[CashAccount] = Counter()
    payments: Counter[CashAccount] = Counter()
    for posting in entries:
        if posting.amount_minor > 0:
            receipts[posting.account] += posting.amount_minor
        else:
            payments[posting.account] -= posting.amount_minor

    return tuple(
        CashBalance(account, openings[account], receipts[account], payments[account])
        for account in sorted(openings)
    )


def _validate_postings(
    postings: tuple[CashPosting, ...],
    openings: Mapping[CashAccount, int],
    start: date,
    end: date,
) -> None:
    posting_ids: set[str] = set()
    settlements: set[tuple[str, str]] = set()
    transfers: defaultdict[str, list[CashPosting]] = defaultdict(list)
    for posting in postings:
        if posting.posting_id in posting_ids:
            raise ValueError(f"Duplicate posting ID {posting.posting_id!r}.")
        posting_ids.add(posting.posting_id)
        if posting.account not in openings:
            raise ValueError(f"No opening balance for posting {posting.posting_id!r}.")
        if not start <= posting.on <= end:
            raise ValueError(f"Posting {posting.posting_id!r} is outside the period.")
        if posting.accrual_id is not None:
            settlement = (posting.account.entity_id, posting.accrual_id)
            if settlement in settlements:
                raise ValueError(
                    f"Duplicate settlement of accrual {posting.accrual_id!r} "
                    f"for entity {posting.account.entity_id!r}."
                )
            settlements.add(settlement)
        if posting.transfer_id is not None:
            transfers[posting.transfer_id].append(posting)
    _validate_transfers(transfers)
