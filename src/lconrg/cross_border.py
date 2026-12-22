"""Project cash, debt hedges and dividend restrictions for one company."""

from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass, replace
from datetime import date
from decimal import Decimal
from fractions import Fraction

from .cash import _minor_units
from .dated import _require_date
from .debt import DebtPeriod, _round_minor
from .fx import FxQuote

_WithholdingRate = Decimal | float | int


def _nonnegative_minor(value: int, label: str) -> int:
    amount = _minor_units(value, label)
    if amount < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return amount


def _withholding_rate(value: _WithholdingRate) -> Fraction:
    message = "Dividend withholding rate must be a finite decimal from zero to one."
    if isinstance(value, bool) or not isinstance(value, (Decimal, float, int)):
        raise ValueError(message)
    try:
        rate = Fraction(str(value))
    except ValueError as exc:
        raise ValueError(message) from exc
    if not 0 <= rate <= 1:
        raise ValueError(message)
    return rate


def _validate_debt(debt: DebtPeriod) -> DebtPeriod:
    if not isinstance(debt, DebtPeriod):
        raise ValueError("Debt settlement requires a DebtPeriod.")
    _require_date(debt.start, "Debt period start")
    _require_date(debt.end, "Debt period end")
    if debt.end <= debt.start:
        raise ValueError("Debt period end must follow its start.")
    debt = replace(
        debt,
        opening_minor=_nonnegative_minor(debt.opening_minor, "Opening debt"),
        draws_minor=_nonnegative_minor(debt.draws_minor, "Debt draws"),
        capitalised_interest_minor=_nonnegative_minor(
            debt.capitalised_interest_minor, "Capitalised interest"
        ),
        cash_interest_minor=_nonnegative_minor(
            debt.cash_interest_minor, "Cash interest"
        ),
        scheduled_principal_minor=_nonnegative_minor(
            debt.scheduled_principal_minor, "Scheduled principal"
        ),
        balloon_minor=_nonnegative_minor(debt.balloon_minor, "Balloon principal"),
        upfront_fee_minor=_nonnegative_minor(debt.upfront_fee_minor, "Upfront fee"),
        commitment_fee_minor=_nonnegative_minor(
            debt.commitment_fee_minor, "Commitment fee"
        ),
        cash_fees_minor=_nonnegative_minor(debt.cash_fees_minor, "Cash fees"),
        undrawn_minor=_nonnegative_minor(debt.undrawn_minor, "Undrawn commitment"),
        refinancing_draws_minor=_nonnegative_minor(
            debt.refinancing_draws_minor, "Refinancing draws"
        ),
        prepayments_minor=_nonnegative_minor(
            debt.prepayments_minor, "Debt prepayments"
        ),
        refinancing_repayments_minor=_nonnegative_minor(
            debt.refinancing_repayments_minor, "Refinancing repayments"
        ),
    )
    if (
        debt.draws_minor
        or debt.capitalised_interest_minor
        or debt.refinancing_draws_minor
        or debt.refinancing_repayments_minor
    ):
        raise ValueError("Debt draws, capitalisation and refinancing are unsupported.")
    if debt.closing_minor < 0:
        raise ValueError("Principal repayment exceeds opening debt.")
    return debt


def _debt_service(debt: DebtPeriod) -> int:
    return (
        debt.principal_repaid_minor
        + debt.cash_interest_minor
        + debt.upfront_fee_minor
        + debt.commitment_fee_minor
        + debt.cash_fees_minor
    )


def _currency_pair(quote: FxQuote) -> tuple[str, str]:
    return quote.source, quote.target


def _fx_rate(quote: FxQuote) -> Fraction:
    return Fraction(str(quote.rate))


@dataclass(frozen=True, slots=True)
class FxForward:
    """Physical purchase of debt currency, at a debt-to-functional FX quote."""

    debt_currency_minor: int
    quote: FxQuote

    def __post_init__(self) -> None:
        """Require a positive purchase and a dated contract rate."""
        amount = _minor_units(self.debt_currency_minor, "FX forward purchase")
        if amount <= 0:
            raise ValueError("FX forward purchase must be positive.")
        if not isinstance(self.quote, FxQuote):
            raise ValueError("FX forward requires an FxQuote.")
        object.__setattr__(self, "debt_currency_minor", amount)


def _forward_purchase(forward: FxForward | None, spot: FxQuote) -> int:
    if forward is None:
        return 0
    if not isinstance(forward, FxForward):
        raise ValueError("FX forward must be an FxForward.")
    if forward.quote.on != spot.on or _currency_pair(forward.quote) != _currency_pair(
        spot
    ):
        raise ValueError("FX forward must match the closing spot date and direction.")
    return forward.debt_currency_minor


@dataclass(frozen=True, slots=True)
class CrossBorderPeriod:
    """Contractual inputs for one interval, with settlement at the debt close.

    The spot source is the debt currency, the target is functional currency.
    Interest swap cash is in debt currency, positive for receipt. Operating
    and collateral cash are in functional currency, positive for inflow or
    collateral return. The trapped cash floor and repatriation limit apply
    to gross distributions. Withholding is an externally supplied decimal.
    """

    debt: DebtPeriod
    spot: FxQuote
    operating_cash_minor: int
    _: KW_ONLY
    interest_swap_minor: int = 0
    fx_forward: FxForward | None = None
    collateral_cash_minor: int = 0
    trapped_cash_floor_minor: int = 0
    dividend_request_minor: int = 0
    repatriation_limit_minor: int | None = None
    dividend_withholding_rate: _WithholdingRate = 0

    def __post_init__(self) -> None:
        """Validate the existing debt, settlement date and permitted cash legs."""
        debt = _validate_debt(self.debt)
        if not isinstance(self.spot, FxQuote) or self.spot.on != debt.end:
            raise ValueError("Closing spot requires an FxQuote on the debt end date.")
        object.__setattr__(self, "debt", debt)
        for name in (
            "operating_cash_minor",
            "interest_swap_minor",
            "collateral_cash_minor",
        ):
            object.__setattr__(self, name, _minor_units(getattr(self, name), name))
        for name in ("trapped_cash_floor_minor", "dividend_request_minor"):
            object.__setattr__(
                self, name, _nonnegative_minor(getattr(self, name), name)
            )
        if self.repatriation_limit_minor is not None:
            limit = _nonnegative_minor(
                self.repatriation_limit_minor, "Repatriation limit"
            )
            object.__setattr__(self, "repatriation_limit_minor", limit)
        _withholding_rate(self.dividend_withholding_rate)
        forward = _forward_purchase(self.fx_forward, self.spot)
        if self.interest_swap_minor + forward > _debt_service(debt):
            raise ValueError("Swap receipt and FX forward exceed debt service.")


@dataclass(frozen=True, slots=True)
class CrossBorderSettlement:
    """One company's projected settlement in nominal minor units.

    Cash values are functional currency except fields explicitly marked debt
    currency and the native interest swap and debt schedule in ``period``.
    Amounts paid are positive. A positive noncash FX expense is a loss.
    """

    period: CrossBorderPeriod
    opening_spot: FxQuote
    opening_cash_minor: int
    opening_collateral_minor: int
    forward_debt_currency_minor: int
    spot_debt_currency_minor: int
    forward_cash_minor: int
    spot_cash_minor: int
    unhedged_debt_service_minor: int
    swap_adjusted_spot_debt_service_minor: int
    noncash_fx_expense_minor: int

    @property
    def on(self) -> date:
        """Return the common cash settlement and balance sheet date."""
        return self.period.debt.end

    @property
    def debt_currency(self) -> str:
        """Return the currency of the debt, swap and hedge purchase amounts."""
        return self.period.spot.source

    @property
    def functional_currency(self) -> str:
        """Return the currency used for project cash and remeasurement."""
        return self.period.spot.target

    @property
    def debt_service_cash_minor(self) -> int:
        """Return the functional currency cost of supplying debt and swap cash."""
        return self.forward_cash_minor + self.spot_cash_minor

    @property
    def cash_before_dividends_minor(self) -> int:
        """Return projected functional cash after operating, debt and hedge cash."""
        return (
            self.opening_cash_minor
            + self.period.operating_cash_minor
            - self.debt_service_cash_minor
            + self.period.collateral_cash_minor
        )

    @property
    def closing_collateral_minor(self) -> int:
        """Return functional cash collateral held outside the project cash balance."""
        return self.opening_collateral_minor - self.period.collateral_cash_minor

    @property
    def trapped_cash_minor(self) -> int:
        """Return available cash retained to meet the dividend-only floor."""
        return min(
            max(0, self.cash_before_dividends_minor),
            self.period.trapped_cash_floor_minor,
        )

    @property
    def _capped_dividend_minor(self) -> int:
        limit = self.period.repatriation_limit_minor
        request = self.period.dividend_request_minor
        return request if limit is None else min(request, limit)

    @property
    def gross_dividend_minor(self) -> int:
        """Return gross distribution within the cap and cash above the floor."""
        distributable = max(
            0, self.cash_before_dividends_minor - self.trapped_cash_minor
        )
        return min(self._capped_dividend_minor, distributable)

    @property
    def dividend_restricted_by_limit_minor(self) -> int:
        """Return requested gross dividend removed by the repatriation limit."""
        return self.period.dividend_request_minor - self._capped_dividend_minor

    @property
    def dividend_unfunded_minor(self) -> int:
        """Return the capped request for which the project lacks cash."""
        return max(
            0, self._capped_dividend_minor - max(0, self.cash_before_dividends_minor)
        )

    @property
    def dividend_restricted_by_trapped_cash_minor(self) -> int:
        """Return the capped cash-backed request blocked by the floor."""
        return (
            self._capped_dividend_minor
            - self.dividend_unfunded_minor
            - self.gross_dividend_minor
        )

    @property
    def dividend_withholding_minor(self) -> int:
        """Return immediate withholding on the funded gross dividend."""
        return _round_minor(
            self.gross_dividend_minor
            * _withholding_rate(self.period.dividend_withholding_rate)
        )

    @property
    def net_dividend_minor(self) -> int:
        """Return the amount remitted to the owner after withholding."""
        return self.gross_dividend_minor - self.dividend_withholding_minor

    @property
    def closing_cash_minor(self) -> int:
        """Return projected cash including any carried forward liquidity deficit."""
        return self.cash_before_dividends_minor - self.gross_dividend_minor

    @property
    def funding_shortfall_minor(self) -> int:
        """Return the liquidity required to cover a negative projected close."""
        return max(0, -self.closing_cash_minor)


def _settlement(
    period: CrossBorderPeriod,
    opening_spot: FxQuote,
    opening_cash_minor: int,
    opening_collateral_minor: int,
) -> CrossBorderSettlement:
    gross_debt = _debt_service(period.debt)
    net_debt = gross_debt - period.interest_swap_minor
    spot_rate = _fx_rate(period.spot)
    forward = period.fx_forward
    forward_purchase = forward.debt_currency_minor if forward is not None else 0
    forward_cash = (
        _round_minor(forward_purchase * _fx_rate(forward.quote))
        if forward is not None
        else 0
    )
    spot_purchase = net_debt - forward_purchase
    fx_change = period.debt.opening_minor * (spot_rate - _fx_rate(opening_spot))
    return CrossBorderSettlement(
        period=period,
        opening_spot=opening_spot,
        opening_cash_minor=opening_cash_minor,
        opening_collateral_minor=opening_collateral_minor,
        forward_debt_currency_minor=forward_purchase,
        spot_debt_currency_minor=spot_purchase,
        forward_cash_minor=forward_cash,
        spot_cash_minor=_round_minor(spot_purchase * spot_rate),
        unhedged_debt_service_minor=_round_minor(gross_debt * spot_rate),
        swap_adjusted_spot_debt_service_minor=_round_minor(net_debt * spot_rate),
        noncash_fx_expense_minor=(
            _round_minor(fx_change) if fx_change >= 0 else -_round_minor(-fx_change)
        ),
    )


def settle_cross_border(
    periods: Iterable[CrossBorderPeriod],
    *,
    opening_spot: FxQuote,
    opening_debt_minor: int,
    opening_cash_minor: int = 0,
    opening_collateral_minor: int = 0,
) -> tuple[CrossBorderSettlement, ...]:
    """Project cash for one company with an existing foreign-currency facility.

    Supply consecutive periods and exact-date quotes in one debt-to-functional
    currency direction. Round each FX purchase and the withholding and noncash
    FX amounts to the nearest minor unit, with ties away from zero. A liquidity
    deficit carries forward as signed projected cash and blocks distribution
    until covered. Debt and hedge cash remain due as scheduled.
    """
    if not isinstance(opening_spot, FxQuote):
        raise ValueError("Opening spot requires an FxQuote.")
    debt = _nonnegative_minor(opening_debt_minor, "Opening debt")
    cash = _minor_units(opening_cash_minor, "Opening cash")
    collateral = _nonnegative_minor(opening_collateral_minor, "Opening collateral")
    spot = opening_spot
    settled = []
    for period in periods:
        if not isinstance(period, CrossBorderPeriod):
            raise ValueError("Cross-border settlement requires CrossBorderPeriod rows.")
        if period.debt.start != spot.on or period.debt.opening_minor != debt:
            raise ValueError(
                "Debt period must start at the preceding date and balance."
            )
        if _currency_pair(period.spot) != _currency_pair(spot):
            raise ValueError(
                "Spot quote direction must match the opening currency pair."
            )
        if period.collateral_cash_minor > collateral:
            raise ValueError(
                "Collateral return exceeds the opening collateral balance."
            )
        row = _settlement(period, spot, cash, collateral)
        settled.append(row)
        debt = period.debt.closing_minor
        cash = row.closing_cash_minor
        collateral = row.closing_collateral_minor
        spot = period.spot
    return tuple(settled)
