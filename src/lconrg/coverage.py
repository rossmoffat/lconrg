"""Contractual coverage and equity returns for supplied financing terms."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite, log1p
from typing import Literal

from .fx import _finite
from .returns import (
    CashTime,
    IRRResult,
    Schedule,
    _valid_time,
    _weight,
    _years,
    calculate_returns,
)

_RatioReason = Literal[
    "no_contractual_service", "after_maturity", "no_eligible_debt", "no_funded_capital"
]


@dataclass(frozen=True, slots=True)
class CoveragePeriod:
    """Supplied period cash and contractual debt service.

    Attributes
    ----------
    end : int or datetime.date
        Year or date to which the period amounts are assigned.
    cash_by_account : mapping of str to float
        Signed period cash before debt service. Include explicit zero
        amounts for eligible accounts with no cash. Exclude balances.
    principal_due, interest_due : float
        Nonnegative scheduled amounts on eligible debt. Supply explicit zero
        when nothing is due. Exclude arrears, default interest, fees and
        voluntary prepayment.
    service_paid : float or None, default None
        Nonnegative observed debt service for audit. None means unobserved.
    restricted_cash_balance : float or None, default None
        Nonnegative closing restricted cash balance for audit.
    """

    end: CashTime
    cash_by_account: Mapping[str, float]
    principal_due: float
    interest_due: float
    service_paid: float | None = None
    restricted_cash_balance: float | None = None


@dataclass(frozen=True, slots=True)
class CoverageRatio:
    """A ratio with its calculation basis and applicability.

    Attributes
    ----------
    numerator, denominator : float
        Amounts used for division in the same currency and units.
    value : float or None
        Ratio when applicable.
    reason : str or None
        Machine-readable reason when the ratio does not apply.
    """

    numerator: float
    denominator: float
    value: float | None
    reason: _RatioReason | None = None


@dataclass(frozen=True, slots=True)
class CoverageAuditRow:
    """Supplied amounts and the coverage trace at one period end.

    Attributes
    ----------
    end : int or datetime.date
        Supplied period end.
    cash_by_account : tuple of (str, float)
        Signed supplied accounts, including excluded accounts.
    principal_due, interest_due : float
        Components of the contractual DSCR denominator.
    service_paid, restricted_cash_balance : float or None
        Separate audit observations, if supplied.
    dscr : CoverageRatio
        Eligible CFADS over contractual principal and interest.
    in_loan_life : bool
        Whether the observation falls through inclusive maturity.
    discount_factor, discounted_cfads : float
        Coverage factor to valuation and resulting eligible CFADS PV.
    """

    end: CashTime
    cash_by_account: tuple[tuple[str, float], ...]
    principal_due: float
    interest_due: float
    service_paid: float | None
    restricted_cash_balance: float | None
    dscr: CoverageRatio
    in_loan_life: bool
    discount_factor: float
    discounted_cfads: float


@dataclass(frozen=True, slots=True)
class FinancingReturns:
    """Coverage, capital structure, equity returns and cash evidence.

    Attributes
    ----------
    llcr, plcr : CoverageRatio
        PV of eligible CFADS through maturity and project end, respectively,
        over valuation-date eligible debt.
    gearing : CoverageRatio
        Eligible debt over eligible debt plus contributed equity capital.
    equity_npv : float
        PV of signed equity cash at the equity discount rate.
    equity_irr : IRRResult
        Effective annual rate diagnostics. A scalar rate requires uniqueness.
    periods : tuple of CoverageAuditRow
        Observations ordered by period end.
    eligible_accounts : tuple of str
        Sorted accounts included in CFADS.
    """

    llcr: CoverageRatio
    plcr: CoverageRatio
    gearing: CoverageRatio
    equity_npv: float
    equity_irr: IRRResult
    periods: tuple[CoverageAuditRow, ...]
    eligible_accounts: tuple[str, ...]


def _amount(value: float, label: str) -> float:
    amount = _finite(value, label)
    if amount < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return amount


def _optional(value: float | None, label: str) -> float | None:
    return None if value is None else _amount(value, label)


def _matches(value: CashTime, valuation: CashTime) -> bool:
    return _valid_time(value) and type(value) is type(valuation)


def _in_window(when: CashTime, valuation: CashTime, end: CashTime) -> bool:
    return (
        _matches(when, valuation)
        and _years(valuation, when) > 0
        and _years(when, end) >= 0
    )


def _ratio(
    numerator: float, denominator: float, if_zero: _RatioReason
) -> CoverageRatio:
    if denominator == 0:
        return CoverageRatio(numerator, denominator, None, if_zero)
    value = numerator / denominator
    if not isfinite(value):
        raise ValueError("A financing ratio exceeds the supported numeric range.")
    return CoverageRatio(numerator, denominator, value)


def _account_names(accounts: Iterable[str]) -> tuple[str, ...]:
    if isinstance(accounts, str):
        raise ValueError("Supply account names as a collection.")
    names = tuple(accounts)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Account names must be nonblank strings.")
    if len(set(names)) != len(names):
        raise ValueError("Account names must be unique.")
    return tuple(sorted(names))


def _audit(
    period: CoveragePeriod,
    accounts: tuple[str, ...],
    valuation: CashTime,
    maturity: CashTime | None,
    log_rate: float,
) -> CoverageAuditRow:
    if not isinstance(period.cash_by_account, Mapping):
        raise ValueError("Period cash accounts must be a mapping.")
    supplied = dict(period.cash_by_account)
    if set(accounts).difference(supplied):
        raise ValueError(f"Missing eligible cash account at {period.end}.")
    cash = {name: _finite(supplied[name], name) for name in _account_names(supplied)}
    cfads = fsum(cash[name] for name in accounts)
    principal = _amount(period.principal_due, "Principal due")
    interest = _amount(period.interest_due, "Interest due")
    due = fsum((principal, interest))
    after_maturity = maturity is not None and _years(maturity, period.end) > 0
    in_loan_life = maturity is not None and not after_maturity
    if due and not in_loan_life:
        raise ValueError("Contractual debt service falls outside loan life.")
    power = -_years(valuation, period.end) * log_rate
    return CoverageAuditRow(
        end=period.end,
        cash_by_account=tuple(cash.items()),
        principal_due=principal,
        interest_due=interest,
        service_paid=_optional(period.service_paid, "Service paid"),
        restricted_cash_balance=_optional(
            period.restricted_cash_balance, "Restricted cash balance"
        ),
        dscr=_ratio(
            cfads, due, "after_maturity" if after_maturity else "no_contractual_service"
        ),
        in_loan_life=in_loan_life,
        discount_factor=_weight(1.0, power),
        discounted_cfads=_weight(cfads, power),
    )


def _audit_rows(
    periods: Iterable[CoveragePeriod],
    accounts: tuple[str, ...],
    valuation: CashTime,
    maturity: CashTime | None,
    project_end: CashTime,
    log_rate: float,
) -> tuple[CoverageAuditRow, ...]:
    rows = {}
    for period in periods:
        if not isinstance(period, CoveragePeriod):
            raise ValueError("Supply CoveragePeriod observations.")
        end = period.end
        if not _in_window(end, valuation, project_end):
            raise ValueError("Period ends must fall in (valuation, project_end].")
        if end in rows:
            raise ValueError("Period ends must be unique.")
        rows[end] = _audit(period, accounts, valuation, maturity, log_rate)
    if project_end not in rows:
        raise ValueError("Supply an explicit observation at project end.")
    if maturity is not None and maturity not in rows:
        raise ValueError("Supply an explicit observation at maturity.")
    return tuple(sorted(rows.values(), key=lambda row: _years(valuation, row.end)))


def calculate_financing_returns(
    periods: Iterable[CoveragePeriod],
    *,
    eligible_accounts: Iterable[str],
    valuation: CashTime,
    maturity: CashTime | None,
    project_end: CashTime,
    eligible_debt: float,
    equity_capital: float,
    coverage_discount_rate: float,
    equity_cash_flows: Schedule,
    equity_discount_rate: float,
) -> FinancingReturns:
    """Calculate contractual coverage and equity returns for a workbook case.

    Parameters
    ----------
    periods : iterable of CoveragePeriod
        Unique observations strictly after valuation through project end.
        Include observations at project end and maturity, if applicable.
        Supply the complete schedule
        needed for the analysis. Gaps are never filled.
    eligible_accounts : iterable of str
        One or more exact names in the agreed cash flow available for debt service
        (CFADS) definition. Include every eligible account in every period.
    valuation, project_end : int or datetime.date
        Common valuation and inclusive project end. Use integer calendar
        years or exact dates throughout. Dates use ACT/365F.
    maturity : int, datetime.date or None
        Inclusive contractual end after valuation and within project life.
        Use None when there is no loan window.
    eligible_debt, equity_capital : float
        Nonnegative eligible principal outstanding and contributed equity
        capital at valuation. Use the same debt perimeter for outstanding
        principal and contractual debt service.
    coverage_discount_rate, equity_discount_rate : float
        Effective annual fractions greater than -1, for coverage PV and
        equity NPV respectively. IRR uses the signed equity schedule alone.
    equity_cash_flows : mapping
        Signed investor cash by year or date. Contributions are negative
        and distributions and exit proceeds are positive. Aggregate cash
        at the same timestamp. Dates may precede valuation and must fall
        on or before project end.

    Returns
    -------
    FinancingReturns
        Ratios and their applicability, equity NPV and IRR diagnostics,
        and the period source and calculation trace.

    Raises
    ------
    ValueError
        If the timing, accounts, rates or amounts are invalid, or the
        result exceeds the supported numeric range.

    Notes
    -----
    Use one currency, unit and price basis with consistent discount rates.
    Actual payments, restricted balances and equity cash do not enter
    coverage. The calculator takes a debt snapshot and contractual service
    as supplied. It does not reconcile debt movements, arrears, recoveries,
    covenant tests or post-default financing terms.
    """
    if not _valid_time(valuation) or not _matches(project_end, valuation):
        raise ValueError("Use calendar years 1 to 9999 or exact dates for all timing.")
    if _years(valuation, project_end) <= 0:
        raise ValueError("Project end must follow valuation.")
    if maturity is not None and not _in_window(maturity, valuation, project_end):
        raise ValueError("Maturity must fall in (valuation, project_end].")
    debt = _amount(eligible_debt, "Eligible debt")
    capital = _amount(equity_capital, "Equity capital")
    if debt and maturity is None:
        raise ValueError("Eligible debt requires a contractual maturity.")

    rate = _finite(coverage_discount_rate, "Coverage discount rate")
    if rate <= -1:
        raise ValueError("Coverage discount rate must be greater than -100%.")
    log_rate = log1p(rate)
    if not isinstance(equity_cash_flows, Mapping):
        raise ValueError("Equity cash flows must be a mapping by year or date.")
    equity_schedule = dict(equity_cash_flows)
    equity = calculate_returns(
        equity_schedule, valuation=valuation, discount_rate=equity_discount_rate
    )
    if any(_years(project_end, when) > 0 for when in equity_schedule):
        raise ValueError("Equity cash falls after project end.")
    accounts = _account_names(eligible_accounts)
    if not accounts:
        raise ValueError("Specify at least one eligible cash account.")
    try:
        rows = _audit_rows(
            periods, accounts, valuation, maturity, project_end, log_rate
        )
        loan_pv = fsum(row.discounted_cfads for row in rows if row.in_loan_life)
        project_pv = fsum(row.discounted_cfads for row in rows)
        funded_capital = fsum((debt, capital))
    except OverflowError as exc:
        raise ValueError("Amounts exceed the supported numeric range.") from exc
    return FinancingReturns(
        llcr=_ratio(loan_pv, debt, "no_eligible_debt"),
        plcr=_ratio(project_pv, debt, "no_eligible_debt"),
        gearing=_ratio(debt, funded_capital, "no_funded_capital"),
        equity_npv=equity.npv,
        equity_irr=equity.irr,
        periods=rows,
        eligible_accounts=accounts,
    )
