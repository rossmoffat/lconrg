"""Irish trading corporation tax for the bounded 2025–26 profile."""

from datetime import date, timedelta
from fractions import Fraction

from .cash import CashAccount, CashPosting, _require_id
from .dated import _require_date
from .tax import (
    IrishInterestLimit,
    IrishPlantAllowanceRow,
    IrishPlantAsset,
    IrishTaxCase,
    IrishTaxPaymentPlan,
    IrishTaxPeriod,
    IrishTaxScope,
    TaxFinancialYear,
    TaxInterestRow,
    TaxLoss,
    TaxPeriodResult,
    TaxSchedule,
    _accrual_totals,
    _apply_losses,
    _nonnegative,
    _pence,
    _unique,
)
from .tax_cash import TaxCashAdjustment, TaxReturnCash, _month_start
from .tax_ie_cash import (
    IE_TAX_END,
    IE_TAX_START,
    IrishInterestWithholding,
    IrishVAT,
    IrishWithholding,
    _irish_vat_cash,
)

_RULE_ID = "ie-ct-2025-26-v1"
_SMALL_COMPANY_CT = 20_000_000
_INTEREST_DE_MINIMIS = 300_000_000
_ALLOWANCE_YEARS = 8


def _validate_period(period: IrishTaxPeriod, year: int, sources: set[str]) -> None:
    if not isinstance(period, IrishTaxPeriod):
        raise ValueError("Irish tax requires Irish accounting periods.")
    _require_id(period.period_id, "Irish tax period ID")
    _require_date(period.start, "Irish tax period start")
    _require_date(period.end, "Irish tax period end")
    if not IE_TAX_START <= period.start <= period.end <= IE_TAX_END:
        raise ValueError("Period is outside the dated 2025–26 Irish tax profile.")
    if period.start != date(year, 1, 1) or period.end != date(year, 12, 31):
        raise ValueError("Irish tax periods must be consecutive full calendar years.")
    for line in (*period.operating, *period.finance):
        if not period.start <= line.on <= period.end:
            raise ValueError(
                "Irish tax accrual must fall within its accounting period."
            )
        _unique(sources, line.source_id, "tax source ID")


def _irish_interest(
    debit: int, opening: int, operating: int, determination: IrishInterestLimit
) -> TaxInterestRow:
    if opening:
        raise ValueError(
            "Later periods with Irish restricted interest are outside this profile."
        )
    if not isinstance(determination, IrishInterestLimit):
        raise ValueError("Irish finance requires its own dated Part 35D determination.")
    if determination.treatment == "de_minimis":
        if debit > _INTEREST_DE_MINIMIS:
            raise ValueError("Irish de minimis treatment requires no more than EUR 3m.")
        return TaxInterestRow(debit, 0, 0, 0)
    if debit <= _INTEREST_DE_MINIMIS or determination.tax_ebitda_minor is None:
        raise ValueError(
            "Ordinary Irish ILR requires debit above EUR 3m and tax EBITDA."
        )
    if determination.tax_ebitda_minor != max(0, operating):
        raise ValueError(
            "Irish tax EBITDA must reconcile to the supported trade bridge."
        )
    # Round the maximum deductible whole cents down, preserving the restriction.
    capacity = determination.tax_ebitda_minor * 3 // 10
    return TaxInterestRow(debit, 0, max(0, debit - capacity), 0)


def _cumulative_plant_allowance(asset: IrishPlantAsset, year: int) -> int:
    years_in_use = min(_ALLOWANCE_YEARS, max(0, year - asset.first_in_use_on.year + 1))
    return _pence(
        Fraction(asset.qualifying_cost_minor * years_in_use, _ALLOWANCE_YEARS)
    )


def _validate_plant(case: IrishTaxCase, sources: set[str]) -> None:
    asset_ids: set[str] = set()
    first_year = case.periods[0].start.year
    for asset in case.plant_assets:
        if not isinstance(asset, IrishPlantAsset):
            raise ValueError("Irish allowances require Irish ordinary plant inputs.")
        _unique(asset_ids, asset.asset_id, "Irish plant asset ID")
        _unique(sources, asset.source_id, "tax source ID")
        if (
            not asset.expenditure_on <= case.periods[-1].end
            or asset.first_in_use_on > IE_TAX_END
        ):
            raise ValueError(
                "Irish plant expenditure or first use is outside the profile."
            )
        if asset.opening_claimed_minor != _cumulative_plant_allowance(
            asset, first_year - 1
        ):
            raise ValueError(
                "Opening Irish plant claims must match the ordinary allowance history."
            )


def _plant_rows(
    case: IrishTaxCase, period: IrishTaxPeriod
) -> tuple[IrishPlantAllowanceRow, ...]:
    rows = []
    for asset in case.plant_assets:
        if asset.expenditure_on > period.end:
            continue
        cost = asset.qualifying_cost_minor
        opening_cost = cost if asset.expenditure_on < period.start else 0
        opening_claimed = _cumulative_plant_allowance(asset, period.start.year - 1)
        closing_claimed = _cumulative_plant_allowance(asset, period.end.year)
        rows.append(
            IrishPlantAllowanceRow(
                asset,
                opening_cost,
                cost - opening_cost,
                cost,
                opening_claimed,
                closing_claimed - opening_claimed,
                closing_claimed,
            )
        )
    return tuple(rows)


def _due_dates(period: IrishTaxPeriod) -> tuple[date, date]:
    day = period.end - timedelta(days=31)
    return min(day, day.replace(day=23)), _month_start(period.end, 9).replace(day=23)


def _payment_dates(
    period: IrishTaxPeriod,
    plan: IrishTaxPaymentPlan | None,
    total: int,
    due_dates: tuple[date, date],
) -> tuple[date | None, date | None]:
    if not total:
        if plan is not None:
            raise ValueError("Zero Irish tax has no payment plan.")
        return None, None
    if not isinstance(plan, IrishTaxPaymentPlan) or not (
        period.start <= plan.preliminary_on <= due_dates[0]
        and period.end < plan.balance_on <= due_dates[1]
    ):
        raise ValueError(
            "Provide Irish preliminary and balance dates within their deadlines."
        )
    return plan.preliminary_on, plan.balance_on


def _split_cash(
    case: IrishTaxCase,
    period: IrishTaxPeriod,
    kind: str,
    liability: int,
    due_dates: tuple[date, date],
    paid_dates: tuple[date | None, date | None],
) -> tuple[TaxReturnCash, ...]:
    # Pay at least 90% of each tax by the preliminary deadline.
    preliminary = (9 * liability + 9) // 10
    rows = []
    for stage, balance, due_on, paid_on in zip(
        ("preliminary", "balance"),
        (preliminary, liability - preliminary),
        due_dates,
        paid_dates,
        strict=True,
    ):
        if not balance:
            continue
        if paid_on is None:
            raise ValueError("Irish tax settlement requires a projected bank date.")
        key = (
            f"ie-{kind}:{case.account.entity_id!r}:{case.case_id!r}:"
            f"{period.period_id!r}:{stage}"
        )
        posting = CashPosting(key, case.account, paid_on, -balance, accrual_id=key)
        rows.append(TaxReturnCash(period.end, due_on, balance, posting))
    return tuple(rows)


def _period_results(
    case: IrishTaxCase,
    period: IrishTaxPeriod,
    basis: str,
    operating: int,
    allowance: int,
    interest: TaxInterestRow,
    losses: tuple[TaxLoss, ...],
    prior_ct: int,
    payments: tuple[IrishInterestWithholding, ...] = (),
) -> tuple[TaxPeriodResult, tuple[TaxLoss, ...], tuple[TaxReturnCash, ...]]:
    if prior_ct > _SMALL_COMPANY_CT:
        raise ValueError(
            "Only the Irish small-company current-year payment basis is supported."
        )
    profit = operating - allowance - interest.deduction_minor
    taxable, loss_rows, closing = _apply_losses(period, losses, profit, max(0, profit))
    exact = Fraction(taxable, 8)
    liability = _pence(exact)
    withheld = sum(payment.withheld_minor for payment in payments)
    due = _due_dates(period)
    plan = period.actual_payments if basis == "actual" else period.unlevered_payments
    paid_dates = _payment_dates(period, plan, liability + withheld, due)
    if plan is not None and any(
        payment.on > plan.preliminary_on for payment in payments
    ):
        raise ValueError(
            "Settle Irish yearly interest by the projected preliminary bank date."
        )
    ct = _split_cash(case, period, f"ct-{basis}", liability, due, paid_dates)
    wht = _split_cash(case, period, "wht", withheld, due, paid_dates)
    financial_year = TaxFinancialYear(
        period.start,
        (period.end - period.start).days + 1,
        Fraction(taxable),
        Fraction(0),
        exact,
    )
    return (
        TaxPeriodResult(
            period,
            operating,
            interest.deduction_minor,
            profit,
            loss_rows,
            taxable,
            (financial_year,),
            liability,
            due[1],
            None,
            ct,
            interest,
        ),
        closing,
        wht,
    )


def _withholding_inputs(
    case: IrishTaxCase,
) -> tuple[
    dict[int, tuple[IrishInterestWithholding, ...]], tuple[TaxCashAdjustment, ...]
]:
    if case.withholding is None:
        return {}, ()
    payments: dict[int, list[IrishInterestWithholding]] = {
        period.start.year: [] for period in case.periods
    }
    adjustments = []
    for payment in case.withholding.payments:
        if (
            not isinstance(payment, IrishInterestWithholding)
            or payment.on.year not in payments
        ):
            raise ValueError(
                "Irish yearly interest cash must fall in a covered accounting year."
            )
        payments[payment.on.year].append(payment)
        adjustments.append(
            TaxCashAdjustment(
                payment.source_id,
                payment.on,
                -payment.gross_minor,
                f"ie-wht-lender:{case.account.entity_id!r}:{case.case_id!r}:{payment.source_id!r}",
                payment.withheld_minor - payment.gross_minor,
                True,
            )
        )
    return {year: tuple(rows) for year, rows in payments.items()}, tuple(adjustments)


def _calculate_irish_tax(case: IrishTaxCase) -> TaxSchedule:
    """Validate and calculate the Irish case without invoking UK rules."""
    _require_id(case.case_id, "Irish tax case ID")
    _require_id(case.prior_period_evidence, "Prior full-year Irish CT evidence")
    if not isinstance(case.account, CashAccount) or case.account.currency != "EUR":
        raise ValueError("Irish corporation tax requires one EUR cash account.")
    if case.rule_id != _RULE_ID or not isinstance(case.scope, IrishTaxScope):
        raise ValueError("Specify the supported versioned Irish tax profile and scope.")
    if not case.periods or not isinstance(case.periods[0], IrishTaxPeriod):
        raise ValueError("Specify at least one Irish accounting period.")
    if (
        case.scope.vat_excluded != (case.vat is None)
        or case.scope.withholding_excluded != (case.withholding is None)
        or (case.vat is not None and not isinstance(case.vat, IrishVAT))
        or (
            case.withholding is not None
            and not isinstance(case.withholding, IrishWithholding)
        )
    ):
        raise ValueError(
            "Irish ancillary data must agree with the VAT and withholding scope."
        )
    prior_u = _nonnegative(case.prior_unlevered_ct_minor, "Prior unlevered Irish CT")
    prior_a = _nonnegative(case.prior_actual_ct_minor, "Prior actual Irish CT")
    _require_date(case.periods[0].start, "Irish tax period start")
    base_year = case.periods[0].start.year
    sources: set[str] = set()
    period_ids: set[str] = set()
    for year, period in enumerate(case.periods, base_year):
        _validate_period(period, year, sources)
        _unique(period_ids, period.period_id, "tax period ID")
    _validate_plant(case, sources)
    prefix = f"{case.account.entity_id!r}:{case.case_id!r}"
    vat, vat_adjustments = (
        _irish_vat_cash(
            case.account, prefix, case.periods[0].start, case.periods[-1].end, case.vat
        )
        if case.vat is not None
        else ((), ())
    )
    payments, wht_adjustments = _withholding_inputs(case)
    adjustments = (*vat_adjustments, *wht_adjustments)
    if len({row.source_id for row in adjustments}) != len(adjustments):
        raise ValueError("A source cash posting can only receive one tax adjustment.")
    unlevered = []
    actual = []
    withholding: list[TaxReturnCash] = []
    plant_allowances = []
    u_losses: tuple[TaxLoss, ...] = ()
    a_losses: tuple[TaxLoss, ...] = ()
    restriction = 0
    for period in case.periods:
        operating, debit = _accrual_totals(period)
        plant = _plant_rows(case, period)
        plant_allowances.append(plant)
        allowance = sum(row.allowance_minor for row in plant)
        # Ordinary plant allowances reduce CT profit and are added back for ILR EBITDA.
        interest = _irish_interest(debit, restriction, operating, period.interest_limit)
        u, u_losses, _ = _period_results(
            case,
            period,
            "unlevered",
            operating,
            allowance,
            TaxInterestRow(0, 0, 0, 0),
            u_losses,
            prior_u,
        )
        a, a_losses, wht = _period_results(
            case,
            period,
            "actual",
            operating,
            allowance,
            interest,
            a_losses,
            prior_a,
            payments.get(period.start.year, ()),
        )
        prior_u, prior_a = u.liability_minor, a.liability_minor
        restriction = interest.closing_minor
        unlevered.append(u)
        actual.append(a)
        withholding.extend(wht)
    return TaxSchedule(
        case,
        ((),) * len(case.periods),
        tuple(unlevered),
        tuple(actual),
        vat,
        tuple(withholding),
        adjustments,
        irish_plant_allowances=tuple(plant_allowances),
    )
