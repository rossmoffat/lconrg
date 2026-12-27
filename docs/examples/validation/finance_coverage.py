"""Reproduce the synthetic controls in docs/finance-coverage-validation.md."""

import json
import subprocess
import sys
from dataclasses import asdict
from datetime import date
from fractions import Fraction
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from lconrg import (
    CashAccount,
    CashPosting,
    ConcessionPeriod,
    ConcessionTerms,
    CrossBorderPeriod,
    DebtAmount,
    DebtFacility,
    DebtMovement,
    DividendPayment,
    DividendWithholding,
    FinancePeriod,
    FixedDebtRate,
    FxForward,
    FxQuote,
    FxRates,
    GroupAccount,
    GroupDebt,
    GroupEntity,
    GroupOwnership,
    IrishInterestLimit,
    IrishPlantAsset,
    IrishTaxCase,
    IrishTaxPaymentPlan,
    IrishTaxPeriod,
    IrishTaxScope,
    OwnershipInterest,
    RepatriationLimit,
    ReserveDeposit,
    TaxAccrual,
    TaxOpening,
    UKTaxCase,
    UKTaxPeriod,
    UKTaxScope,
    WorkoutFacility,
    WorkoutPeriod,
    WorkoutPolicy,
    WorkoutService,
    calculate_debt_workout,
    calculate_tax,
    consolidate_portfolio,
    schedule_debt,
    settle_concession,
    settle_cross_border,
    size_debt,
)

SOURCE = "M8.02 benchmark inputs v1"


def equal(control: str, observed: object, expected: object) -> None:
    """Report the failed comparison even when Python runs with optimisation."""
    if observed != expected:
        raise AssertionError(f"{control}: expected {expected!r}, got {observed!r}")


def concessions() -> None:
    """Separate availability entitlement, take-or-pay and delivery penalties."""
    terms = ConcessionTerms("water", SOURCE, "EUR", "m3/day", "m3")
    period = ConcessionPeriod(
        date(2028, 1, 20),
        date(2028, 3, 1),
        date(2028, 4, 5),
        contracted_capacity=25,
        available_capacity=5,
        delivered_volume=18,
        capacity_rate=2,
        deduction_rate=3,
        deduction_cap=42,
        tariff_rate=4,
        minimum_volume=35,
        minimum_relief_volume=10,
        delivery_target=40,
        penalty_rate=2,
        penalty_cap=38,
    )
    result = settle_concession(terms, (period,))
    (audit,) = result.periods
    equal(
        "concession accrual and minimum",
        (audit.accrual_date, audit.effective_minimum_volume),
        (date(2028, 2, 29), 25),
    )
    equal(
        "concession components",
        [
            (row.component, row.quantity, row.uncapped_amount, row.amount)
            for row in audit.lines
        ],
        [
            ("capacity_payment", 25, 50, 50),
            ("availability_deduction", 20, -60, -42),
            ("tariff", 18, 72, 72),
            ("take_or_pay", 7, 28, 28),
            ("delivery_penalty", 22, -44, -38),
        ],
    )
    equal(
        "concession month bridge",
        [
            (row.month, row.delivered_volume, row.accrued_amount, row.cash_amount)
            for row in result.months
        ],
        [
            (date(2028, 1, 1), 0, 0, 0),
            (date(2028, 2, 1), 18, 70, 0),
            (date(2028, 3, 1), 0, 0, 0),
            (date(2028, 4, 1), 0, 0, 70),
        ],
    )

    request = {"schema_version": 1, "terms": asdict(terms), "periods": [asdict(period)]}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "request.json"
        path.write_text(json.dumps(request, default=date.isoformat), encoding="utf-8")
        # Use the console script beside the isolated wheel's interpreter.
        cli = subprocess.run(  # noqa: S603
            [Path(sys.executable).with_name("lconrg"), "settle-concession", path],
            capture_output=True,
            check=True,
            text=True,
        )
    expected = json.loads(json.dumps(asdict(result), default=date.isoformat))
    equal(
        "installed concession CLI and Python API parity",
        json.loads(cli.stdout),
        expected,
    )


def uk_tax() -> None:
    """Cross the UK allowance transition and distinguish the financing bases."""
    start, end, paid = date(2026, 1, 1), date(2026, 12, 31), date(2027, 9, 30)
    schedule = calculate_tax(
        UKTaxCase(
            "british-project",
            CashAccount("british-project", "operating", "GBP"),
            "uk-ct-2025-26-v1",
            UKTaxScope(SOURCE, True, True, True, True, True, True),
            TaxOpening(date(2025, 12, 31), SOURCE, 10_000_000),
            (
                UKTaxPeriod(
                    "calendar-2026",
                    start,
                    end,
                    (TaxAccrual("trade", end, 31_499_000, "trade", SOURCE),),
                    (
                        TaxAccrual(
                            "interest", end, 2_000_000, "eligible_interest", SOURCE
                        ),
                    ),
                    unlevered_paid_on=paid,
                    actual_paid_on=paid,
                ),
            ),
        )
    )
    (pools,) = schedule.pools
    main = pools[0]
    equal(
        "UK main pool",
        (main.rate, main.allowance_minor, main.closing_minor),
        (Fraction(1499, 10_000), 1_499_000, 8_501_000),
    )
    (actual,), (unlevered,) = schedule.actual, schedule.unlevered
    equal(
        "UK days and liability",
        (
            tuple(row.days for row in actual.financial_years),
            actual.taxable_minor,
            actual.liability_minor,
            unlevered.taxable_minor,
            unlevered.liability_minor,
        ),
        ((90, 275), 28_000_000, 7_000_000, 30_000_000, 7_500_000),
    )
    equal(
        "UK cash and deadline",
        (actual.due_on, [(row.on, row.amount_minor) for row in schedule.postings]),
        (date(2027, 10, 1), [(paid, -7_000_000)]),
    )


def irish_tax() -> None:
    """Check ordinary plant claims, separate loss vintages and actual bank cash."""
    preliminary_on, final_on = date(2026, 11, 20), date(2027, 9, 20)
    plan = IrishTaxPaymentPlan(SOURCE, preliminary_on, final_on)
    periods = []
    for year, operating, interest, payments in (
        (2025, 200_000, 400_000, None),
        (2026, 10_000_000, 1_600_000, plan),
    ):
        start, end = date(year, 1, 1), date(year, 12, 31)
        periods.append(
            IrishTaxPeriod(
                str(year),
                start,
                end,
                (TaxAccrual(f"trade-{year}", end, operating, "trade", SOURCE),),
                (
                    TaxAccrual(
                        f"interest-{year}", end, interest, "eligible_interest", SOURCE
                    ),
                ),
                IrishInterestLimit(SOURCE, "de_minimis"),
                unlevered_payments=payments,
                actual_payments=payments,
            )
        )
    schedule = calculate_tax(
        IrishTaxCase(
            "irish-project",
            CashAccount("irish-project", "operating", "EUR"),
            "ie-ct-2025-26-v1",
            IrishTaxScope(
                SOURCE,
                ordinary_irish_trade=True,
                no_opening_loss_or_interest_balances=True,
                same_trade_carryforward_only=True,
                small_company_current_year_ros=True,
                vat_excluded=True,
                withholding_excluded=True,
            ),
            0,
            0,
            SOURCE,
            tuple(periods),
            plant_assets=(
                IrishPlantAsset(
                    "pump",
                    "invoice",
                    date(2025, 2, 1),
                    date(2025, 4, 1),
                    8_000_000,
                    8_000_000,
                    SOURCE,
                    True,
                ),
            ),
        )
    )
    equal(
        "Irish plant claims",
        [
            (row.allowance_minor, row.unallowed_minor)
            for (row,) in schedule.irish_plant_allowances
        ],
        [(1_000_000, 7_000_000), (1_000_000, 6_000_000)],
    )
    for label, rows, loss, taxable, tax in (
        ("actual", schedule.actual, 1_200_000, 6_200_000, 775_000),
        ("unlevered", schedule.unlevered, 800_000, 8_200_000, 1_025_000),
    ):
        first, second = rows
        equal(
            f"Irish {label} vintage and liability",
            (
                first.losses[0].created_minor,
                first.liability_minor,
                second.losses[0].used_minor,
                second.losses[0].closing_minor,
                second.taxable_minor,
                second.liability_minor,
            ),
            (loss, 0, loss, 0, taxable, tax),
        )
    equal(
        "Irish actual cash",
        [(row.on, row.amount_minor) for row in schedule.postings],
        [(preliminary_on, -697_500), (final_on, -77_500)],
    )
    equal(
        "Irish ROS dates",
        [row.due_on for row in schedule.actual[1].settlements],
        [date(2026, 11, 23), date(2027, 9, 23)],
    )


def sculpted_debt() -> None:
    """Sculpt uneven service under a gearing cap and check maturity principal."""
    result = size_debt(
        (72, 108),
        annual_rate=0.10,
        target_dscr=1.2,
        minimum_dscr=1.2,
        eligible_cost=220,
        gearing_cap=0.50,
        tenor=2,
    )
    equal(
        "sculpting constraint",
        (result.status, result.limiting_constraints, result.debt),
        ("converged", ("gearing",), 110),
    )
    pv = Fraction(60, 1) / Fraction(11, 10) + Fraction(90, 1) / Fraction(121, 100)
    scale = 110 / pv
    first_service, second_service = 60 * scale, 90 * scale
    after_first = 121 - first_service
    controls = (
        ("unconstrained PV", result.unconstrained_pv, pv, 1e-8),
        ("first service", result.periods[0].service, first_service, 1e-8),
        ("second service", result.periods[1].service, second_service, 1e-8),
        ("first principal balance", result.periods[0].closing_debt, after_first, 1e-8),
        ("maturity", result.periods[1].closing_debt, Fraction(0), 1e-8),
    )
    first, second = result.periods
    equal(
        "annual coverage inputs", (first.service_limit, second.service_limit), (60, 90)
    )
    controls += (
        ("first interest", first.interest, Fraction(11), 1e-8),
        ("second interest", second.interest, after_first / 10, 1e-8),
        ("first principal paid", first.principal, first_service - 11, 1e-8),
        ("second principal paid", second.principal, after_first, 1e-8),
        ("first DSCR", first.dscr, 72 / first_service, 1e-12),
        ("second DSCR", second.dscr, 108 / second_service, 1e-12),
    )
    for name, observed, expected, tolerance in controls:
        if observed is None or not isclose(
            observed, float(expected), rel_tol=0, abs_tol=tolerance
        ):
            raise AssertionError(f"{name}: expected {float(expected)}, got {observed}")


def covenant_failure() -> None:
    """Isolate the DSCR boundary, two unpaid closes and recovery."""
    dates = tuple(date(2027, month, 28) for month in range(1, 5))
    rows = calculate_debt_workout(
        CashAccount("project", "operating", "GBP"),
        policy=WorkoutPolicy(12_000, 2),
        facilities=(WorkoutFacility("senior", "senior", 1, 100),),
        periods=tuple(
            WorkoutPeriod(
                FinancePeriod(
                    on, distribution_request_minor=4, distribution_limit_minor=4
                ),
                cash,
                (WorkoutService("senior", principal_minor=20),),
                recovery_proceeds_minor=recovery,
            )
            for on, cash, recovery in zip(
                dates, (24, 8, 0, 0), (0, 0, 0, 30), strict=True
            )
        ),
    )
    equal(
        "covenant results",
        [
            (
                r.dscr,
                r.covenant_breach,
                r.unpaid_periods,
                r.default_on,
                r.distribution_paid_minor,
                r.cash.closing_minor,
            )
            for r in rows
        ],
        [
            (Fraction(6, 5), False, 0, None, 4, 0),
            (Fraction(2, 5), True, 1, None, 0, 0),
            (Fraction(0), True, 2, dates[2], 0, 0),
            (None, False, 2, dates[2], 0, 0),
        ],
    )
    equal(
        "covenant principal bridge",
        [
            (
                row.closing_principal_minor,
                row.closing_principal_due_minor,
                row.accelerated_principal_minor,
                row.principal_paid_minor,
            )
            for (row,) in (period.facilities for period in rows)
        ],
        [(80, 0, 0, 20), (72, 12, 0, 8), (72, 72, 40, 0), (42, 42, 0, 30)],
    )


def usd_hedge() -> None:
    """Reconcile a negative swap, purchased USD, collateral and debt translation."""
    start, end = date(2026, 1, 1), date(2027, 1, 1)
    loan = DebtFacility(
        facility_id="loan",
        account=CashAccount("irish-project", "loan", "USD"),
        start=start,
        conversion=start,
        maturity=end,
        commitment_minor=10_000,
        rate=FixedDebtRate(0.10),
        payment_dates=(),
        draws=(DebtAmount(start, 10_000),),
    )
    opening, close = schedule_debt((loan,)).facilities[0].periods
    term = CrossBorderPeriod(
        close,
        FxQuote(end, "USD", "EUR", 1.20),
        20_000,
        interest_swap_minor=-100,
        fx_forward=FxForward(4_000, FxQuote(end, "USD", "EUR", 1.04)),
        collateral_cash_minor=-500,
        trapped_cash_floor_minor=2_500,
        dividend_request_minor=10_000,
        repatriation_limit_minor=3_000,
        dividend_withholding_rate=0.10,
    )
    (row,) = settle_cross_border(
        (term,),
        opening_spot=FxQuote(start, "USD", "EUR", 0.95),
        opening_debt_minor=opening.closing_minor,
    )
    equal(
        "USD hedge and translation",
        (
            row.forward_debt_currency_minor,
            row.spot_debt_currency_minor,
            row.forward_cash_minor,
            row.spot_cash_minor,
            row.unhedged_debt_service_minor,
            row.swap_adjusted_spot_debt_service_minor,
            row.debt_service_cash_minor,
            row.noncash_fx_expense_minor,
        ),
        (4_000, 7_100, 4_160, 8_520, 13_200, 13_320, 12_680, 2_500),
    )
    equal(
        "hedged EUR cash",
        (
            row.gross_dividend_minor,
            row.dividend_withholding_minor,
            row.net_dividend_minor,
            row.closing_cash_minor,
            row.closing_collateral_minor,
        ),
        (3_000, 300, 2_700, 3_820, 500),
    )


def international_cash() -> None:
    """Translate dated GB and Irish cash with internal and external movements."""
    start, draw, receipt, dividend, transfer, close = (
        date(2027, 2, day) for day in range(1, 7)
    )
    gb = CashAccount("gb", "gbp", "GBP")
    gb_eur = CashAccount("gb", "eur", "EUR")
    ie = CashAccount("ie", "op", "EUR")
    reserve = CashAccount("ie", "reserve", "EUR")
    result = consolidate_portfolio(
        GroupOwnership(
            (
                GroupEntity("gb", "holding_company", "GBP"),
                GroupEntity("ie", "company", "EUR"),
            ),
            (OwnershipInterest("gb", "ie", Fraction(3, 4), start, control="sole"),),
        ),
        (
            GroupAccount(gb, 1_000),
            GroupAccount(gb_eur, 2_000),
            GroupAccount(ie),
            GroupAccount(reserve, restricted=True),
        ),
        (GroupDebt("internal", "ie", "EUR", lender_id="gb"),),
        (
            DebtMovement("draw", draw, "internal", "draw", ie, 1_500, gb_eur),
            CashPosting("receipt", ie, receipt, 1_000),
            DividendPayment("dividend", dividend, dividend, ie, gb_eur, 270),
            DividendWithholding("tax", dividend, "dividend", 30),
            DividendPayment("outside", dividend, dividend, ie, None, 100),
            ReserveDeposit("reserve", transfer, ie, reserve, 600),
        ),
        parent_id="gb",
        reporting_currency="GBP",
        fx=FxRates(
            FxQuote(on, "EUR", "GBP", rate)
            for on, rate in zip(
                (start, draw, receipt, dividend, transfer, close),
                (0.8, 0.82, 0.85, 0.9, 0.9, 0.95),
                strict=True,
            )
        ),
        start=start,
        end=close,
        repatriation_limits=(RepatriationLimit(ie, gb_eur, 300),),
    )
    cash = result.cash
    equal(
        "international cash bridge",
        (
            cash.opening_minor,
            cash.settled_minor,
            cash.cash_fx_minor,
            cash.closing_minor,
            result.group_unrestricted_cash_minor,
            result.parent_unrestricted_cash_minor,
            result.tax_leakage_minor,
        ),
        (
            2_600,
            733,
            Fraction(787, 2),
            Fraction(7_453, 2),
            Fraction(6_313, 2),
            Fraction(3_463, 2),
            27,
        ),
    )
    equal(
        "cash eliminations",
        [
            (row.kind, row.amount_native_minor, row.amount_reporting_minor)
            for row in result.cash_eliminations
        ],
        [("draw", 1_500, 1_230), ("dividend", 270, 243), ("reserve", 600, 540)],
    )
    (irish,) = (row for row in result.entities if row.entity_id == "ie")
    equal(
        "closing Irish cash attribution",
        (
            irish.parent_fraction,
            irish.parent_attributed_cash_minor,
            irish.noncontrolling_attributed_cash_minor,
        ),
        (Fraction(3, 4), Fraction(5_985, 4), Fraction(1_995, 4)),
    )
    (loan,) = result.debt
    equal(
        "intercompany debt",
        (loan.treatment, loan.closing_reporting_minor),
        ("eliminated", 1_425),
    )


if __name__ == "__main__":
    for control in (
        concessions,
        uk_tax,
        irish_tax,
        sculpted_debt,
        covenant_failure,
        usd_hedge,
        international_cash,
    ):
        control()
        print(f"{control.__name__}: reconciled")
