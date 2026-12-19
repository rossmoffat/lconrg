Monthly cash periods
====================

Use :func:`lconrg.monthly_periods` to partition an inclusive date range at
calendar month ends. The fiscal year closes on the last day of the chosen
month and takes its label from the calendar year of the close. Fiscal months
run from 1 through 12. A short first or last month retains its fiscal month
number. ``MonthlyPeriod.days`` counts both endpoints, including leap day.

Keep accrual, settlement and valuation dates separately in
:class:`lconrg.CashflowDates`. Use the accrual date to identify the period in
which an item is earned or incurred and the settlement date to identify the
period in which cash moves. Discount the signed cash amount using an effective
annual rate and a year fraction of (settlement date − valuation date) / 365.
The day difference is signed and zero for same-day cash. A prepaid item can
settle before accrual. Retain the applicable contractual day count separately
when computing the underlying loan amount.

March fiscal close and late receipt
-----------------------------------

A project starts on 20 February 2024 and accrues a £100 receipt on 31 March
that settles on 15 April. Its valuation date is 19 February 2024 and its
effective annual discount rate is 10%.

.. code-block:: python

   from datetime import date

   from lconrg import CashflowDates, monthly_periods

   periods = monthly_periods(
       date(2024, 2, 20), date(2024, 4, 30), fiscal_year_end_month=3
   )
   dates = CashflowDates(
       accrual_date=date(2024, 3, 31),
       settlement_date=date(2024, 4, 15),
       valuation_date=date(2024, 2, 19),
   )
   present_value = 100 * dates.discount_factor(0.10)

.. list-table::
   :header-rows: 1

   * - Inclusive dates
     - Days
     - Fiscal year / month
     - Posting
   * - 20–29 February
     - 10
     - 2024 / 11
     - First stub
   * - 1–31 March
     - 31
     - 2024 / 12
     - £100 accrual
   * - 1–30 April
     - 30
     - 2025 / 1
     - £100 settlement

Counting forward from the valuation date gives 10 days through 29 February,
31 more to accrual and 15 more to settlement. The 56 elapsed settlement days
give a present value of ``100 / 1.1**(56 / 365)``, or £98.54834641320331.
The regression checks that result with absolute and relative tolerances of
``1e-12``. The expected dates, fiscal labels and days are checked exactly.

Scope
-----

These helpers are for new dated calculations. The existing annual ledger,
period rules and LCOE entry points keep their current conventions. Monthly
periods close at calendar month end. They use supplied dates and do not
generate payment schedules, apply holidays or calculate loan interest.
