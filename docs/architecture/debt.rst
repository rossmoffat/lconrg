Construction and term debt
==========================

Use ``lconrg.schedule_debt(facilities)`` to project gross cash and principal
movements by facility. The inputs are explicit dates, nominal integer minor
units and annual decimal rates. Each facility starts at zero in a single
project cash account. Use the facility ID to identify its ledger rows.
Several facilities may share an account. Settlement uses the existing
:doc:`cash-reconciliation` interface.

Terms and timing
----------------

Draws are available from start through conversion, both inclusive. A
term-only facility starts and converts on the same day. Conversion keeps the
same principal balance. It ends availability and starts the term interest
treatment. The facility never redraws repaid principal. A draw or
capitalisation that would exceed the commitment raises an error.
``undrawn_minor`` reports capacity still drawable after the event and is
zero from conversion.

Interest accrues on outstanding principal over calendar days, including the
start and excluding the end of each interval, on ACT/360 or ACT/365F. A
draw, reset or principal payment on an event date changes accrual from that
date forward. For a floating facility, supply an initial fixing effective by
start. The latest fixing stays effective until the next explicit reset.
The annual rate is the index plus the margin, raised to the optional
all-in floor. A negative all-in rate requires an explicit floor.

Supply the interest payment dates. Conversion and maturity are always
settlement dates. Intermediate draw, fee and rate reset dates split the
accrual interval. They do not round or settle the accruing interest.
At each settlement, round the full accrued interest half up to the nearest
minor unit. If capitalisation is elected for construction, the interest
accrued through conversion increases principal and consumes commitment.
It has no cash posting. Other settled interest is a cash payment.

An upfront fee is a fraction of total commitment paid at start. The annual
commitment fee accrues over the same actual-day basis on the immediately
available undrawn balance through conversion, excluding the day of
conversion. It is rounded and paid at each interest settlement. Dated cash
fees are additional explicit amounts. Fees are paid in cash and never
increase principal.

After interest and fee settlement, principal draws and capitalisation
increase outstanding debt. Explicit prepayments and refinancing repayments
reduce the resulting balance before scheduled principal. A partial
off-cycle prepayment reduces subsequent interest from its date. A full
off-cycle payoff also settles accrued interest on that date. Scheduled
principal is limited to the remaining balance.

Under linear amortisation, divide the outstanding balance across the
remaining eligible payment dates, including the current date, and round
half up. Under annuity amortisation, calculate a level cash payment
from the balance plus the cash interest due today. The annuity factor
includes today's immediate payment and one discount factor for each
remaining eligible date. Compound those factors across the actual days
between payment dates, using the annual rate effective today for the
projection. The next payment recasts against the observed accrual, updated
balance and current rate. The principal component is rounded payment less
cash interest, bounded at zero and at the remaining balance. Interest is
paid in full if it exceeds the implied payment.

A supplied grace date delays scheduled principal through that date.
With no grace date, principal may be scheduled strictly after conversion.
Cash interest still settles during principal grace. Maturity pays any
principal remaining after scheduled repayment, including the full balance
under bullet amortisation.

Refinancing a facility
----------------------

Supply a ``DebtRefinancing`` to identify the existing and replacement
facilities, the date and the principal refinanced. Both facilities must
share the project cash account. The replacement draws within its
availability window and the existing facility repays within its term.
The repayment is limited to principal outstanding before incoming
refinancing proceeds. The amount is posted gross as a new source and a
principal payment of the old facility on the same day. Interest and fees
remain separate movements. The original facility can retain a balance after
a partial refinance. The replacement facility follows its own dates,
pricing and repayment terms.

Construction sources and uses
-----------------------------

Pass the funded debt draws from :func:`lconrg.schedule_construction` as
ordinary ``DebtAmount`` draws. Use
``DebtSchedule.postings_with_construction(funding, facility_id=...)`` to
reconcile the combined result. The nominated facility must share the
construction account and actual COD, and its commitment must cover the
construction draw budget. The two schedules must agree on the amount of
every ordinary debt draw by date. The combined postings preserve the
construction draw entries and include the additional debt payments. This
keeps equity, uses and the construction shortfall visible in the same cash
ledger. The construction draw budget can leave headroom in the facility
commitment for capitalised interest. Cash fees and cash interest remain
additional uses. This interface does not size a funding commitment.

Worked check in sterling
------------------------

The example is synthetic. From the checkout root, run
``uv run --locked python docs/examples/debt/construction_to_term.py``.

.. literalinclude:: ../examples/debt/construction_to_term.py
   :language: python

Amounts are in pence. Construction draws 60,000 on 1 January 2027 and
30,000 on 1 March. The margin of 2 percentage points raises the supplied
rates to 6%, 12% and then 9%. Before 1 April conversion, the accrual is
``60,000 × 6% × 45/360 + 60,000 × 12% × 14/360 +
90,000 × 12% × 31/360 = 1,660``. Capitalising it gives 91,660 in principal
and no interest payment. The upfront fee is 1,200. The commitment fee is
``60,000 × 3.6% × 59/360 + 30,000 × 3.6% × 31/360 = 447``.

.. list-table::
   :header-rows: 1

   * - Date
     - Draw
     - Capitalised interest
     - Cash interest
     - Cash fees
     - Principal paid
     - Closing debt
   * - 1 January
     - 60,000
     - 0
     - 0
     - 1,200
     - 0
     - 60,000
   * - 1 March
     - 30,000
     - 0
     - 0
     - 0
     - 0
     - 90,000
   * - 1 April
     - 0
     - 1,660
     - 0
     - 447
     - 0
     - 91,660
   * - 1 July
     - 0
     - 0
     - 2,780
     - 300
     - 0
     - 91,660
   * - 1 October
     - 0
     - 0
     - 2,108
     - 0
     - 91,660
     - 0

The July cash interest is 91,660 × 12% × 91/360, rounded. The reset
effective 1 July applies for the next 92 days. This gives 91,660 ×
9% × 92/360, or 2,108 pence after rounding, at the October balloon.
Each opening balance plus draws and capitalisation less principal paid
agrees with the closing balance. Compare dates, settled pence and
principal balances exactly, with zero tolerance. Construction and debt
together give 90,000 of receipts and 188,495 of payments, leaving projected
cash of −98,495 from zero opening cash.

Annuity and refinancing checks
------------------------------

Run ``uv run --locked pytest tests/test_debt.py`` for the annuity and
refinancing examples. For the two-year annuity, assume a 210,000 draw on
1 January 2025 and a fixed annual rate of 10% on ACT/365F. The annual
payments fall on 1 January 2026 and 2027. First interest is 21,000.
Solving ``payment × (1 + 1/1.10) = 210,000 + 21,000`` gives payments of
121,000. The first repays 100,000 of principal. The second consists of
11,000 interest and the 110,000 remaining principal.

In the refinancing variation on the sterling case above, apply 10,000
of voluntary prepayment and 40,000 from a zero-rate replacement facility
on 1 July. The original facility owes 41,660 after the payments. The
October interest is 41,660 × 9% × 92/360 = 958 after rounding. The
original and replacement facilities each settle at maturity with
balloons of 41,660 and 40,000. With the added refinancing receipt and
repayment, the same construction and debt cash ledger has gross receipts
of 130,000 and gross payments of 227,345, with a closing cash projection
of −97,345 from zero opening cash. Compare settled rows, principal and
cash exactly in pence.

Scope
-----

The model uses explicit calendar dates and supplied rates. It excludes
automatic rate forecasting, business-day adjustment, tax and currency
translation. The dated results can be reconciled alongside independent
cash flows in the project account.
