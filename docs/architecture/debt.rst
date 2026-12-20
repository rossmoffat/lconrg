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
increase outstanding debt. Principal repayments reduce it on the same date.
Under linear amortisation, divide the outstanding balance across the
remaining eligible payment dates, including the current date, and round
half up. A supplied grace date delays scheduled principal through that date.
With no grace date, principal may be scheduled strictly after conversion.
Cash interest still settles during principal grace. Maturity pays any
principal remaining after scheduled repayment, including the full balance
under bullet amortisation.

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

Delivery scope
--------------

This first slice of `#162 <https://github.com/rossmoffat/lconrg/issues/162>`_ covers dated balances, rate resets,
interest, fees, conversion, principal grace, linear repayments and
bullet maturities. The proposed follow-up adds annuity repayments,
voluntary prepayment and paired same-account refinancing using the same
facility and cash schedules. Track its acceptance under the same issue.
The model assumes explicit dates and excludes automatic rate forecasts,
business-day adjustment, tax and currency translation.
