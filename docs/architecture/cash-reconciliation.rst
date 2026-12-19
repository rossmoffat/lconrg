Dated cash reconciliation
=========================

:class:`lconrg.CashAccount` identifies a cash account by entity ID, account
ID and currency (GBP, EUR or USD). Supply the opening balance for every
account as of the beginning of the requested inclusive date range. Each
:class:`lconrg.CashPosting` records a nominal cash receipt (positive) or
payment (negative) on its settlement date. Enter integer minor units, such
as pence or cents. For example, GBP 100.01 is 10,001 minor units. Specify
the settled amount after any required rounding in the source system.

:func:`lconrg.reconcile_cash` returns gross receipts and gross payments as
nonnegative totals by account. Closing equals opening plus receipts less
payments exactly. An account with no postings carries its opening balance
forward. Negative balances can represent an overdraft. Out-of-period
postings and postings to undeclared accounts raise errors. For consecutive
periods, use the previous closes as the following opening balances.

Use a unique posting ID across the supplied period. An optional accrual ID
links an external posting to the originating accrued line in the same
entity. Each entity's accrual ID can occur on one settlement in the supplied
period, even across its accounts. Tracking instalments and identifying
duplicate settlements across separate reconciliation calls require
upstream controls. Cash that has not settled is absent from this ledger.

Use a shared transfer ID for the two legs of a transfer. The postings must
have opposite signs, distinct accounts and the same date. For a transfer in
one currency their amounts must offset exactly. For an executed currency
exchange, supply the two actual settled amounts. The ledger does not
derive or verify an execution rate. Record separately charged fees as
external payments. Both transfer legs contribute to the respective gross
account flows. Consolidation, remeasurement and translation are separate
from the native-currency cash reconciliation. See :doc:`dated-fx` for
valuation with supplied quotes.

Independent reference
---------------------

The January 2031 fixture uses synthetic opening balances and postings in
minor units. On 1 January the GB account receives GBP 300.00. The IE
account settles its EUR 70.00 supplier accrual on 5 January. On 10 January
the GB account pays GBP 200.00 to fund EUR 240.00 in the IE account. On
18 January it pays GBP 80.00 to fund USD 100.00 in the GB reserve.
The reserve pays USD 125.00 on 31 January.

.. list-table::
   :header-rows: 1

   * - Account
     - Opening
     - Receipts
     - Payments
     - Closing
   * - GB cash (GBP)
     - 100,000
     - 30,000
     - 28,000
     - 102,000
   * - IE cash (EUR)
     - 20,000
     - 24,000
     - 7,000
     - 37,000
   * - GB reserve (USD)
     - 40,000
     - 10,000
     - 12,500
     - 37,500

Exact integer comparisons require zero tolerance. The fixture also checks
that splitting the period and carrying forward each intermediate close
produces the same month-end balances. The dated cash API consumes caller
postings. It does not create postings from the annual LCOE ledger or
change the existing annual cashflow or single-payment valuation APIs.
