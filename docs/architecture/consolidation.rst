Group cash consolidation
========================

Use :func:`lconrg.consolidate_portfolio` with the ownership, opening accounts,
debt facilities and ordered instructions used for group funding. Include
settled external receipts and payments as :class:`lconrg.CashPosting` without
a transfer ID. Use the dated debt, dividend and reserve instructions for
paired movements. The result includes a native cash ledger by account,
reporting-currency balances and postings, and the group cash bridge.
Independent case batches continue to use :func:`lconrg.calculate_portfolio`.

Perimeter and ownership
-----------------------

The group includes its parent and entities reachable through a chain of
declared sole control. Include 100% of those accounts and movements in
consolidated cash. A payment crossing the consolidation perimeter remains
external to the group even when both legal entities are declared. Closing
principal is shown by facility as payable, receivable or eliminated. Keep
joint-control and other non-controlled interests outside the group's cash
perimeter. Split the reporting period when the set of controlled
entities changes.

Closing parent attribution follows the product of economic interests along
each path, adding shares from multiple paths. The remaining closing cash
is attributed to noncontrolling interests. This attribution applies to
cash balances. The legal payment instructions govern actual distributions.
Supply an external shareholder's dividend as a separate payment.

FX, withholding and limits
--------------------------

The supplied exact-date FX rates translate each nonzero cash amount
directly from its account currency into reporting currency. Use the start
rate for opening cash, settlement-date rates for cash postings, and the
closing rate for closing cash and principal. Missing required quotes
raise a validation error. Native amounts are integer minor units.
Reporting amounts are exact fractions of a reporting minor unit using
the decimal spelling of the rate returned by :class:`lconrg.FxRates`.
Round only for display. Each internal pair cancels in both native and
reporting currency and appears in the elimination trail. A deposit to a
restricted account also cancels in group cash.

When withholding is remitted externally, pass the actual net internal
dividend and then one :class:`lconrg.DividendWithholding` referencing
that instruction on the same settlement day. The tax debit comes from
the dividend's payer account. Use only those two instructions for the gross amount paid on the
internal route. The tax leakage total covers
these explicit payments by consolidated entities. A consolidated
recipient's net cash from an outside payer reflects only the cash it
actually receives.

A :class:`lconrg.RepatriationLimit` caps cumulative gross dividends
for an explicit pair of paying and receiving accounts over the supplied
period. The gross amount is net cash plus linked withholding. Supply
the cap from the scenario or governing agreement. Transactions must
follow actual settlement order. Each outgoing payment uses only the
cash already in its own unrestricted paying account, including for
transfers upstream. The group and parent unrestricted totals are
reporting views. Payment feasibility is checked in the account's native
currency. Determine tax rates, legal
distributable reserves and contractual permission when preparing the
scenario inputs.

Cash FX and translation reserve
-------------------------------

Cash FX effect equals closing translated cash less opening translated
cash and less translated settled movements. It reconciles the use of
different dates for stocks and flows. An optional
:class:`lconrg.TranslationReserveInput` rolls forward a supplied opening
reserve for an entity by adding its cash FX effect and a separately
supplied amount for other translation. Supply other translation from the
same reporting basis, excluding the calculated cash effect. A full
statutory translation reserve requires additional noncash and equity
information and accounting policy outside this model.

.. _group-consolidation-reference:

Worked reference
----------------

Run ``python docs/examples/group/consolidate_portfolio.py`` using the
installed wheel. The EUR parent has sole control and an 80% economic
interest in the EUR subsidiary. The EUR/GBP opening and closing rates
are 0.80 and 0.90. The parent lends EUR 100 at 0.82. The subsidiary
collects EUR 60 externally at 0.85 and pays EUR 10 of internal interest
at 0.87. It distributes EUR 20 gross at 0.88. The EUR 16 gross parent
share consists of EUR 14 net cash and EUR 2 external withholding. The
outside shareholder receives EUR 4. The subsidiary then transfers EUR
25 to a restricted account at 0.89.

The parent ends with EUR 24. The subsidiary holds EUR 130 split into
EUR 105 unrestricted and EUR 25 restricted. The GBP reconciliation is
80.00 opening plus 51.00 receipts less 1.76 withholding and 3.52 outside
dividends, plus 12.88 cash FX effect, giving 138.60 closing. The group
has GBP 116.10 unrestricted across accounts. GBP 21.60 is already in
the parent's account. Its next EUR 25 payment is rejected because only
EUR 24 is available there.

The eliminated loan closing principal is GBP 90.00 (EUR 100 at 0.90).
The paired movements cancel at GBP 82.00 principal drawn, GBP 8.70
interest, GBP 12.32 net dividend and GBP 22.25 reserve deposit per
side. Closing subsidiary cash attributable to the parent is GBP 93.60
and to noncontrolling interests is GBP 23.40. The example uses exact
comparison in reporting minor units.
