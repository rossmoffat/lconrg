Construction sources and uses
==============================

How much of a delayed build can the committed funding cover? Supply dated
costs and one project account in GBP, EUR or USD. Enter nominal, nonnegative
integer amounts in pence or cents. Commitments are available from the start
and drawn only as needed. The schedule assumes zero opening cash.

Enter the planned and actual commercial operation dates (COD). The actual
date sets the initial working capital payment. Moving that date leaves other
spend on the dates you supplied. Enter the cost of a delay explicitly.
Contingency tracks how much overrun the budget anticipated. Each overrun
still requires cash in full, even while contingency remains.

Same-day costs share one draw. The schedule includes the actual COD even
if nothing falls due that day. It rejects payments after that date. A
negative delay means early commissioning.

Six months late
---------------

A synthetic GBP project expects to commission on 1 January 2028. It opens
on 1 July, 182 days later. Development costs £100 and the base build costs
£600. Two overruns of £120 and £60 consume the £100 contingency at the
first overrun and exceed it by £80 in total. Working capital adds £50
at commissioning.

.. code-block:: python

   from datetime import date
   from lconrg import (
       CashAccount, ConstructionSpend, ConstructionTerms,
       reconcile_cash, schedule_construction,
   )

   account = CashAccount("gb-project", "build", "GBP")
   terms = ConstructionTerms(
       account=account,
       planned_cod=date(2028, 1, 1),
       actual_cod=date(2028, 7, 1),
       equity_commitment_minor=25_000,
       debt_commitment_minor=60_000,
       contingency_budget_minor=10_000,
       initial_working_capital_minor=5_000,
       funding_order="proportional",
   )
   spend = [
       ConstructionSpend(date(2027, 1, 1), development_minor=10_000),
       ConstructionSpend(date(2027, 7, 1), base_build_minor=60_000),
       ConstructionSpend(date(2028, 1, 1), overrun_minor=12_000),
       ConstructionSpend(terms.actual_cod, overrun_minor=6_000),
   ]
   result = schedule_construction(terms, spend)
   balance, = reconcile_cash(
       {account: 0}, result.postings,
       start=date(2027, 1, 1), end=terms.actual_cod,
   )
   assert result.delay_days == 182
   assert result.funding_gap_minor == 8_000
   assert balance.closing_minor == -8_000

Independent draw check
----------------------

The table gives hand calculations in pence. Each pair lists equity then
debt. With the default ``equity_first`` order, development leaves 15,000
of equity for the base build. Debt covers the remaining 45,000 of that
invoice. The first overrun leaves only 3,000 of debt for commissioning.

.. list-table::
   :header-rows: 1

   * - Date
     - Uses
     - Equity first
     - Proportional
     - Undrawn total
     - New gap
   * - 2027-01-01
     - 10,000
     - 10,000 / 0
     - 2,941 / 7,059
     - 75,000
     - 0
   * - 2027-07-01
     - 60,000
     - 15,000 / 45,000
     - 17,647 / 42,353
     - 15,000
     - 0
   * - 2028-01-01
     - 12,000
     - 0 / 12,000
     - 3,530 / 8,470
     - 3,000
     - 0
   * - 2028-07-01
     - 11,000
     - 0 / 3,000
     - 882 / 2,118
     - 0
     - 8,000

For proportional funding, equity represents 25,000 / 85,000 or 5/17 of
commitments. Multiply cumulative funded amounts of 10,000, 70,000, 82,000
and 85,000 by 5/17 and round half up to a penny. The cumulative equity
targets are 2,941, 20,588, 24,118 and 25,000. Subtract successive targets
to obtain draws. Debt supplies the remainder of each funded amount.

On every date, equity plus debt plus the new gap equals uses. Compare
dates and integer amounts exactly, with zero tolerance. Both orders give
85,000 of receipts and 93,000 of payments. The projected negative close
shows the funding still needed. A gap is never posted as a receipt.
The gap happens to equal the excess over budget here because commitments
exactly cover base costs, working capital and contingency.

Scope
-----

These are projected movements for :doc:`cash-reconciliation`. Keep them
separate from actual settlements. A shortfall does not establish overdraft
availability or prove that commissioning is feasible. This Python calculation
does not schedule interest, repayment, taxes, FX, operating receipts or
working capital recovery. It leaves annual valuations unchanged.
