Cross-border debt service and dividends
=======================================

A project earning euros services a US dollar loan. When the dollar
strengthens, a forward can reduce the cost of buying dollars. Posting
collateral can still leave less cash for the next payment. Use
:func:`lconrg.settle_cross_border` to compare those effects before
sizing debt. Supply market data and settlement terms for each scenario.

Permitted flows
---------------

* Start with one project, one funded facility and one currency pair.
  Use the balance after drawdown as opening debt. Opening cash must
  already reflect draw-date fees and other prior movements. Pass consecutive
  :class:`lconrg.DebtPeriod` rows from :doc:`debt` for the service phase.
  Keep the original facility account with its schedule. Check that its
  currency matches the source of every :class:`lconrg.FxQuote`.
  Each quote states functional currency per unit of debt currency.
* Supply signed operating cash after other project costs and taxes.
  The balance starts with local cash, separate from pledged collateral.
  Enter a posting of collateral as negative local cash and a release
  as positive. Releasing collateral restores liquidity without earning
  revenue. The cash floor restricts dividends, not debt service.
* Meet principal, cash interest and fees in the debt currency.
  A positive net interest swap receipt reduces the currency needed.
  A negative settlement increases it. Deliver the contracted amount
  at the forward rate and buy the residual at spot. Use the resulting
  local cost once. Adding the original debt payments again would count
  the same service twice.
* Limit the requested gross dividend to the permitted outward payment
  and available cash above the floor. The project remits withholding
  from this gross amount on the same date. The shareholder receives
  the remainder. A denied request creates no payable. Supply a new
  request to distribute retained cash later.
* Report noncash FX expense separately. A rise in the price of a unit
  of debt currency increases the local value of opening debt. It
  does not require a second cash payment.

Reconciliation and limits
-------------------------

Use a spot quote at the opening date and each closing date. Keep the
same pair throughout. Each opening principal must match the preceding
close. New draws, capitalisation and refinancing fall outside the service
phase. An undrawn commitment supplies no cash. The swap receipt plus the
forward purchase cannot exceed service. Collateral releases cannot exceed
the pledged balance. A negative projected cash close carries into the next
period. Its magnitude is the outstanding funding shortfall, so summing
shortfalls over time could count a deficit twice.

Attribute denied dividends in this order. Apply the repatriation cap
first (omit it for no cap), then identify any unfunded part of the
capped request, then the funded part blocked by the floor. Those three
amounts plus the gross payment reconcile to the original request.
Withholding is a decimal fraction from zero to one. This deduction is
on dividends only. Interest withholding belongs in the upstream payment
analysis. Avoid duplicating a cash tax or reducing a gross debt obligation
twice.

Round each FX purchase, withholding and translation independently to
the nearest minor unit, with ties away from zero. Compute translation
on opening foreign principal times the change in spot. Rounding the
opening and closing translated balances separately can introduce a
one-cent difference. Keep that rounding difference out of cash.
Compare unhedged service at spot with swap-adjusted service at spot
to isolate the swap. Compare the latter with actual purchase cost
to isolate the forward, including settlement rounding.

Independent EUR stress case
---------------------------

Run the example from the repository root with
``uv run --locked python docs/examples/debt/cross_border.py``.
All figures below are in major currency units. The Python inputs and
outputs use integer cents. Compare dated cash and FX results exactly.

On 1 January 2026 the company has USD 1,000 outstanding, zero cash
and no collateral. The opening spot quote is EUR 0.90 per USD. Two
synthetic ACT/365F resets give USD 1,000 × 10.0829% × 181/365 and
USD 800 × 9.9185% × 184/365, rounded to USD 50 and USD 40 respectively.
A July prepayment retires USD 200. The maturity balloon retires USD 800.

On 1 July 2026 the project generates EUR 500. At EUR 1.10 per USD,
USD 250 costs EUR 275. With the hedge, a USD 10 swap receipt reduces
the purchase to USD 240. The forward buys USD 150 at 0.95 for EUR 142.50.
The remaining USD 90 costs EUR 99 at spot. The swap saves EUR 11 and
the forward saves EUR 22.50. After posting EUR 40 collateral, hedged
cash before dividends is EUR 218.50 versus EUR 225 without hedging.

The company requests EUR 200 and must retain EUR 30. Both paths can
pay the EUR 100 repatriation limit. An illustrative 10% withholding
leaves EUR 90 for shareholders. On 1 January 2027 both paths generate
EUR 900 and require USD 840 at parity. The hedged project recovers its
EUR 40 collateral. The floor falls to zero and the request and limit
both rise to EUR 500.

.. list-table:: Cash and translation in EUR
   :header-rows: 1

   * - Date and scenario
     - Service
     - Pledged at close
     - Gross dividend
     - Withheld
     - Net dividend
     - Local cash at close
     - FX expense
   * - July, unhedged
     - 275.00
     - 0
     - 100.00
     - 10.00
     - 90.00
     - 125.00
     - 200.00
   * - July, hedged
     - 241.50
     - 40.00
     - 100.00
     - 10.00
     - 90.00
     - 118.50
     - 200.00
   * - January, unhedged
     - 840.00
     - 0
     - 185.00
     - 18.50
     - 166.50
     - 0
     - −80.00
   * - January, hedged
     - 840.00
     - 0
     - 218.50
     - 21.85
     - 196.65
     - 0
     - −80.00

July leaves EUR 100 of each request unpaid. January leaves EUR 315
unpaid without hedging and EUR 281.50 with hedging. Total operating
cash of EUR 1,400 equals service plus gross dividends in each path.
The EUR 33.50 service saving yields EUR 30.15 additional net dividends.

The debt opens at EUR 900. July translation adds 1,000 × (1.10 − 0.90)
or EUR 200 before EUR 220 of principal is repaid, leaving EUR 880.
January translation adds 800 × (1.00 − 1.10) or negative EUR 80.
The final EUR 800 principal payment clears the balance. The EUR 120
net FX expense is the same under both funding strategies.

Scope
-----

This is a cash projection for supplied settlement dates. Input the
contractual net swap settlement, collateral movements, legal dividend
limits and applicable withholding rate from external analysis. The
calculation does not value derivatives, generate margin calls, determine
tax or treaty eligibility, or model default remedies. It does not
allocate funds among multiple facilities or size a loan.
