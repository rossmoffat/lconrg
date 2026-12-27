Financed international portfolio stress
=======================================

Use :func:`lconrg.stress_financed_portfolio` to replay a set of ring-fenced
projects on supplied joint scenarios. Determine the operating and financing
cash on the same base market path. Use :func:`lconrg.size_debt` in each
facility's currency and pass the resulting audit to
:func:`lconrg.freeze_financing`. Within this financing structure, each
borrower's own cash and contractual gearing cap determine its capacity. The
integrated close consists of these individual schedules and the frozen FX
forward contracts. Reuse that close for every stress.

A :class:`lconrg.PortfolioScenario` identifies a shared market path and
supplies operating cash by borrower for one joint project-risk draw. Its
exact conditional weight multiplies the external market path's weight.
Supply conditional weights summing to one for each weighted market path.
Unweighted stresses contribute no probability. The caller supplies a joint
law, including any cross-project dependence, and any borrower-specific
index fixings. A borrower's fixings must agree across draws sharing a
market path. Unknown, duplicate, incomplete and invalid draws raise an
error before a report is returned.

Each borrower converts operating cash at the exact-date spot from the
shared path. A frozen sell forward makes a separate cash settlement in
debt currency equal to its operating-currency notional multiplied by the
strike less spot. The native operating conversion and each forward round
independently to the nearest minor unit with ties away from zero. The
resulting cash enters the borrower's own workout. Reporting translation
uses exact fractions of the recorded direct or reciprocal spot quote.
Consolidated DSCR divides translated CFADS by translated scheduled
principal and interest at the same close. Reserves, cures, sweeps and
accelerated principal stay outside this scheduled DSCR denominator or
CFADS numerator as applicable. Reports expose closing arrears including
acceleration, positive retained account balances, restricted reserves
and cash actually paid to equity less external equity cures. Retained
and restricted cash cannot cover another borrower's shortfall.

The group default date is the first contractual payment default among
the borrowers designated in the group terms. Other borrowers' defaults
are counted separately in the any-local-default measure. A group
coverage breach alone does not trigger contractual default. Compute the
minimum serviced group DSCR and net equity cash per joint draw before
taking weighted quantiles. Quantiles use the first value whose inclusive
cumulative mass meets the requested proportion. DSCR quantiles are
conditional on serviced draws. Zero-weight rows and unweighted stresses
remain visible in the per-draw audit.

.. _portfolio-stress-reference:

Worked GB and Irish reference
-----------------------------

Run ``python docs/examples/group/stress_financed_portfolio.py`` with a
candidate wheel installed. GB operating cash is £100, Irish operating
cash is €125, and each borrower pays its own USD facility. Base rates of
$1.25 per £1 and $1 per €1 yield $125 CFADS per borrower. Both one-year
zero-coupon debts size to $100 at 1.25x coverage. GB sells £40 forward at
$1.25 and IE sells €50 at $1.00. The forwards settle at zero on the base.
The group reports £200 CFADS, £160 scheduled service, £24 equity
distributions and £16 retained cash. GBP and EUR are the currencies of
operating receipts and USD is the legal payment-account and debt
currency for both borrowers.

Both borrowers share the stress rates of $1 per £1 and $0.80 per €1.
Each forward settles at +$10. Healthy and shocked operating cash
convert to $100 and $60 at spot and yield $110 and $70 after the hedge.
The contractual service stays at $100 per borrower. An arrear triggers
immediate local default. GB caps distributions at $5, IE blocks them
below 1.15x, and the group rule designates only GB as a default trigger.
The same spot rates apply to all four project-risk states. With GBP and
USD at par on this path, the cash aggregates below are in pounds.

=================== ====== =========== =========== ========== ==============
Shock state          DSCR  Equity paid Retained    Arrears    Group default
=================== ====== =========== =========== ========== ==============
Neither              1.10x £5          £15         £0         No
GB only              0.90x £0          £10         £30        Yes
Ireland only         0.90x £5          £5          £30        No
Both                 0.70x £0          £0          £60        Yes
=================== ====== =========== =========== ========== ==============

The common law weights these states 90%, 0%, 0%, 10%. The independent
law weights them 81%, 9%, 9%, 1%. Group default remains 10% in each,
and default of any borrower rises from 10% to 19% under independence.
The 5th-percentile DSCR is 0.70x under common shocks and 0.90x under
independence. Expected terminal arrears are £6 and expected cash paid to
equity is £4.50 in both. The reported DSCR, probabilities and translated
amounts are reconciled exactly for this reference.

This API covers one existing frozen facility per legal entity, aligned
closes, full supplied external operating cash, and a specified
ring-fenced cash waterfall. It accepts caller-capped distributions to
external equity. Upstream balance transfers, intercompany facilities,
partial ownership and withholding require a separate explicit legal cash
model such as :doc:`consolidation`; the example has no intercompany
flows to eliminate. The result measures paid equity cash across supplied
closes and does not value investment outlay or a terminal residual.
Forward closeout, margin and collateral, guarantees, cross-default
acceleration and calibration to real projects are outside this scope.
