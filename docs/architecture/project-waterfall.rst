Project-company cash waterfall
==============================

:func:`lconrg.calculate_finance` projects the use of cash for one operating
project company in its functional currency. Supply the opening unrestricted
balance and each restricted reserve balance from the cash ledger. Declare
the first date and increasing, inclusive period ends. Each next period
starts the day after the preceding close. All amounts are nominal integer
minor units. Cash available at a period's close includes only postings
settling within that period and the opening balance. Use a close on each
relevant payment date if liquidity between dates is material.

Inputs and order of payments
----------------------------

1. Use dated :class:`lconrg.CashPosting` records for receipts, operating
   costs, signed working-capital movements, tax cash and maintenance. Cash
   flow available for debt service (CFADS) is their signed sum for the
   period. A negative unrestricted balance is a projected operating
   funding shortfall. It carries forward and reduces future liquidity.
2. Attach service due to each :class:`lconrg.FinanceFacility`. Pass negative
   due postings, including cash interest, principal and fees as applicable.
   For a domestic :class:`lconrg.DebtFacilitySchedule`, take its service-phase
   negative postings in the modelled window, with construction and other
   out-of-window amounts reflected in opening balances as appropriate.
   Assign each facility a unique priority within its payment tier. Senior
   facilities use the lowest number first. At that facility's turn its
   opening arrears plus new service are due. Use positive unrestricted cash
   first, then the available reserve balances in reserve priority order and
   within their remaining authorized draw limits. Reserve draws pay senior
   service directly, including in periods with an unrestricted cash deficit.
3. After senior service is current, top up each reserve to its supplied
   target from remaining positive unrestricted cash, in reserve priority
   order. Require one target and draw authorization per reserve and period.
   Omit the draw amount to authorize zero. A lower target leaves any excess
   restricted in that account. If senior arrears or reserve gaps remain,
   junior and shareholder payments are blocked. Otherwise, pay them in their
   shared tier, following the supplied priorities. A missed debt payment
   carries as cash arrears for that facility. A missed reserve top-up is
   reported as a target gap and evaluated again against the next target.
4. Distribute only with all debt service current and reserve targets met.
   The payment is the minimum of the request, explicit permitted gross
   amount (zero by default), and unrestricted cash above the distribution
   floor. A denied request creates no arrears. Supply a new request for a
   subsequent period.

Pass actual tax settlements from :class:`lconrg.TaxSchedule`. Where the
standalone tax calculation adjusts source postings, first apply its
``combine_cash`` method to the evidenced inputs. Classify those adjusted
inputs and actual remittances once. Keep hypothetical unlevered settlements
outside company cash. For foreign debt, provide separately determined
functional-currency service, for example
``CrossBorderSettlement.debt_service_cash_minor`` for the supplied FX path.
Use that local service cost once and exclude foreign principal movements,
noncash translation, and projected distribution outputs from the inputs.
The standalone cross-border calculation handles collateral and dividend
withholding. This waterfall has no collateral or withholding calculation.
Provide the distribution cap and floor as supplied terms.

Results include gross cash-account receipts and payments, each reserve's
opening balance, draws, top-ups, closing balance and gap, actual facility
service by funding source, opening and closing cash arrears, and requested,
paid and unpaid gross distributions. Reconcile total opening unrestricted
and reserve cash plus CFADS to total closing cash plus actual service and
distributions. Internal reserve top-ups cancel from that identity. Closing
arrears and liquidity or reserve shortfalls are period-end positions.

This service-phase projection uses supplied payment schedules, operating
cash, reserve terms and permitted distribution amounts. It models neither
intraperiod liquidity nor facilities with individually earmarked reserve
accounts or pro rata ranking. It does not recalculate debt principal after
a default, allocate arrears between interest and principal, accrue default
interest, determine covenants or legal permissions, or calculate taxes.
Use separately evidenced schedules for construction, new draws, refinancing,
hedge collateral and other cash movements outside the supported order.

Independent reference
---------------------

Run ``uv run --locked python docs/examples/debt/project_waterfall.py``, or
download :download:`the example <../examples/debt/project_waterfall.py>`
to an unrelated working directory and run it with Python
from a clean candidate wheel install. The synthetic amounts are all pence,
and the tolerance is zero pence.

The six periods start with 15 unrestricted and reserves of 20 and 15.
Period 1 adds CFADS of 40. S2 is paid 40, then S1 uses the remaining 15
unrestricted plus 10 from reserve A and 5 from B. Neither reserve can be
refilled. Period 2 has CFADS of −35. S2 draws A4 and B6. S1 draws B4 and
carries 4 in arrears. The operating deficit of 35 carries separately.

Period 3 adds 88 to the unrestricted deficit. S2 receives 8 and S1
receives 7 plus its arrears of 4, leaving 34. Reserve A takes 24 and B
takes 10, leaving B 10 short. Period 4 adds 60. Senior service uses 20
and B takes 10. Shareholder loan H uses 26, including 14 carried, and
junior J receives 4 of 35 due. Period 5 adds 100. Senior service uses 20,
H uses 5, and J takes 41 including its carried 31. The cap permits 25
of the 34 remaining, leaving 9. Period 6 adds 31, with all 40 retained
because the cap is zero. The two reserve balances finish at 30 and 20.
Total opening cash of 50 plus CFADS of 284 equals senior service of 143,
subordinate service of 76, gross distributions of 25 and closing cash of 90.
