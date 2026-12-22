Covenants and economic debt workout
===================================

Use :func:`lconrg.calculate_debt_workout` for a single project company
in one functional currency. Supply signed CFADS reconciled outside the
model, strictly increasing inclusive close dates, opening unrestricted
cash, restricted reserve balances and per-facility principal and arrears.
Amounts are nominal integer minor units. Schedule closes at payment dates
when the timing of a missed payment matters.

Before an economic default
--------------------------

Supply a period coupon in basis points and planned principal per facility.
Interest equals opening outstanding principal times the period coupon,
rounded half up to a minor unit. Unpaid interest earns no interest.
New principal due is capped at the unmatured principal balance, so prior
sweeps can shorten repayment. The output reports new principal and interest
due separately.

The covenant uses exact aggregate CFADS divided by new contractual service
for the included facilities. Opening arrears, sponsor funding, reserve
draws and sweeps do not enter the ratio. A threshold of 12,000 basis points
requires 1.20×. Equality passes. Zero new service gives an unavailable
ratio and leaves the other lock conditions in force.

The :doc:`project-waterfall` supplies the cash allocation rules. Pay senior
facilities in rank from positive unrestricted cash, then from eligible
opening reserves in reserve rank and within the supplied limits. Top up
reserves only after senior service is current. Unpaid senior service or
reserve gaps block junior and shareholder service, which share a tier.
Within each facility, pay accrued interest before due principal.

A sponsor contribution enters unrestricted liquidity before allocation
and stays separate from CFADS. It cannot exceed the sum of projected debt
arrears, reserve gaps and negative liquidity at that close without the
contribution. The cap can leave residual arrears if higher unrestricted
cash preserves restricted cash above its funding target.

Once service and reserves are current, apply the sweep percentage to
cash above the sweep floor, rounding down. Apply it to remaining senior
principal in rank. The sweep can operate during a ratio breach. Distribute
after the sweep, subject to the request, explicit cap, cash floor and
absence of a ratio breach, arrears, reserve gap or cash deficit. A denied
request creates no payable. A cleared lock after a locked close is cured.

Economic default and recovery
-----------------------------

The first close reaching the specified consecutive unpaid-service count
records the default date and accelerates all outstanding principal.
A ratio breach alone does not advance the count. A current close resets
the count before default. It starts at the first supplied close and holds
at the event value after default. Acceleration leaves the event close's
cash allocations unchanged.

Subsequent closes use accelerated debt balances in place of scheduled
coupons and amortization. Supply net external asset realizations separately
from CFADS and reserve movements. Enter each receipt once in its settlement
period. The API accepts reconciled totals without source provenance.
Explicit noncash write-downs reduce due facility principal and interest
before cash allocation. Excessive write-downs are rejected.

Unrestricted cash after operating deficits and authorized opening reserve
draws pay the senior facilities in rank. Subordinate facilities use
unrestricted cash only. Interest precedes principal. Each draw reduces
the carried reserve balance once. The model keeps unpaid principal,
unpaid interest and unused cash explicit. Reserve replenishment, sweeps
and distributions cease after default. There is no reinstatement.

The supported restructuring is a concession on accelerated amounts.
Intraperiod liquidity, new debt, rescheduling, refinancing, default
interest, fees, pro-rata security, earmarked reserves, currency conversion,
tax, collateral valuation and legal enforcement require separate models.
A legacy cash service total cannot supply the split between principal and
interest. The existing debt, coverage and cash waterfall APIs retain
their original contracts.

Worked reference
----------------

Run ``uv run --locked python docs/examples/debt/debt_workout.py`` or
:download:`download the example <../examples/debt/debt_workout.py>` and
run it from another directory with a clean installed wheel. The sterling
control uses zero-pence tolerance and exact rational DSCR.

The project starts with 120 senior and 40 junior principal and 30
restricted cash. In period 1, new service is 46 and CFADS is 5.
The authorized draw of 10 adds to the 5 unrestricted. Senior debt
receives 12 interest and 3 principal, leaving 17 unpaid principal.
Junior service of 14 remains unpaid. The reserve closes at 20 and
DSCR is 5/46.

Period 2 receives 55 CFADS and a 22 sponsor contribution. The senior
receives 49, including its arrears, 10 replenishes the reserve and the
junior receives 18. DSCR of 55/36 clears the 1.20× test and releases
the lock. Period 3 has 60 CFADS and 26 service. The sweep is 50% of
the remaining 34 above the four-penny floor, or 15. The distribution
cap pays 12, leaving 7 unrestricted.

Periods 4 and 5 leave service unpaid twice. The first has CFADS
of −8 and draws 4 from restricted cash. The second close accelerates
35 senior and 15 junior principal. Total amounts due are 80 outstanding
principal and 14 unpaid interest.

Period 6 forgives 5 senior principal and 3 senior interest. A 15
realization first absorbs the one-penny operating deficit. The remaining
14 unrestricted combines with 20 authorized restricted cash to pay
5 interest and 29 principal. In period 7 the second realization of
40 pays 21 senior principal, 6 junior interest and 13 junior principal.
The junior balance of 12 remains due and the six restricted pence
have no eligible senior claim in period 8.

Opening restricted cash 30 plus CFADS 112, cure funding 22 and
realizations 55 equals debt cash payments 201, distribution 12 and
closing restricted cash 6. Principal 160 equals cash principal payments
128, sweep 15, forgiveness 5 and unpaid 12. The default claims of
94 reconcile to concessions of 8, cash recoveries of 74 and unpaid
principal of 12.
