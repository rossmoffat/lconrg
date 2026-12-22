Frozen financing stress replay
==============================

Use :func:`lconrg.freeze_financing` to turn a successful annual sizing
into contractual terms at financial close. Supply the sizing cash and
eligible cost in minor units of the debt currency. The close freezes
the commitment, planned principal, payment and reset dates, opening
cash and reserves, reserve requirements, and the workout policy. Save
the versioned JSON from :meth:`lconrg.FrozenFinancing.to_json` and load
it with :meth:`lconrg.FrozenFinancing.from_json` for later runs.
:func:`lconrg.replay_financing` needs the saved terms and a scenario
path. Every scenario starts with the same committed principal.

Contract and scenario inputs
----------------------------

Use one fully drawn senior facility in GBP, EUR or USD in a single
project company. Supply annual payment dates on the close anniversary.
The commitment is rounded down to a minor unit. Before maturity, sum
the audited principal amounts at the precision of the sizing output,
then round that cumulative amount down. The remaining principal is
due at maturity. Re-test coverage on the resulting minor-unit schedule.

An initial annual coupon in whole basis points applies to the first
payment. At each frozen reset date, supply the scenario's fixing.
The fixing plus the frozen margin applies from the following annual
period until the next reset. Planned principal remains on the close
schedule. Prior sweeps and arrears can cap the principal newly due.
A follow-up close after maturity carries unpaid balances without
accruing new coupon or scheduling additional principal.
The coupon audit shows the contractual rate path. The workout row
records the interest actually due, including zero after an earlier
economic default.

Supply signed operating CFADS at each close. This can reflect lower
production and reconciled operating costs and tax cash. With a foreign
operating currency, supply the direct quote on that close in units of
functional currency per unit of operating currency. The converted
cash rounds to the nearest minor unit with ties away from zero.
The FX path changes operating cash in the company ledger. Debt and
restricted reserves use the functional currency.

The :doc:`debt-workout` rules determine service paid, reserve draws and
replenishment, payment priority, covenant lock-ups, sweeps, default
and recoveries. Restricted cash and sponsor cure are liquidity support.
The covenant and sizing coverage tests use operating CFADS and new
contractual service. Each replay also checks cash interest capacity,
reserve funding, service arrears, the original gearing cap and debt
paid by maturity. Cash interest capacity uses positive CFADS divided
by the frozen effective sizing DSCR. A close without new service has
unavailable coverage and interest-cap tests.

The supported scope uses one net operating source currency and one
debt and reserve currency. Cross-currency debt or collateral, multiple
facilities, mixed source currencies, reserve feedback in sizing,
intraperiod payment and fixing dates, and refinancing require separate
models. Scenario operating cash excludes reserve transfers, cures
and recovery proceeds. The API accepts reconciled totals, with
eligibility and source verification remaining with the caller.

Worked reference
----------------

Run ``uv run --locked python docs/examples/debt/frozen_financing.py``
or :download:`download the example <../examples/debt/frozen_financing.py>`
and run it with a clean installed wheel from another directory. The
synthetic three-year sterling commitment uses pence and exact rational
coverage. The maturity is 31 December 2029, with a recovery observation
on 31 December 2030.

A 1.20× coverage requirement gives annual service ceilings of 390, 360 and
330 pence. Their present value at 10% is exactly 900 pence, which
equals the 60% limit on 1,500 pence of eligible cost. Subtract interest
of 90, 60 and 30 pence from the ceilings to get three committed
principal instalments of 300 pence. These are the terms in all four
paths.

- In the base path, 468 pence of CFADS less 390 service leaves 78 in
  2027. The sweep takes 29 above the 20-pence floor. The next year's
  service uses interest of 57 on surviving principal of 571.
  The 2028 sweep of 37 leaves 234 principal with 23 interest due at
  maturity. All three covenant tests pass. The reserve stays at 60.
- Lower production reduces the 2027 and 2028 operating cash to 250
  and 300. A 20-pence draw each year leaves principal arrears of 120
  and 172. Both covenant tests fail. The second unpaid close on
  31 December 2028 accelerates 300 more principal. The 472 claim
  falls to 56 after paying 396 operating cash and drawing the final
  20 restricted pence in 2029. Forty pence of 2030 recovery leaves
  16 unpaid.
- At 0.75 GBP per EUR, the same source CFADS gives 351, 324 and 297
  pence. The covenant fails in 2027 and 2028, with 19 and 37 in
  arrears after the same authorized reserve draws. Acceleration
  on 31 December 2028 leaves 337 due. Operating cash of 297 and
  the final reserve draw of 20 leave 20 unpaid at maturity.
  Recovery of 40 clears the debt in 2030 and leaves 20 unrestricted.
- A 2,000-basis-point fixing at 31 December 2027 leaves that payment
  unchanged. In 2028, interest of 114 and principal of 300 give
  432/414 coverage and a covenant breach. The reserve stays funded
  and service stays current, allowing a nine-pence sweep. At maturity,
  396/314 coverage clears the lock and principal is fully paid.

The example checks the contractual and actual cash at zero-penny
tolerance. The independent reference checks coverage as exact
fractions and reconciles the dates, debt and combined cash for every
close. A payment default, covenant breach or reserve gap remains
visible even when a later recovery pays the balance.
