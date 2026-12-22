Annual debt sizing and sculpting
================================

Use :func:`lconrg.size_debt` to size one fully amortising facility with a
single draw at the start of year one, a fixed effective annual interest rate
and payments at each year end. Supply annual cash flow available for debt
service (CFADS) and eligible cost in the same currency and units. The function
uses the first ``tenor`` annual amounts and requires an observation for each
loan year. Enter a decimal gearing limit from zero to one. Both coverage
ratios must be at least one for this cash-serviced facility.

For each year, divide positive adjusted CFADS by the higher of target and
minimum DSCR to find the service ceiling. Nonpositive cash gives a zero
ceiling. Discount all the ceilings to the start of year one to obtain the
unconstrained PV. Discounting alone can overstate debt when a year has
insufficient cash to pay current interest.

For a year with service ceiling ``S``, rate ``r`` and maximum sustainable
closing principal ``C``, opening capacity is the lesser of
``(S + C)/(1 + r)`` and ``S/r``. At zero interest only the first bound
applies. Work backwards from zero closing principal at maturity. Take the
lesser of the resulting opening capacity and eligible cost times maximum
gearing. The result reports the active opening-debt limits and records
exact ties. The DSCR limits govern the service ceilings even when gearing
or cash interest limits the funding amount.

To sculpt payments, start from service scaled in proportion to the remaining
unconstrained PV. For each year, constrain the resulting closing principal
to a balance the remaining years can repay, while paying current interest,
preserving nonnegative principal repayment and respecting the current ceiling.
The period audit gives input and adjusted CFADS, each cap and discount
factor, opening and closing debt, service components and achieved DSCR.
DSCR is unavailable when service is zero. Zero debt capacity yields
``infeasible`` and no funded amount.

Cash feedback
-------------

Supply ``feedback`` to recalculate cash effects from each trial. The callable
receives the tuple of trial period rows, including interest and service.
It returns one :class:`lconrg.DebtSizingAdjustment` per loan year. Each
signed tax or reserve cash movement is incremental to the original CFADS
and replaces the prior trial's adjustment. For example, a lower tax payment
adds cash and a reserve deposit forgoes cash. A restricted reserve balance
does not itself supply eligible cash. Cash eligibility and any tax or reserve
rules are supplied by the caller.

The first trial uses zero adjustments. Each signed residual is proposed
cash minus applied cash, checked separately for tax and reserve in each
year. ``tolerance`` is an absolute cash tolerance in the input units.
A fixed point is accepted when every residual is within tolerance.
``max_iterations`` counts trial sizing passes, including the first.
The last trial and residuals remain available when the budget is exhausted.
A ``non_converged`` result supplies no funded amount.

The interface uses annual periods and unrounded planning amounts. Contractual
minor-unit rounding, dated or floating-rate facilities, other debt tranches,
covenant actions and default rules are outside this sizing calculation.
Keep the selected base debt and service as explicit financing terms when
testing later stresses. The existing debt, coverage and cash waterfall
entry points continue to use supplied terms.

Synthetic two-year check
------------------------

Run ``uv run --locked python docs/examples/debt/size_debt.py``.
The example calls the same public Python entry point as an installed wheel.
All cash is in £m. Supply 66 each year, 1.20× target and minimum DSCR,
a 10% annual rate, and eligible cost of 150 with maximum gearing of 60%.

Each service ceiling is 55. The unconstrained PV is
``55/1.10 + 55/1.10² = 1050/11``, or 95.45454545. Gearing caps debt at 90.
The borrowing amount is 33/35 of the unrestricted PV, so each sculpted
payment is 363/7, or 51.85714286. In year one, interest is 9 and repayment
is 300/7, leaving 330/7. In year two, interest is 33/7 and remaining
principal of 330/7 is repaid. Each period gives 14/11 coverage and the final
balance is exactly zero. Check cash to 1e-8 £m and ratios and factors to
1e-12 absolute.

For uneven cash of 6 and 132, the service ceilings of 5 and 110 still have
a PV of 1050/11. Opening interest caps borrowing at 50, yielding payments
of 5 and 55. With negative first-year CFADS the positive-rate loan has
zero capacity. A separate one-year feedback control starts with CFADS 66.
A cash tax saving equal to 20% of interest and reserve funding equal to 8%
of service gives ``1.20 × 1.10 × debt = 66 + 0.02 × debt − 0.088 × debt``,
or debt of 16500/347. Offsetting feedback movements still leave residuals
when their aggregate effect on CFADS is zero.
