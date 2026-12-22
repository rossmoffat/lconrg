Financing coverage and equity returns
=====================================

Use the Python API to sense-check a workbook's coverage and equity outputs.
Choose the same currency, units, timing, debt perimeter and cash account
eligibility as the workbook. Enter signed cash flows before debt service,
eligible principal outstanding at valuation, and contractual principal and
interest due. Use explicit zeros for eligible accounts with no cash and
periods with no amounts due. Include maturity and project-end observations.
If a workbook period straddles maturity, separate the cash on either side.

* DSCR divides eligible cash flow available for debt service (CFADS) by that
  period's contractual principal and interest due. A zero denominator gives
  an unavailable ratio with a reason. Negative eligible CFADS stays negative.
* LLCR discounts eligible CFADS strictly after valuation through maturity,
  inclusive. PLCR discounts through project end, inclusive. Both divide
  by eligible principal outstanding at valuation and are unavailable when
  that balance is zero.
* Gearing is eligible debt divided by eligible debt plus contributed equity
  capital at valuation. It is unavailable when both are zero.
* Equity NPV and IRR use a separate signed investor cash schedule. Enter
  contributions as negative and proceeds as positive. Use the equity discount
  rate for NPV. Read the IRR status before using a scalar rate.

Use calendar years for annual compounding or exact dates with ACT/365F
(elapsed days divided by 365). Use effective annual rates consistent with
the supplied real or nominal cash. Observed payments and restricted balances
are audit fields. The calculation covers contractual service and supplied
cash and excludes reserve credit, arrears, recovery, post-default terms,
covenant tests and debt sizing.

Synthetic sterling workbook check
---------------------------------

All amounts are in £m. At valuation, debt and contributed equity capital
are 100 each. Contractual principal is 50 in each loan year and interest is
10 and 5. Year one actual service paid is 45 against 60 due, a shortfall of
15. A separate closing restricted balance of 20 gets no credit. Later actual
service is unknown. The loan matures in year two. Year three is the project tail.

.. code-block:: python

   import pandas as pd
   from lconrg import CoveragePeriod, calculate_financing_returns

   result = calculate_financing_returns(
       [
           CoveragePeriod(2028, {"operations": 45}, 50, 10,
                          service_paid=45, restricted_cash_balance=20),
           CoveragePeriod(2029, {"operations": 66}, 50, 5),
           CoveragePeriod(2030, {"operations": 36.3}, 0, 0),
       ],
       eligible_accounts=["operations"],
       valuation=2027,
       maturity=2029,
       project_end=2030,
       eligible_debt=100,
       equity_capital=100,
       coverage_discount_rate=0.10,
       equity_cash_flows={2027: -100, 2028: 230, 2029: -132},
       equity_discount_rate=0.10,
   )
   audit = pd.DataFrame(
       {
           "period_end": row.end,
           "eligible_cfads_gbp_m": row.dscr.numerator,
           "contractual_service_gbp_m": row.dscr.denominator,
           "observed_service_gbp_m": row.service_paid,
           "restricted_balance_gbp_m": row.restricted_cash_balance,
           "dscr": row.dscr.value,
           "dscr_reason": row.dscr.reason,
           "in_loan_life": row.in_loan_life,
           "discount_factor": row.discount_factor,
           "pv_cfads_gbp_m": row.discounted_cfads,
       }
       for row in result.periods
   ).set_index("period_end").convert_dtypes()

The hand control divides 45 by 60 and 66 by 55 to give 0.75× and 1.20×.
The year-three DSCR is unavailable with reason ``after_maturity``. The
annual coverage PVs are 450/11, 600/11 and 300/11. The loan and project
numerators are 1050/11 and 1350/11 respectively. Dividing each by 100 gives
21/22 for LLCR and 27/22 for PLCR. Gearing is 100/200.

For the independent equity cash schedule the NPV at 10% is
−100 + 230/1.1 − 132/1.1² = 0. Multiplying the zero-NPV equation by
(1 + r)² gives −100(r − 0.1)(r − 0.2) = 0. Both 10% and 20% solve it.
The API reports ``multiple`` and leaves the scalar IRR unavailable.

Using 31 December 2027 through 31 December 2030 as exact dates yields
366, 731 and 1096 elapsed days at the period ends. Multiplying each
annual CFADS PV by 1.1 raised to −1/365 gives dated loan and project PVs
of £95.42962325682175m and £122.69522990162797m. The dated equity NPV
is −£0.02610896904388m. Its two IRRs are approximately 0.10339792770066
and 0.19258578626372. Use full cash and rate precision for reconciliations.
