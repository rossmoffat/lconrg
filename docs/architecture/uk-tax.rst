Standalone UK tax schedules
===========================

Use :func:`lconrg.calculate_tax` to compare unlevered and actual financing
assumptions with a nominal GBP workbook. The result links each accounting
period to operating and financing sources, pool movements, loss vintages,
daily financial-year shares, liability and dated cash. Enter amounts in
integer pence. The model assumes the caller has already established tax
recognition, eligibility dates and whether interest accruals qualify as trade
debits. Capture the basis and evidence for those decisions in the input.

The ``uk-ct-2025-26-v1`` profile covers consecutive 12-month periods wholly
within 1 April 2025 to 31 March 2027. Confirm one UK-resident GBP company
carrying on one continuing ordinary trade with no group or associates,
augmented profits equal to taxable profits, and entitlement to all included
reliefs. Operating values exclude recoverable VAT, finance, capital spend
and disposal proceeds. Remove book depreciation and gains or losses before
entering the trade bridge. Supply explicit operating and finance zeros
where applicable. Cash dates and recognition dates serve separate purposes.

Rules and evidence
------------------

* Ordinary full writing-down allowances apply to the continuing trade's
  main and special pools. Pool movements deduct the evidenced proceeds of
  whole, unconnected market sales and recognise excess disposal value over
  available expenditure as a balancing charge. The special rate is 6%
  throughout the profile. The main rate is 18% through 31 March 2026 and
  14% from 1 April. Multiply the exact daily blended rate by 10,000 and
  round up to the next whole basis point before applying a hybrid rate.
  See `CAA 2001 ss55–56`_, `ss61–62`_, `s104D`_, `s247`_,
  `Finance Act 2026 s28`_ and `HMRC hybrid rates`_.
* Each basis rolls eligible opening vintages and its own new losses. The
  assumed maximum claim takes the smaller of available losses, positive
  profit, and £5m plus half the excess profit over £5m. Allocate oldest
  first and floor the limit to pence. This applies to the stipulated
  eligible post-1 April 2017 losses with the full standalone allowance.
  See `CTA 2010 s45A`_, `s269ZD`_, `HMRC standalone allowance`_ and
  `HMRC loss restriction`_.
* Actual financing accepts evidenced eligible trade debits up to £2m for
  the aligned standalone year where the debits represent the entire
  worldwide group's net tax-interest expense. The counterfactual removes
  those debits. Above £2m or with an opening restriction, pass a
  ``TaxInterestDetermination`` with provenance for the aligned standalone
  period and its externally calculated capacity and gross disallowance.
  The validated restriction equals excess eligible debit over that capacity.
  Any reactivation needs the separate, evidenced reporting-company limit
  and allocation. Apply the smaller of that limit and the opening stock.
  Each period returns opening, disallowed, reactivated, deductible and
  closing amounts. See `CTA 2009 s297`_, `TIOPA 2010 s392`_,
  `HMRC interest capacity`_ and `HMRC reactivation`_.
* In both covered financial years the small profits rate is 19% through
  £50,000. The main rate is 25%, with marginal relief between £50,000 and
  £250,000 at the standard fraction 3/200. Divide the full calculation by
  days across a straddle and sum before rounding. The result exposes exact
  fractional pence on the financial-year rows. Per-pool allowances and
  the final liability round to the nearest penny, ties up, for workbook
  reconciliation. See `FY2025 rates`_, `FY2026 rates`_, `CTA 2010 Part 3A`_
  and `HMRC marginal relief`_.
* Accrue CT at the accounting period close. The ordinary nominal deadline
  for month ends is the first day of the tenth following month. Provide
  a projected bank date after close and on or before that date for each
  positive charge. For a confirmed large-company full-year regime with
  profits above £1.5m and up to £20m, supply a separate
  ``TaxInstalmentPlan`` on each applicable basis. The evidence must cover
  prior-period status and exceptions. The model supports the ordinary
  single payment for profits above £1.5m and up to £10m when the same
  basis has a preceding covered full year at or below £1.5m. Unknown
  prior-year facts do not establish that exception. Output for recognised
  instalment cases provides all four nominal
  deadlines and associated cash postings in ``settlements``. The legacy
  ``payment`` field holds the single ordinary payment where applicable.
  Round cumulative quarters to pence and take the difference between them.
  This is a fixed liability projection. See `TMA 1970 s59D`_,
  `HMRC payment dates`_, `SI 1998/3175`_, `HMRC first large year`_
  and `HMRC instalments`_.

The profile excludes associated companies, most group cases, very large
companies, first-large exceptions with unavailable prior-year facts, short
periods, revised instalment estimates, special regimes and bank holiday
adjustments. It also excludes capital gains analysis, AIA, first-year
allowances, full expensing, small-pool claims, cessation, loss transfers,
carry-back and other loss allowances. An external interest calculation
supplies the applicable capacity and reactivation limit. Verify the source
before running the case. Sources and status checked 20 December 2026.
`Finance Bill 173`_ remains at the Commons stage and supplies no defaults here.

VAT and withholding
-------------------

Choose explicit coverage on ``UKTaxScope``. For VAT provide documented
``UKVAT`` inputs and confirm a complete domestic standard-rated, fully
recoverable invoice-basis case. Each invoice supplies a tax point,
evidence available in the same return quarter, a projected cash date
and an original net cash posting ID. The specified VAT is 20% in exact
pence. The return liability is output VAT less recoverable input VAT.
The ordinary online payment deadline is the end of the following month
plus seven days. For a net credit provide a projected refund date.
The schedule supports complete calendar quarters within the case. Special
schemes, rate and invoice-rounding variation, partial recovery, imports,
reverse charge, groups and advance cash before the supplied tax point fall
outside the profile. The caller determines the legal tax point and recovery
eligibility. See `VATA s2`_, `VATA s6`_, `VATA s25`_ and `HMRC VAT deadlines`_.

A purchase also requires ``VATPurchaseTerms`` with physical supply,
VAT invoice issue and contractual payment due dates. The evidence must
cover a single, undisputed supply and a single full settlement. The
ordinary section 6 rule uses a qualifying invoice within 14 days of
supply, otherwise the basic supply date. The input VAT repayment date
is six calendar months after the later of that statutory supply date
and the date the consideration became payable. Payment by that date
preserves the ordinary initial credit. If unpaid at that date, the model
reduces allowable input tax in that return and restores it in the supplier
payment return, given evidence of filing and cash settlement of the
clawback return before paying the supplier. Provide each HMRC settlement
date separately. A refund cannot precede a supplied filing date.
The calculation rejects incomplete return windows,
same-quarter repayment and restoration, adjustments with a zero-balance
clawback return, special tax-point rules, and unresolved cases. Partial
payment, disputes, insolvency and non-cash settlements remain outside the
profile. See `VATA s26A`_, `VAT regulations 172F–172I`_,
`HMRC Notice 700/18 section 4`_ and `HMRC VAT supply date`_.

For withholding supply a complete ``UKWithholding`` inventory of gross
GBP yearly UK-source interest paid during the supported dates from
6 April 2025 to 31 March 2027 inclusive. Interest inputs enforce the
same dates before exposing a withholding amount. A qualifying payment
within the window may have its CT61 deadline after the window. Each item
identifies the original cash
posting and evidenced treatment. Deduct the 20% savings basic rate in
exact pence where the duty applies. The UK corporate exception requires
a documented beneficial owner, reasonable belief and absence of a
contrary direction. Reject treaty, gross-up, deemed payment and other
special arrangements. Ordinary CT61 return periods intersect the
accounting period and the calendar quarter. Show separate tax-year
details when 6 April falls inside a return. Remit deductions within
14 days of each return close. See `ITA 2007 s874`_, `ITA exceptions`_,
`ITA collection`_, `FA 2025 savings rate`_ and `FA 2026 savings rate`_.

``TaxSchedule.postings`` shows actual corporation tax and HMRC settlement
cash. Use ``combine_cash`` for the complete projection. The method matches
each ancillary source by ID, account, date and amount, adds VAT to validated
net invoice cash, and replaces gross interest with net lender cash. Pass
all original postings once and ensure their source classifications are
complete. A duplicate application, gross invoice, net lender input or
transfer used as a source raises an error. Deducted interest for CT is
computed from classified accruals. Withholding only changes settlement.
The actual cash API rejects this schedule's hypothetical CT cash.

Worked reference
----------------

Run ``uv run --locked python samples/uk_tax.py``. The synthetic first year
takes £18,000 main and £3,000 special allowance and creates £20,000
unlevered or £30,000 actual loss. In year two the £30,000 sale leaves
£52,000 available in the main pool. At 14% the allowance is £7,280. The
special pool yields £2,820. Closing values are £44,720 and £44,180.
After using the first-year losses, taxable profits are £80,000 unlevered
and £60,000 actual. Within the marginal band these give £9,500 plus
26.5% of £30,000 and £10,000 respectively. Charges are £17,450 and £12,150
with the same 1 January 2028 nominal deadline. The example assumes
payment on 30 December 2027 and uses the actual posting to reconcile
£20,000 opening cash to £7,850. Use ``TaxSchedule.combine_cash`` once
to add actual tax to existing projected cash postings. The unlevered
liability and posting remain available on their own period rows.

A separate calendar 2026 fixture checks the 14.99% main rate. The year
from 1 July 2025 to 30 June 2026 provides a tighter test. Its 274 days at
18% and 91 days at 14% give 17.0027397…%, rounded up to 17.01%.
On £10m that gives a £1,701,000 allowance and £8,299,000 closing pool.
Both are checked exactly in pence.

For future instalment and allocation coverage, add £13,701,000 of
pre-allowance profit and £10m of eligible opening losses to the July
case. The remainder before carried-forward relief is £12m. With a £5m
allowance, use £8.5m and carry £1.5m, yielding £3.5m taxable and £875,000
at the stipulated 25%. With a zero allocation, use £6m and carry £4m,
yielding £6m taxable and £1.5m at 25%. These are reference arithmetic.
The £5m allowance case requires a confirmed instalment regime to project
cash. The zero allocation remains outside the standalone loss profile.
See `HMRC loss restriction`_.

In the independent large-company example a confirmed accounting period
from 1 April 2026 to 31 March 2027 has £3.5m taxable profit and £875,000
liability. Four £218,750 instalments fall due on 14 October 2026 and
14 January, 14 April and 14 July 2027. If paid on those dates, £437,500
has been paid at close. At exactly £20m of profits, the corresponding
liability is £5m in four £1.25m instalments. A known first large year
with £2m taxable after a full prior year at £0 has a £500,000 single
payment due 1 January 2028 for the same accounting period. The independent CIR case applies £2.4m capacity
to £3m eligible debit and carries £600,000 restricted. In the next year,
£900,000 debit plus £300,000 independently evidenced reactivation gives
£1.2m deductible and £300,000 restricted at close.

In the ancillary case the September quarter records output VAT of £2,000
and recoverable input VAT of £600. The bank pays £1,400 on 6 November
2026, before receipt of the sale cash on 1 December. £1,000 gross interest
on 15 October becomes £800 paid to the lender and £200 payable to HMRC
by 14 January 2027. Opening cash £20,000, net sale £10,000, net purchase
£3,000 and gross interest £1,000 reconcile to £26,000 after all settlements.
The evidenced corporate exception preserves final cash. Omitting the sale
and assuming the £600 VAT refund on 20 November leaves £16,000.
A further VAT fixture uses a £100,000 purchase with £20,000 input VAT
and supply, invoice and contractual due date of 15 January 2026.
It credits £20,000 in Q1. Payment after 15 July triggers a £20,000 Q3
clawback. With the Q3 return filed and paid on 6 November, full supplier
settlement on 3 December restores £20,000 in Q4. VAT routing remains
in the allowable input column throughout. Run the regressions with
``uv run --locked pytest -q tests/test_uk_tax.py``.

Specialist review
-----------------

**HUMAN SPECIALIST REVIEW REQUIRED before #163 acceptance.** Check the
interactions between eligibility, finance, loss claims and payment regime,
the hybrid rule and penny policy, the disposal treatment, the evidenced
CIR attribution and reactivation, the instalment classification, VAT
tax points and recovery, and the certainty of withholding classifications. Compare the inputs, independent arithmetic, installed
wheel rows and rejection cases at the reviewed Git revision. Record the
scope and any unresolved differences with the specialist decision. These
fixtures supply analyst workbook evidence.

.. _CAA 2001 ss55–56: https://www.legislation.gov.uk/ukpga/2001/2/section/56
.. _ss61–62: https://www.legislation.gov.uk/ukpga/2001/2/section/61
.. _s104D: https://www.legislation.gov.uk/ukpga/2001/2/section/104D
.. _s247: https://www.legislation.gov.uk/ukpga/2001/2/section/247
.. _Finance Act 2026 s28: https://www.legislation.gov.uk/ukpga/2026/11/section/28/made
.. _HMRC hybrid rates: https://www.gov.uk/hmrc-internal-manuals/capital-allowances-manual/ca23222
.. _CTA 2010 s45A: https://www.legislation.gov.uk/ukpga/2010/4/section/45A
.. _s269ZD: https://www.legislation.gov.uk/ukpga/2010/4/section/269ZD
.. _HMRC standalone allowance: https://www.gov.uk/hmrc-internal-manuals/company-taxation-manual/ctm05130
.. _HMRC loss restriction: https://www.gov.uk/hmrc-internal-manuals/company-taxation-manual/ctm05010
.. _CTA 2009 s297: https://www.legislation.gov.uk/ukpga/2009/4/section/297
.. _TIOPA 2010 s392: https://www.legislation.gov.uk/ukpga/2010/8/section/392
.. _HMRC interest capacity: https://www.gov.uk/hmrc-internal-manuals/corporate-finance-manual/cfm95220
.. _FY2025 rates: https://www.legislation.gov.uk/ukpga/2024/12/crossheading/corporation-tax-charge-and-rates-etc
.. _FY2026 rates: https://www.legislation.gov.uk/ukpga/2025/8/part/1/crossheading/corporation-tax-charge-and-rates?timeline=false
.. _CTA 2010 Part 3A: https://www.legislation.gov.uk/ukpga/2010/4/part/3A
.. _HMRC marginal relief: https://www.gov.uk/hmrc-internal-manuals/company-taxation-manual/ctm03925
.. _TMA 1970 s59D: https://www.legislation.gov.uk/ukpga/1970/9/section/59D
.. _HMRC payment dates: https://www.gov.uk/hmrc-internal-manuals/company-taxation-manual/ctm01800
.. _Finance Bill 173: https://bills.parliament.uk/bills/4316

.. _HMRC reactivation: https://www.gov.uk/hmrc-internal-manuals/corporate-finance-manual/cfm98620
.. _HMRC instalments: https://www.gov.uk/guidance/corporation-tax-paying-in-instalments
.. _VATA s2: https://www.legislation.gov.uk/ukpga/1994/23/section/2
.. _VATA s6: https://www.legislation.gov.uk/ukpga/1994/23/section/6
.. _VATA s25: https://www.legislation.gov.uk/ukpga/1994/23/section/25
.. _HMRC VAT deadlines: https://www.gov.uk/submit-vat-return
.. _ITA 2007 s874: https://www.legislation.gov.uk/ukpga/2007/3/section/874
.. _ITA exceptions: https://www.legislation.gov.uk/ukpga/2007/3/part/15/chapter/11/2025-03-20
.. _ITA collection: https://www.legislation.gov.uk/ukpga/2007/3/part/15/chapter/15
.. _FA 2025 savings rate: https://www.legislation.gov.uk/ukpga/2025/8/part/1/enacted/data.xht
.. _FA 2026 savings rate: https://www.legislation.gov.uk/ukpga/2026/11/section/3

.. _SI 1998/3175: https://www.legislation.gov.uk/uksi/1998/3175/body
.. _HMRC first large year: https://www.gov.uk/hmrc-internal-manuals/company-taxation-manual/ctm92530
.. _VATA s26A: https://www.legislation.gov.uk/ukpga/1994/23/section/26A
.. _VAT regulations 172F–172I: https://www.legislation.gov.uk/uksi/1995/2518/part/19B
.. _HMRC Notice 700/18 section 4: https://www.gov.uk/guidance/relief-from-vat-on-bad-debts-notice-70018#repayment-of-input-tax-when-supplies-are-not-paid-for-clawback
.. _HMRC VAT supply date: https://www.gov.uk/hmrc-internal-manuals/vat-bad-debt-relief/vbdr5300
