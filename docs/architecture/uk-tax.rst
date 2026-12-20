Standalone UK corporation tax
=============================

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
  those debits. See `CTA 2009 s297`_, `TIOPA 2010 s392`_ and
  `HMRC interest capacity`_.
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
  positive charge. The caller chooses the bank date. See `TMA 1970 s59D`_
  and `HMRC payment dates`_.

The API rejects unsupported dates, elections, opening restricted interest
and eligible interest above £2m. Cases requiring separate capital gains
analysis, external interest determinations, CT instalments or special
regimes are outside this profile. The current slice rejects profits above
the £1.5m ordinary-payment screen after relief on either basis. VAT and
withholding must be explicitly excluded. The profile excludes groups,
associates, AIA, first-year allowances, full expensing, small-pool claims,
cessation, short periods, loss transfers, capital losses, carry-back and
other loss allowances. Sources and status checked 20 December 2026.
`Finance Bill 173`_ is reported as a bill in the Commons and supplies no
defaults here.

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
Both combined cases exceed the ordinary payment scope and a zero allocation
requires separate treatment. See `HMRC loss restriction`_.

Specialist review
-----------------

**HUMAN SPECIALIST REVIEW REQUIRED before #163 acceptance.** Check the
interactions between eligibility, finance, loss claims and payment regime,
the hybrid rule and penny policy, and the treatment of a disposal within a
continuing trade. Compare the inputs, independent arithmetic, installed
wheel rows and rejection cases at the reviewed Git revision. Record the
scope and any unresolved differences with the specialist decision. This
slice supplies analyst workbook evidence.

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
