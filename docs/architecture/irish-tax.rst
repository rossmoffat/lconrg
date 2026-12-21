Irish corporation tax schedules
===============================

Pass an :class:`lconrg.IrishTaxCase` to :func:`lconrg.calculate_tax`. The
``ie-ct-2025-26-v1`` profile uses EUR cents and covers one or both full,
consecutive calendar years 2025 and 2026. It returns actual and unlevered
CT accruals, dated preliminary and balance payments, same-trade loss
vintages, ordinary plant allowances, eligible interest and restricted interest. VAT and withholding
coverage is explicit in ``IrishTaxScope``. The Irish profile identifies all
payments and adjustments with their source records and keeps UK rates,
thresholds, dates and ancillary input types separate.

Eligibility and corporation tax
--------------------------------

Use a continuing Irish-resident company, one ordinary trade and one EUR
cash account. The evidence must affirm a full preceding accounting year
on each basis, zero opening losses and interest restrictions, maximum
same-trade carry-forward claims, no carry-back claim or other relief and
eligibility for the supported small-company current-year ROS basis.
Operating accruals are signed, pre-finance, tax-classified trade amounts.
Exclude book depreciation and capital, disposal, non-trading and VAT
amounts. Supply explicit zero operating or finance amounts where applicable.

* The ordinary trading rate is 12.5% in both dated years. The calculation
  exposes the exact fractional cent for each calendar year and rounds the
  period liability to the nearest cent, ties up, for workbook comparison.
  Under TCA s396, take the maximum evidenced available same-trade loss
  against the first available profit, euro for euro and oldest first.
  Track each loss's origin, creation, use and closing stock by basis.
  See `Finance Act 1999 s71`_, `Revenue CT basis`_, `TCA s396`_ and
  `Revenue trading losses`_.
* This profile requires preceding full-year CT of at most EUR 200,000
  on each basis. The threshold here excludes s239 income tax under
  Revenue's treatment in section 4 of its preliminary tax manual.
  For a covered year, project at least 90% of current CT on the earlier
  of 31 days before close and the 23rd of that month. Pay the remainder
  by the 23rd of the ninth following month. These are nominal ROS deadlines.
  The year-end CT accrual remains
  attributable to the year even though preliminary cash leaves before
  close. Use the supplied bank dates and round the preliminary amount up
  to a whole cent. The same dated plan, on the actual basis, also supplies
  s239 cash dates if covered. There is no opening credit or refund of
  preliminary tax. See `Finance Act 2012 schedule 4`_, `Revenue preliminary
  tax manual`_ and `Revenue CT filing`_.
* Part 35D applies to years commencing from 1 January 2022. The supported
  debit must be the whole evidenced exceeding borrowing cost, with no
  interest income, competing deduction category or special treatment.
  A full-year amount up to and including EUR 3m is exempt under s835AAC.
  Above EUR 3m, the supported ordinary 30% case requires externally
  evidenced single-rate tax EBITDA and confirmation that there are no
  applicable exemptions, interest-group or group-ratio elections, past
  spare capacity offsets, legacy debt, infrastructure exemptions or
  non-trading interest. Confirm that the statutory standalone exemption is
  unavailable. The model can calculate one entity separately even when that
  entity has an associate for Part 35D. In the supported bridge, add back
  eligible net interest and ordinary plant allowances to the relevant
  result before carried losses. EBITDA equals nonnegative pre-interest,
  pre-allowance operating profit. See the `Revenue ILR manual section 6.1`_.
  Floor 30% of tax EBITDA to whole cents, deduct up to that capacity, and
  report the disallowed amount as closing restricted interest. The EUR 3m
  threshold does not increase the capacity. A later modeled period with
  restricted interest carried in is rejected. The reported stock may
  contain both tax-reducing and loss-creating components and carries no
  assumption of future use. See `Finance Act 2021 s31`_, `Revenue Part 35D`_
  and `Revenue interest limitation`_.

This version excludes balancing events, opening losses, short or
non-calendar periods, changes of trade,
first-year payment exemptions, large companies, revised estimates, alternative
preliminary payment bases, special or non-trading rates, cross-border and
group relief, Pillar Two, surcharges, foreign currencies and additional
credits or charges. It has no bank-holiday adjustment. The attestations
and evidence references are inputs supplied by the case author.

Ordinary plant and machinery
----------------------------

Provide one ``IrishPlantAsset`` for each eligible asset or cohort with
unique asset and expenditure source IDs. The analyst confirms ownership,
ordinary relief, wholly exclusive trade use and continuous use from the
first use date through the case close. Give total expenditure, qualifying
original cost, the date expenditure became payable, and first trade use.
The qualifying amount is limited to evidenced original cost within
total expenditure after excluding recoverable VAT and nonqualifying amounts.
Record actual purchase cash separately. The profile
covers expenditure incurred from 1 February 2003 and first use by the
end of the 2026 rules window. Expenditure before first use can enter the
cost register without giving a claim. Accrue a claim at each qualifying
calendar-year close, starting in the first year the asset is in use at
close. The full-year allowance is 12.5% of original qualifying cost,
up to eight annual claims. See `TCA s284 consolidated`_, `TCA s316`_,
`Finance Act 2003`_ and `Revenue capital allowances`_.

The period-aligned ``irish_plant_allowances`` rows identify originating
asset and evidence, opening cost, additions, closing original cost, claims
to date and remaining unallowed cost. An opening asset needs evidence of
ordinary prior claims matching uninterrupted full calendar years from first
use. The workbook rounds cumulative exact allowances to cents, ties up,
and takes differences between closes. Original cost stays fixed once added. Both financing
bases deduct the same plant allowance as a trading expense before using or
creating a same-trade loss. See `TCA s307`_ and `TCA s396 consolidated`_.

The allowance profile excludes disposals or cessation, leasing, mixed
use, vehicles, buildings, accelerated relief, grants, group transfers,
capitalised interest or other cost attributable to deductible interest equivalents,
partial-period rules and non-ordinary or interrupted opening claim
histories. The asset confirmation and source evidence must exclude these
cases. Model cash excludes plant expenditure unless supplied as an original
cash posting. VAT remains an optional, separately scoped schedule.

VAT and withholding
-------------------

``IrishVAT`` covers domestic invoice-basis transactions at the standard
23% rate in both years, with full recovery for eligible purchases. Use
a positive net and VAT amount for a sale and negative amounts for a purchase.
The caller supplies the tax point, confirms the rate and full eligibility,
and provides a matching EUR net cash source. This profile requires exact
cent VAT amounts, evidence available within the tax-point two-month period
and full settlement within that same period. It excludes imports, reverse
charge, partial exemption, different rates and staggered, advance or
late settlements. The VAT3 period starts in January, March, May, July,
September or November. A positive balance requires a bank date by the
23rd of the next month under ROS. A credit requires a filing date by the
same return deadline and a projected refund date at or after filing.
Refund timing is a case assumption. See `VATCA revision table`_, `Revenue
VAT rates`_ and `Revenue VAT3 timing`_.

``IrishWithholding`` covers documented non-exempt yearly interest within
TCA s246, paid by the Irish company on its own behalf. Confirm Irish
deduction and s239 applicability per individual gross payment. It
deducts 20% when the gross cash is paid and separates the lender cash
and s239 remittance. The supported case has each payment before or on
the projected preliminary date. The 90% preliminary and balance split
follows Revenue's current-year small-company practice in section 4 of
its manual, which accepts the split under s239(5)'s full preliminary payment
rule. It uses separate postings on the same actual payment dates
as CT or the dates supplied for s239 alone in a zero-CT year. The input
requires exact-cent deduction. It excludes tax set-offs, exemptions, treaties,
gross-up, other annual payments and unsupported recipient or tax
classifications. See `TCA s246`_, `TCA s239`_, `Revenue income tax rates`_
and `Revenue preliminary tax manual`_.

``TaxSchedule.combine_cash`` checks the account, date and amount against
original net invoice and gross interest cash. It adds invoice VAT and
replaces gross interest with net lender cash while inserting the actual
tax authority postings. The unlevered CT payments remain hypothetical.

Independent workbook controls
-----------------------------

The exact input and expected rows are recorded in
``tests/test_irish_tax.py``. Reproduce with
``uv run --locked pytest -q tests/test_irish_tax.py tests/test_uk_tax.py tests/test_baseline_2026_12_19.py``.
The tolerance is zero cents for all control amounts and exact dates for
bank and statutory deadlines. The synthetic controls use these assumptions.

* On the unlevered basis a EUR 100,000 loss in 2025 offsets EUR 100,000 of
  2026 trade profit of EUR 400,000. Taxable profit is EUR 300,000 and CT
  is EUR 37,500, split EUR 33,750 and EUR 3,750.
* Actual interest accrual is EUR 50,000 in 2025 and EUR 100,000 in 2026.
  Both are within the de minimis limit. The 2025 debit remains unpaid
  in the cash horizon. The 2025 loss grows to EUR 150,000. In 2026, EUR
  400,000 less EUR 100,000 interest and EUR 150,000 carried loss gives
  EUR 150,000 taxable and EUR 18,750 CT, split EUR 16,875 and EUR 1,875.
  Both bases close with zero carried trade loss. Projected CT cash is
  20 November 2026 and 20 September 2027, before the respective 23rd.
* The Jan–Feb 2026 net sale of EUR 20,000 and purchase of EUR 8,000 create
  EUR 4,600 output VAT and EUR 1,840 recoverable VAT, with EUR 2,760
  remitted on 20 March. A EUR 1,000 purchase in the next period yields
  a EUR 230 refund on 15 May. Total VAT cash added to the trade cash
  reverses through the two settlements.
* EUR 100,000 gross interest paid on 15 November 2026 leaves EUR 80,000
  with the lender and creates EUR 20,000 s239 cash, split EUR 18,000
  and EUR 2,000. CT and withholding together consume EUR 34,875 in
  November 2026 and EUR 3,875 in September 2027. With EUR 200,000
  opening cash and EUR 11,000 net invoice receipts after the VAT cycle,
  closing cash after actual interest and CT is EUR 92,250.
* A separate terminal year has EUR 2m positive trade profit and tax
  EBITDA, EUR 4m eligible net interest and no qualifying Part 35D
  exemption. The deduction is EUR 600,000, the closing restriction is
  EUR 3.4m and taxable trading profit is EUR 1.4m. Actual CT is
  EUR 175,000, split EUR 157,500 and EUR 17,500. Unlevered CT is EUR
  250,000 from a qualifying small-company preceding year.

The standalone plant example runs with VAT and withholding excluded.
Replay it with ``uv run --locked python samples/irish_tax.py``.

* EUR 800,000 of qualifying cost incurred in June 2025 with first trade
  use in February 2026 adds EUR 800,000 to the cost register in 2025.
  The claim is zero in 2025 and EUR 100,000 in 2026. With pre-allowance
  profits of EUR 60,000 and EUR 180,000, CT is EUR 7,500 and EUR 10,000.
* If the asset is in use at both closes, the fixed EUR 100,000 claims
  create a EUR 40,000 loss in 2025 and leave EUR 40,000 taxable in 2026
  after full reuse. CT in 2026 is EUR 5,000, split EUR 4,500 and EUR 500.
  Original cost is EUR 800,000 at both closes and EUR 600,000 remains
  unallowed at the second close.
* In a separate non-exempt 2026 case, EUR 10m before interest and capital
  allowances, EUR 8m qualifying original cost and EUR 4m exceeding
  borrowing costs give a EUR 1m allowance. Add back the allowance and
  eligible interest to the EUR 5m result to obtain EUR 10m tax EBITDA.
  Capacity is EUR 3m and the restriction is EUR 1m. Actual taxable
  profit is EUR 6m and CT is EUR 750,000. The preceding year's CT is
  zero; a following large-company year is outside the profile.

These figures were independently derived for technical comparison. Irish
specialist review remains pending. Issue #164 acceptance requires a
specialist reconciliation of both loss/profit periods, the scope,
the plant allowance eligibility and loss interaction, the Part 35D
classification, and the separate accrual and cash treatments.
Document tolerances, differences and reviewed revision with that decision.

.. _Finance Act 1999 s71: https://www.irishstatutebook.ie/eli/1999/act/2/section/71/enacted/en/html
.. _Revenue CT basis: https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax/basis-of-charge.aspx
.. _TCA s396: https://www.irishstatutebook.ie/eli/1997/act/39/section/396/enacted/en/html
.. _Revenue trading losses: https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax/trading-losses.aspx
.. _Finance Act 2012 schedule 4: https://www.irishstatutebook.ie/eli/2012/act/9/schedule/4/enacted/en/html
.. _Revenue preliminary tax manual: https://www.revenue.ie/en/tax-professionals/tdm/income-tax-capital-gains-tax-corporation-tax/part-41a/41a-07-02.pdf
.. _Revenue CT filing: https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax-payment-and-filing/payment-and-filing.aspx
.. _Finance Act 2021 s31: https://www.irishstatutebook.ie/eli/2021/act/45/section/31/enacted/en/html
.. _Revenue Part 35D: https://www.revenue.ie/en/tax-professionals/documents/notes-for-guidance/tca/part35d.pdf
.. _Revenue interest limitation: https://www.revenue.ie/en/companies-and-charities/anti-beps-measures/interest-limitation-rule.aspx
.. _VATCA revision table: https://www.irishstatutebook.ie/eli/isbc/2010_31.html
.. _Revenue VAT rates: https://www.revenue.ie/en/vat/vat-rates/search-vat-rates/current-VAT-rates.aspx
.. _Revenue VAT3 timing: https://www.revenue.ie/en/vat/accounting-for-vat/how-to-account-for-value-added-tax/when-vat-becomes-payable.aspx
.. _TCA s246: https://www.irishstatutebook.ie/eli/1997/act/39/section/246/enacted/en/html
.. _TCA s239: https://www.irishstatutebook.ie/eli/1997/act/39/section/239/enacted/en/html
.. _Revenue income tax rates: https://www.revenue.ie/en/personal-tax-credits-reliefs-and-exemptions/tax-relief-charts/index.aspx?year=2026

.. _TCA s284 consolidated: https://www.charteredaccountants.ie/taxsourcetotal/1997/en/act/pub/0039/sec0284.html
.. _TCA s316: https://www.charteredaccountants.ie/taxsourcetotal/1997/en/act/pub/0039/sec0316.html
.. _Finance Act 2003: https://www.irishstatutebook.ie/eli/2003/act/3/enacted/en/pdf#page=54
.. _Revenue capital allowances: https://www.revenue.ie/en/companies-and-charities/corporation-tax-for-companies/corporation-tax/capital-allowances-and-deductions.aspx
.. _TCA s307: https://www.irishstatutebook.ie/eli/1997/act/39/section/307/enacted/en/html
.. _TCA s396 consolidated: https://www.charteredaccountants.ie/taxsourcetotal/1997/en/act/pub/0039/sec0396.html
.. _Revenue ILR manual section 6.1: https://www.revenue.ie/en/tax-professionals/tdm/income-tax-capital-gains-tax-corporation-tax/part-35d/35D-01-01-20240627112612.pdf#page=37
