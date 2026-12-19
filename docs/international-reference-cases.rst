International reference cases
=============================

These synthetic 2031 cases show a GB wind project with a USD repair and a
Republic of Ireland infrastructure project with USD funding. Both reconcile
cash in native currency and value payments in January 2031 GBP. The GB case
also runs through the legacy annual LCOE API. Irish annual results sum the
dated ledger over the calendar year.

From the repository root, run the
:download:`example script <examples/international/reference_cases.py>` with
the :download:`GB annual inputs <examples/international/gb-wind.json>` in the
same directory.

.. code-block:: console

   $ uv run --locked python docs/examples/international/reference_cases.py
   $ uv run --locked pytest -q tests/test_international_reference_cases.py

Payment valuation
-----------------

Monthly synthetic CPI starts at 100 in January, rising by 0.5 index points
for GBP, 1 for EUR and 2 for USD each month. To escalate a real source
amount in January prices, multiply by settlement CPI in its transaction
currency and divide by 100. A nominal source amount settles at face
value. Convert the resulting cash using the settlement quotes and divide
nominal GBP by settlement GBP CPI divided by 100. Multiply the
January-price GBP amount by the real discount factor from 1 January.
Expenses are negative in dated results. Annual LCOE counts cost as positive.

GB wind
-------

The annual comparator assumes 2 net MW at 100% availability and a 40%
load factor for 8,760 hours. The one-year case generates
``2 × 8,760 × 0.4 = 7,008 MWh``. Capital of £120,000 and fixed O&M of
£40,000 fall in the 2031 base year. The annual discount weight is one,
so £160,000 divided by 7,008 gives £22.8310502283 per net MWh.

Dated capital settles on 1 January, fixed O&M on 31 December, and an
extra repair accrues on 28 February and settles on 2 March. The repair
starts at USD −10,000 in January prices. March USD CPI is 104, giving USD
−10,400 in cash. At GBP 0.80 per USD this is GBP −8,320. Deflating by
March GBP CPI of 101 and discounting 60 days at 8% gives
``-8320 * (100/101) * 1.08 ** (-60/365)``, or GBP −8,134.06. December
GBP CPI is 105.5, so fixed O&M settles for GBP −42,200. It deflates to
GBP −40,000 and its 364-day weight gives GBP −37,044.85.

.. csv-table::
   :header: "Settlement", "Nominal transaction", "Nominal GBP", "Jan-price GBP", "PV GBP"

   "1 Jan capital", "GBP −120,000", "−120,000", "−120,000.00", "−120,000.00"
   "2 Mar repair", "USD −10,400", "−8,320", "−8,237.62", "−8,134.06"
   "31 Dec fixed O&M", "GBP −42,200", "−42,200", "−40,000.00", "−37,044.85"
   "Year, core costs", "", "−162,200", "−160,000.00", "−157,044.85"
   "Year, including repair", "", "−170,520", "−168,237.62", "−165,178.91"

GBP is both functional and reporting currency. The dated core's real
cost equals the annual comparator's £160,000 before discounting. The
£2,955.15 lower core PV cost reflects the 31 December O&M payment.
The separate USD repair adds £8,134.06 of present cost.

Irish infrastructure
--------------------

The Irish entity uses EUR as functional currency and GBP for reporting.
It receives a supplied USD 50,000 draw on 1 July, settles an equipment
invoice accrued on 30 June on 1 July and pays maintenance and a supplied
USD 55,000 repayment on 31 December. On 1 July the target per source
quotes are EUR 0.90 per USD, GBP 0.80 per EUR and GBP 0.72 per USD.
On 31 December they are EUR 0.80 per USD, GBP 0.85 per EUR and GBP 0.68
per USD. Both direct USD-to-GBP rates reconcile with the two legs.
The hurdle is 6% for the first 181 days and 4% for the next 183 days to
year end, giving July and December payment weights of ``1.06 ** (-181/365)``
and ``1.06 ** (-181/365) * 1.04 ** (-183/365)`` respectively.

The equipment invoice starts at USD −20,000 in January prices. July
USD CPI of 112 gives USD −22,400. At the July quotes this is EUR
−20,160 and GBP −16,128. July GBP CPI of 103 gives GBP −15,658.25 in
January prices and a GBP −15,212.28 PV. December EUR CPI of 111 turns
EUR −30,000 of January maintenance into EUR −33,300 at settlement.
That gives GBP −28,305 nominal and GBP −25,557.70 PV after GBP deflation
and discounting. The nominal USD draw and repayment go directly to
translation.

.. csv-table::
   :header: "Settlement", "Nominal transaction", "Nominal EUR", "Nominal GBP", "Jan-price GBP", "PV GBP"

   "1 Jul draw", "USD +50,000", "+45,000", "+36,000", "+34,951.46", "+33,955.99"
   "1 Jul equipment", "USD −22,400", "−20,160", "−16,128", "−15,658.25", "−15,212.28"
   "31 Dec maintenance", "EUR −33,300", "−33,300", "−28,305", "−26,829.38", "−25,557.70"
   "31 Dec repayment", "USD −55,000", "−44,000", "−37,400", "−35,450.24", "−33,769.93"
   "Year, asset costs", "", "−53,460", "−44,433", "−42,487.64", "−40,769.98"
   "Year, financing cash", "", "+1,000", "−1,400", "−498.78", "+186.05"
   "Year, net cash", "", "−52,460", "−45,833", "−42,986.42", "−40,583.93"

Totals use unrounded results. The sign change in the financing subtotals
reflects conversion, purchasing power and payment timing in the respective
columns. The Irish case supplies cash flows only.

Native bank balances
--------------------

The GB bank executes a GBP −8,320 / USD +10,400 transfer before the
vendor payment. The FX postings fund the USD payment. The valuation
counts the vendor payment once. Irish bank postings are in the original
settlement currency, so valuation translations require no additional
postings.

.. csv-table::
   :header: "Account", "Opening", "Receipts", "Payments", "Closing"

   "GB GBP", "20,000,000", "0", "17,052,000", "2,948,000"
   "GB USD", "0", "1,040,000", "1,040,000", "0"
   "IE EUR", "5,000,000", "0", "3,330,000", "1,670,000"
   "IE USD", "3,000,000", "5,000,000", "7,740,000", "260,000"

These values are nominal minor units. Each close is opening plus
receipts less payments. Each entity holds its own USD account.

Reproduction and limits
-----------------------

The reference was independently worked row by row with Python's
standard-library decimal arithmetic from the inputs above. Tests compare
currency amounts and annual totals with relative and absolute tolerances
of ``1e-12`` and compare native ledgers exactly.

Capture and replay the GB legacy input under the same installation.

.. code-block:: console

   $ uv run --locked lconrg run docs/examples/international/gb-wind.json --replay-manifest gb-wind-replay.json
   $ uv run --locked lconrg replay gb-wind-replay.json

The example test removes the original input before replay. The example
script pins the dated inputs directly. The separate v2026.12.19 compatibility
suite checks the existing library and CLI results.

The examples compose existing annual calculation, dated FX and payment
valuation, and native cash reconciliation interfaces. The dated cash
ledger takes supplied settlement postings. The inputs cover one calendar
year and omit returns, tax, financing schedules, hedges, and consolidation.
All inputs are synthetic.
