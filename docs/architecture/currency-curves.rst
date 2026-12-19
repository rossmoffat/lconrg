Currency-specific curves
========================

A dated payment can reference a CPI series in its transaction currency and
a hurdle curve in its reporting currency. Supply the source CPI series and
vintage as provenance with contiguous positive monthly observations. Each
observation applies to its entire calendar month. Later months compound
from the last observed level by the twelfth root of one plus the effective
annual forecast rate for the month being calculated. Supply either a flat
rate or a rate for each calendar year used by the forecast. Missing
historical or forecast coverage raises an error. The same monthly splice
is used by the legacy GBP CPI audit.

A hurdle curve supplies effective annual forward rates keyed by start date.
A rate applies from its start date until the following change. The final
supplied rate extends forward and the curve does not extend back before
its first rate. Split the valuation-to-settlement interval at those change
dates. Multiply each segment's discount factor using actual elapsed days
divided by 365. A receipt on the valuation date has weight one. For earlier
settlement, take the reciprocal of the weight over the reversed dates.

For each signed :class:`lconrg.PaymentAmount`:

#. Start with either real cash in its own source price month or nominal
   cash on its payment date. For real cash, multiply by transaction CPI in
   the payment month divided by CPI in the source month. Nominal cash
   already includes escalation and cannot carry a source price month.
#. Translate the nominal cash with :meth:`lconrg.FxRates.payment` on the
   settlement date. The result includes transaction, functional and
   reporting values in payment-date nominal money.
#. Use a hurdle in the reporting currency. For a real hurdle, multiply
   the nominal reporting cash by reporting CPI in the valuation month
   divided by CPI in the settlement month. That expresses the reporting
   cash in valuation-month prices. For a nominal hurdle, use the nominal
   reporting cash directly. Apply the hurdle's settlement discount weight.

Independent reference
---------------------

For EUR 100 in January 2031 prices accruing on 31 January and settling
on 14 February, the synthetic EUR indices of 100 and 110 give EUR 110
nominal. Payment FX of GBP 0.80 per EUR gives GBP 88, even if the accrual
quote is GBP 0.90. With January GBP CPI 100 and February GBP CPI 125, the
real result is GBP 70.40 in January prices at a zero real hurdle. Valuation
on 15 January gives 30 elapsed days. A nominal annual hurdle of
``1.25**(365/30) - 1`` has a 30-day weight of 0.80 and gives the same PV.
Supplying EUR 110 as nominal cash gives the same result.

.. code-block:: python

   from datetime import date

   from lconrg import (
       CashflowDates, DiscountCurve, FxCurrencies, FxQuote, FxRates,
       InflationCurve, PaymentAmount, discount_payment,
   )

   valuation, accrual, settlement = (
       date(2031, 1, 15), date(2031, 1, 31), date(2031, 2, 14)
   )
   dates = CashflowDates(accrual, settlement, valuation)
   currencies = FxCurrencies("EUR", "GBP", "GBP")
   fx = FxRates([FxQuote(settlement, "EUR", "GBP", 0.80)])
   inflation = {
       "EUR": InflationCurve("EUR", "Example EUR CPI", "2031-03",
                             {"2031-01": 100, "2031-02": 110}),
       "GBP": InflationCurve("GBP", "Example GBP CPI", "2031-03",
                             {"2031-01": 100, "2031-02": 125}),
   }
   result = discount_payment(
       PaymentAmount(100, "real", "2031-01"), dates, currencies, fx,
       DiscountCurve("GBP", "real", {valuation: 0}), inflation=inflation,
   )
   assert abs(result.present_value - 70.4) < 1e-12

The independent leap-year example uses 6% from 27 February 2024 and −2%
from 1 March, with settlement on 5 March. The two segments have 3 and 4
days. The product ``1.06**(-3/365) * 0.98**(-4/365)`` is
0.999742510155922574, giving a PV of −99.97425101559226 on signed cash of
−100. Reversing the dates gives −100.02575561621735. A separate forecast
example pins November 2030 CPI at 120. Annual rates of 12% for 2030 and
6% for 2031 give February 2031 CPI
``120 * 1.12**(1/12) * 1.06**(2/12)``, or 122.32082235492393.

Tests use absolute and relative tolerances of 1e−12 for these examples.
For legacy compatibility, the pinned stub independently gives a CPI
multiplier of ``1.02**(6/12) * 1.03**(3/12)`` between June 2023 and
March 2024. The first fiscal period operates for 91 out of its 366 days,
so fixed O&M of GBP 15 becomes GBP 3.7945559258945184 nominal. The release
fixtures check the complete CPI audit and tariff outputs. The legacy
annual engine continues to discount on its existing ACT/365.25 basis.

Scope
-----

The API consumes caller-supplied inputs for GBP, EUR and USD. It does not
generate market paths, infer matching nominal or real rates, or impose
consistency between supplied FX, CPI and hurdles. CPI snapshots contain
data selected by the caller, who is responsible for checking publication
and information timing. The single-payment API does not write ledger entries,
change project JSON, or calculate accrual interest. Real result units are
reporting currency in valuation-month prices. Legacy annual cases retain
their own reporting-price and stub conventions.
