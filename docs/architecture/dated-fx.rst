Dated foreign exchange
======================

Supply an :class:`lconrg.FxQuote` with a calendar date, source currency,
target currency and the number of target units per source unit.
:class:`lconrg.FxRates` applies a direct quote or the reciprocal of the
opposite direction on the requested date. A currency converts to itself
at 1. GBP, EUR and USD are supported. Duplicate same-direction quotes,
nonpositive rates and rates without a finite reciprocal raise
:class:`ValueError`.

Both sides of a supplied reciprocal pair must agree. When all three pairs
are present on a date, each two-leg rate must agree with the corresponding
single-pair rate in the same direction. Each
comparison uses a relative tolerance of 1e−9 and an absolute tolerance
of zero. Missing quotes raise :class:`ValueError` even when two other pairs
would imply the rate. Each conversion uses the requested date. There is no
carry-forward or interpolation.

Use :class:`lconrg.FxCurrencies` to record the currency of the original
transaction, the entity's functional currency and the reporting currency.
For a :class:`lconrg.ProjectCase`, supply the transaction currency separately
and take the functional and reporting codes from the project metadata.
Amounts are signed major currency units. Calculations use floating-point
arithmetic without minor-unit rounding.

* :meth:`lconrg.FxRates.payment` values cash using the settlement date.
* :meth:`lconrg.FxRates.closing_balance` translates an open balance using
  the closing date. It returns a balance.
* :meth:`lconrg.FxRates.remeasurement` subtracts the signed prior functional
  carrying amount from the open balance converted at the closing date.
  The result is a signed noncash amount in the functional currency.

Payment and closing valuation convert the original amount into functional
currency, then translate it into reporting currency. When the original and
reporting currencies coincide they preserve the original amount in reporting.
With three distinct currencies they require all three pairs on the chosen date.
Remeasurement uses only the original-to-functional pair. These primitives
take supplied rates and amounts. The project file, journal posting, rates
sourcing and accounting policy are outside this interface.

Independent reference
---------------------

The payment fixture settles EUR 100 on 2031-06-30 with rates of GBP 0.85 per
EUR, USD 1.25 per GBP and USD 1.0625 per EUR. The expected value is GBP 85
and USD 106.25. In a separate scenario EUR 100 remains open at 2031-07-31
with rates of GBP 0.90 per EUR, USD 1.20 per GBP and USD 1.08 per EUR.
The expected balance is GBP 90 and USD 108. A signed prior carrying amount
of GBP 82 gives a noncash change of GBP 8. Reversing both position and
carrying amount reverses all the outputs.

The fixture checks the amounts to 1e−12 relative and absolute tolerance.
Additional tests check inverse directions, missing dates and pairs,
inconsistent rates, equal currencies, and unrepresentable inputs.
The v2026.12.19 fixtures independently cover the existing calculation
and CLI paths.
