Reference
=========

.. contents::
   :local:
   :backlinks: none

Scenario API
------------

.. autofunction:: lconrg.calculate_lcoe

.. autofunction:: lconrg.calculate_annual_cashflows

.. autoclass:: lconrg.PlantSpec

.. autoclass:: lconrg.Scenario

.. autoclass:: lconrg.FinancialAssumptions

.. autoclass:: lconrg.LCOEResult

Portfolio calculations
----------------------

See :ref:`portfolio-batch` for manifest syntax and input precedence.

.. autofunction:: lconrg.load_portfolio

.. autofunction:: lconrg.calculate_portfolio

.. autoclass:: lconrg.PortfolioEntry

.. autoclass:: lconrg.PortfolioResult
   :members: hurdle_source

Calculation replay
------------------

See :doc:`architecture/calculation-replay` for a capture and offline replay.

.. autofunction:: lconrg.capture_replay

.. autofunction:: lconrg.load_replay

.. autoclass:: lconrg.ReplayInputs

Case and market forecast files
------------------------------

See :ref:`shared-market-forecast` for a worked example using the same CSV in
a JSON case, Python and Streamlit.

.. autofunction:: lconrg.load_case

.. autofunction:: lconrg.parse_case

.. autofunction:: lconrg.load_json_without_duplicates

.. autofunction:: lconrg.calendar_year

Studio and other integrations may use the exported ``Profile`` and
``YearMapping`` types, ``MIN_YEAR`` and ``MAX_YEAR`` input bounds, and
``COST_LABELS``, ``LIFECYCLE_COSTS`` and ``MONETARY_INPUTS`` field metadata.

.. autoclass:: lconrg.Case

.. autofunction:: lconrg.load_market_profile

.. autoclass:: lconrg.MarketProfile
   :members: apply

Versioned project files
-----------------------

See :doc:`architecture/project-case` for the project format, compatibility
adapter and migration procedure.

.. autofunction:: lconrg.load_project

.. autoclass:: lconrg.ProjectCase
   :members: to_case, to_json

Monthly cash periods and dated discounting
--------------------------------------------

See :doc:`architecture/monthly-cash-periods` for the monthly fiscal calendar
and a receipt that settles in a later fiscal year.

.. autofunction:: lconrg.monthly_periods

.. autoclass:: lconrg.MonthlyPeriod
   :members: days

.. autoclass:: lconrg.CashflowDates
   :members: discount_factor

.. autofunction:: lconrg.act_365f

Dated foreign exchange
----------------------

See :doc:`architecture/dated-fx` for the quote conventions and worked examples.

.. autoclass:: lconrg.FxQuote

.. autoclass:: lconrg.FxCurrencies

.. autoclass:: lconrg.FxValuation

.. autoclass:: lconrg.FxRates
   :members: rate, convert, payment, closing_balance, remeasurement

Currency-specific curves
------------------------

See :doc:`architecture/currency-curves` for the CPI and hurdle conventions
and the real and nominal payment reconciliation.

.. autoclass:: lconrg.InflationCurve
   :members: factor

.. autoclass:: lconrg.DiscountCurve
   :members: factor

.. autoclass:: lconrg.PaymentAmount

.. autoclass:: lconrg.DiscountedPayment

.. autofunction:: lconrg.discount_payment

Dated cash reconciliation
-------------------------

See :doc:`architecture/cash-reconciliation` for the cash posting conventions
and a worked multi-currency roll-forward.

.. autoclass:: lconrg.CashAccount

.. autoclass:: lconrg.CashPosting

.. autoclass:: lconrg.CashBalance
   :members: closing_minor

.. autofunction:: lconrg.reconcile_cash

Financial reporting and comparisons
------------------------------------

Pass each result with the exact effective case used to calculate it.
The helpers read the ledger without recalculating the project.

.. autofunction:: lconrg.describe_finance

.. autoclass:: lconrg.FinanceDescription

.. autofunction:: lconrg.annualised_fixed_cost_breakdown

.. autoclass:: lconrg.AnnualisedFixedCostBreakdown

.. autofunction:: lconrg.compare_results

.. autoclass:: lconrg.ComparisonMeasure
   :members:

.. autoclass:: lconrg.ComparisonDecision

For example, compare indexed quotes at a common reporting period::

    from lconrg import ComparisonMeasure, compare_results

    decision = compare_results(
        case_a, result_a, case_b, result_b,
        measure=ComparisonMeasure.INDEXED_TARIFF,
    )
    if not decision.comparable:
        print(decision.reasons)

A single measure fixes both units. Blocking reasons include
``unknown_basis``, ``tariff_basis_mismatch``, ``reporting_period_mismatch``,
``valuation_date_mismatch``, ``delivery_period_mismatch`` and
``metric_unavailable``. Warnings distinguish ``discount_rate_difference``,
``discount_basis_difference`` and ``discount_source_difference``. A rate
difference does not reprice a case. Only describe a shared hurdle when
both cases have opted in and the applied rate and basis agree.

Flat nominal tariffs have no common price month requirement. Indexed
tariffs and real costs require matching reporting periods. For SRMC the
delivery year selects an actual operating interval. A different valuation
date gives a warning for that undiscounted interval. With no delivery year,
the discounted first six operating periods (or shorter lifetime) and
valuation date must match. No generation means no SRMC comparison.
