Ledger and pricing conventions
==============================

This guide records the behaviour of LCONRG v2026.12.19 for the M0
financial foundations. The public interfaces are the headless Python
case and portfolio APIs and the ``lconrg run`` and ``lconrg portfolio``
commands. See :doc:`usage` for input formats and :doc:`reference` for
the API.

Units, signs and time
---------------------

* Ledger amounts are in GBP. The output denominator is net electrical MWh
  at rated net MW times assumed hours, availability and load factor.
  Fuel prices are per MWh of fuel on the higher heating value basis.
  Carbon and CO₂ transport and storage prices are per tonne.
* Positive costs increase the cost total. Enter residual value as a
  positive amount and the ledger posts it as a credit. Negative fuel,
  carbon and CO₂ transport and storage prices reduce cost. The ledger is a
  cost schedule, with lifetime LCOE equal to discounted cost divided by
  discounted net generation. Years with zero generation have undefined
  annual LCOE. The lifetime calculation requires positive, finite
  discounted generation.
* Undated inputs retain integer-year discounting from ``financial.base_year``.
  Dated years label their fiscal close, payments occur at that close, and
  discount exponents use actual days divided by 365.25. The first operating
  date is inclusive. It prorates generation, operating costs and the
  capacity-years in the annualised fixed-cost calculation. Capital and
  lifecycle events keep their scheduled amounts. The stub counts as one
  operating period in ``lifetime_years``.

See `operating costs and units`_, `signed posting and discounting`_ and
`lifetime validation and allocation`_. The regression
`test_frozen_dated_financials_with_stubs_and_lifecycle`_ covers a negative
nominal fuel price, capital before operation and a residual credit after
operation.

Annual cashflows without LCOE
-----------------------------

Pass the same plant, scenario and financial assumptions to
:func:`~lconrg.calculate_annual_cashflows` to obtain the GBP cost and
generation ledger even when the plant produces zero net MWh over its
lifetime. It uses the existing annual and dated valuation paths. The
output contains annual cost and generation data, with no tariff, annual
LCOE or inflation audit report. Monthly payments, FX and revenue require
later roadmap work.

For the independently derived reference in
`#140 <https://github.com/rossmoffat/lconrg/issues/140>`_, assume one
operating year in 2030, 2 net MW, 100 hours, full availability, 50%
efficiency, £100 fixed O&M, £5 per net MWh of variable O&M and £3 per
fuel MWh. Pay £1,000 capital in 2029, then £330 decommissioning and take
a £110 residual credit in 2031. With integer-year discounting to 2030
at 10%, the 2029 cost compounds to £1,100 and the 2031 net cost of £220
discounts to £200. At zero load the 2030 cost is £100, for a cost PV
of £1,400, and LCOE is undefined. At 50% load the plant produces 100
net MWh and uses 200 fuel MWh. The 2030 cost is £100 + £500 + £600,
giving £2,500 cost PV and £25 per net MWh. The tests check both cases
with relative and absolute tolerances of 1e-12.

Which input supplies the price
------------------------------

* In source-aware pricing, plant cost fields use the plant's price basis
  and price date or year, with per-field overrides taking precedence
  over plant defaults. For a dated plant cost, the date order is field
  month, field year, plant month, plant year, then financial fallback.
  A year resolves to December in dated mode. Inline assumptions use
  the financial settings, including any applicable field override.
* A market CSV supplies prices and its own basis and base date or year
  for its supplied columns. The case loader rejects a price supplied
  both inline and by CSV, including an explicit inline zero. Legacy
  undated input retains its original CSV conflict rules.
* Dated CPI uses pinned monthly actuals where available, then compounds
  the monthly equivalent of the forecast annual rate. A forecast-only
  curve anchors its earliest required month at 100. A real cost is
  multiplied by CPI at payment divided by CPI at its own price month.
  Nominal costs enter at face value. For a real hurdle with CPI, the
  nominal discount factor multiplies the real factor by valuation-month
  CPI divided by payment-month CPI. The reporting month sets the base
  of the indexed tariff, and the valuation date sets discount timing.

See `plant and financial pricing resolution`_, `market pricing resolution`_
and `the CPI splice`_. The regressions
`test_dated_plant_field_year_overrides_default_month`_,
`test_market_date_overrides_financial_price_date_for_market_only`_ and
`test_explicit_zero_price_conflicts_and_cli_keeps_stdout_clean`_ exercise
precedence and the conflict boundary.

Worked March stub and shared hurdle
-----------------------------------

Use a 1 MW plant with unit availability and load factor, 366 assumed
full-period hours and £100 annual fixed O&M in December 2023 pounds.
The fiscal period runs 1 April 2023 through 31 March 2024. With first
operation on 1 January 2024, 91 of 366 calendar days remain.
The period yields ``366 × 91/366 = 91`` net MWh.
December CPI is 100 and January CPI is 102. A forecast of
``1.01**12 - 1`` annually compounds by 1% per month to 103.02 in
February and 104.0502 in March. Cash fixed O&M is
``100 × 91/366 × 1.040502`` GBP. From a 31 December valuation to
31 March, 91 days elapse. The plant's 8% real hurdle yields
``1.08**(-91/365.25) / 1.040502`` in nominal discount weights.
Moving the first operating date to 1 April 2024 raises
``ValueError`` because the date lies outside its labelled period.

Portfolio inputs merge their financial fields in case-file, manifest
and member order, with later values taking precedence. A plant hurdle
normally takes priority over the resulting financial hurdle. With
``use_common_discount_rate=True``, both plants in the example use the
effective 5% real financial hurdle in place of their 8% and 12% plant
hurdles. The same first-period formula then uses ``1.05`` in place of
``1.08``. The GBP cash amount and source month are identical. A shared
manifest is a batch of independently calculated cases. Member overrides
can change the effective hurdle, so check the comparison decision before
describing it as common.

Run this block with ``uv run --locked python`` from the repository root.

.. code-block:: python

   from dataclasses import replace
   from math import isclose

   from lconrg import (
       Case, FinancialAssumptions, PlantSpec, Scenario,
       calculate_lcoe, calculate_portfolio, compare_results,
   )

   plant = PlantSpec(
       1, 1, 2024, 1, fixed_opex_gbp=100, price_base_date="2023-12",
       discount_rate=0.08, discount_rate_basis="real",
   )
   operations = Scenario(load_factor=1, hours_in_year=366)
   finance = FinancialAssumptions(
       2023, 0.05, discount_rate_basis="real",
       dated={
           "valuation_date": "2023-12-31", "reporting_price_date": "2023-12",
           "year_end": "03-31", "first_operating_date": "2024-01-01",
           "inflation_actuals": {
               "source": "uk_cpi", "vintage": "2024-02-14",
               "months": {"2023-12": 100, "2024-01": 102},
           },
           "inflation_forecast": 1.01**12 - 1,
       },
   )
   single = calculate_lcoe(plant, operations, finance)
   stub = single.annual_cashflows.loc[2024]
   assert stub.generation_mwh == 91
   assert isclose(stub.fixed_opex_gbp, 100 * 91 / 366 * 1.040502, rel_tol=1e-12)
   plant_weight = 1.08**(-91 / 365.25) / 1.040502
   assert isclose(stub.discount_factor, plant_weight, rel_tol=1e-12)

   common = replace(finance, use_common_discount_rate=True)
   cases = {
       "a": Case(plant, operations, common),
       "b": Case(replace(plant, discount_rate=0.12), operations, common),
   }
   members = calculate_portfolio(cases)
   common_weight = 1.05**(-91 / 365.25) / 1.040502
   for member in members.values():
       row = member.result.annual_cashflows.loc[2024]
       assert member.finance.rate_source == "portfolio"
       assert member.finance.rate == 0.05
       assert row.fixed_opex_gbp == stub.fixed_opex_gbp
       assert isclose(row.discount_factor, common_weight, rel_tol=1e-12)

   decision = compare_results(
       cases["a"], members["a"].result, cases["b"], members["b"].result,
   )
   assert decision.comparable and decision.common_hurdle

The calculation follows `fiscal period construction`_,
`stub validation and proration`_ and `dated payment and pricing`_. The batch uses `manifest resolution`_
when loaded from JSON, and `effective hurdle selection`_ in both
the single and batch engines. The matching regressions are
`test_march_close_and_leap_year_stub_match_hand_calculation`_ and
`test_common_hurdle_and_dated_exports`_.

Comparisons and exports
-----------------------

:func:`~lconrg.compare_results` reports whether the selected measure is
comparable, with machine-readable reasons and warnings. A comparison
uses the effective cases and their existing results. Monetary guards
cover basis, reporting period where applicable and valuation date.
A flat nominal tariff has no common reporting-month requirement.
SRMC checks physical operating intervals and availability of generation.
For single-year SRMC, differing valuation dates are a warning.
Rate, basis and source differences can be disclosed without automatically
repricing either case. The common-hurdle indicator requires explicit
opt-in on both sides with matching effective rates and bases. See
`comparison rules`_ and `the comparison regressions`_.

``--json`` prints per-case summaries, including pricing metadata and tariff
weights when available. It carries results for each case without computed
comparison deltas. ``--csv`` exports annual cash flows, with a ``case``
label per row. Optional ``--inflation-audit-csv`` requires dated inputs
for every exported case and groups nonzero costs by payment and effective
price month. Both tariffs reconcile to the same cost PV using their own
revenue weights. The CLI stages the CSVs, requires distinct unused paths
and emits JSON after successful publication. File targets need hard-link
support. Rollback on a handled error preserves existing files. A process or
filesystem failure can interrupt publication. See `CLI publication`_,
`the export regressions`_ and `the release parity checks`_.

Scope
-----

The dated ledger uses annual fiscal rows and GBP cost inputs. It supplies a
cost and break-even tariff calculation and independent batch evaluation.
Monthly settlement, currency conversion and portfolio consolidation are
later roadmap work. The deprecated ``lconrg.lconrg.Plant`` adapter was
removed in `PR #132`_. Existing integer-year cases and the hourly variable
O&M input remain supported. The per-net-MWh input takes precedence when
both O&M inputs are supplied. Consult the `migration guide`_ and the
`v2026.12.19 release baseline`_ for the recorded compatibility scope.

.. _operating costs and units: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/_ledger.py#L172-L220
.. _signed posting and discounting: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/_ledger.py#L409-L477
.. _lifetime validation and allocation: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/scenario.py#L463-L490
.. _test_frozen_dated_financials_with_stubs_and_lifecycle: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_financial_invariants.py#L50-L87
.. _plant and financial pricing resolution: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/_pricing.py#L124-L206
.. _market pricing resolution: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/market.py#L52-L145
.. _the CPI splice: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/dated.py#L135-L155
.. _test_dated_plant_field_year_overrides_default_month: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_dated_pricing.py#L101-L130
.. _test_market_date_overrides_financial_price_date_for_market_only: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_dated_pricing.py#L133-L159
.. _test_explicit_zero_price_conflicts_and_cli_keeps_stdout_clean: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_market_case.py#L98-L121
.. _fiscal period construction: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/dated.py#L60-L69
.. _stub validation and proration: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/dated.py#L227-L233
.. _dated payment and pricing: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/_ledger.py#L348-L406
.. _manifest resolution: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/portfolio.py#L125-L132
.. _effective hurdle selection: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/_pricing.py#L103-L121
.. _test_march_close_and_leap_year_stub_match_hand_calculation: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_dated_pricing.py#L65-L87
.. _test_common_hurdle_and_dated_exports: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_portfolio.py#L135-L152
.. _comparison rules: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/comparison.py#L33-L121
.. _the comparison regressions: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_comparison.py
.. _CLI publication: https://github.com/rossmoffat/lconrg/blob/3b9079a58c316b97a24758416077be1e63102229/src/lconrg/cli.py#L277-L379
.. _the export regressions: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_exports.py
.. _the release parity checks: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/tests/test_baseline_2026_12_19.py
.. _PR #132: https://github.com/rossmoffat/lconrg/pull/132
.. _migration guide: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/docs/legacy-migration.md
.. _v2026.12.19 release baseline: https://github.com/rossmoffat/lconrg/blob/3aa9985ee6095ce8232f354c33cbdf0e9df8a197/docs/baseline-2026.12.19.md
