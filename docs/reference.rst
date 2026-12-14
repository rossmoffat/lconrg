Reference
=========

.. contents::
   :local:
   :backlinks: none

Scenario API
------------

.. autofunction:: lconrg.calculate_lcoe

.. autoclass:: lconrg.PlantSpec

.. autoclass:: lconrg.Scenario

.. autoclass:: lconrg.FinancialAssumptions

.. autoclass:: lconrg.LCOEResult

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

Legacy Plant API (deprecated)
-----------------------------

.. deprecated::
   ``Plant`` and ``present_value_factor`` are deprecated and will be removed
   in a future major release. They predate the scenario API and use kGBP
   inputs and outputs. Use :func:`lconrg.calculate_lcoe` instead.
   ``Plant.calculate_scenario`` runs the scenario calculator with an
   existing plant's inputs while you migrate.

.. automodule:: lconrg.lconrg
   :members:
