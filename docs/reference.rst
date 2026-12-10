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

Legacy Plant API
----------------

.. note::

   The ``Plant`` class predates the scenario API and uses kGBP inputs and
   outputs. New code should use :func:`lconrg.calculate_lcoe`.
   ``Plant.calculate_scenario`` runs the scenario calculator with an
   existing plant's inputs.

.. automodule:: lconrg.lconrg
   :members:
