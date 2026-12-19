The LCONRG Project
==================

.. toctree::
   :hidden:
   :maxdepth: 2

   quick-start
   analyst-guide
   usage
   methodology
   ledger-conventions
   architecture/project-case
   architecture/monthly-cash-periods
   architecture/metered-settlement
   architecture/dated-fx
   architecture/currency-curves
   architecture/cash-reconciliation
   architecture/calculation-replay
   international-reference-cases
   reference
   license

LCONRG calculates the levelised cost of energy (LCOE) of a power plant:
the price per MWh that recovers discounted lifetime costs from discounted
lifetime generation. It provides a command-line tool and a Python API.

* :doc:`quick-start` runs a first LCOE with the pinned v2026.12.19 baseline.
  Run the annual LCOE and project NPV example with v2026.12.19.1 or from
  a repository checkout that includes the sample.
* :doc:`analyst-guide` explains which measure to use, how price and
  discounting conventions affect it, and how to check the annual example.

See :doc:`usage` for case files and command options, :doc:`methodology` for
calculation conventions, and :doc:`reference` for the full API.
