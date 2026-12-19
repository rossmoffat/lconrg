CLI & JSON
==========

Run a project from a JSON file, save the annual ledgers and take them into
Excel. The :doc:`quick-start` shows how to run the commands and obtain the
worked case. If you are using its isolated environment, replace ``lconrg``
at the start of each command below with
``uvx --python 3.12 --from 'lconrg-uk==2026.12.19.1' lconrg``. Replace the
example filenames with your case paths and choose new filenames for exports.

What you can run
----------------

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Task
     - Command or option
     - What comes back
   * - Run one plant
     - ``lconrg run plant.json``
     - Lifetime LCOE and its cost breakdown.
   * - Compare two plant cases
     - ``lconrg run base.json --compare alt.json``
     - LCOE results and a delta when the cases are comparable.
   * - Run LCOE and project DCF
     - ``lconrg portfolio portfolio.json --dcf``
     - LCOE where applicable, and project NPV where a DCF was requested.
   * - Export the annual ledgers
     - ``--csv lcoe.csv --dcf-csv project.csv`` on a portfolio run
     - LCOE workings and project cash flows in separate files.
   * - Find the project break-even capacity price
     - Python only in v2026.12.19.1.
     - See :func:`lconrg.calculate_dcf_break_even_capacity_rates`.

A case JSON contains plant, scenario and financial assumptions. A
portfolio JSON names one or more cases, and can add separate project
revenues and shared costs. A referenced market file is required alongside
the JSON; paths are relative to the file in which they are declared.

.. toctree::
   :maxdepth: 2

   usage
