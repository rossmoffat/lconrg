Quick start
===========

Choose the published package for a first levelised cost of energy (LCOE)
calculation. Use the repository checkout for the annual shared-cost example
that calculates LCOE and project net present value (NPV) together. Both
paths use uv and Python 3.11–3.13. The commands below select Python 3.12
and assume a POSIX shell and internet access for the first install.

First LCOE from the published package
-------------------------------------

From an empty directory, run:

.. code-block:: sh

   uvx --python 3.12 --from 'lconrg-uk==2026.12.19' lconrg example > plant.json
   uvx --python 3.12 --from 'lconrg-uk==2026.12.19' lconrg run plant.json

PyPI installs the distribution as ``lconrg-uk``. The command and Python
import are both ``lconrg``. The ``uvx`` commands run the pinned release in
an isolated environment and need no repository files.

Look for **£83.46/net MWh** and a breakdown of capital, operating, fuel
and carbon costs. The generated case uses an unspecified price basis.
Use it to learn the workflow, then declare a common price basis before
comparing cases. Edit ``plant.json`` to try different assumptions. Add
``--json`` to the run command for the result at full precision.

Annual LCOE and project NPV from master
---------------------------------------

Install Git as well as uv. In a fresh checkout (or from the root of an
up-to-date checkout of ``master``), run:

.. code-block:: sh

   git clone --branch master https://github.com/rossmoffat/lconrg.git
   cd lconrg
   uv run --locked --python 3.12 lconrg portfolio samples/portfolio/annual-metric-status.json --dcf

This runs the local source with locked dependencies. The shared-cost
workflow and metric statuses below are available on ``master``. The
published 2026.12.19 wheel predates them, even though the checkout still
reports that package version.

The ``shared-costs`` case reports **£2.40/net MWh** and **GBP 19.09 NPV**.
The ``dcf-only`` and ``zero-dispatch`` cases report **GBP 20.00 NPV** with
no LCOE. The ``zero-lcoe`` case reports **0.00 GBP/net MWh** and has no DCF. Amounts are illustrative.
Add ``--json`` to see the full case names and distinguish why each LCOE
is present or missing.

Continue with the :doc:`analyst-guide` for the arithmetic, interpretation
and Python example. See :doc:`usage` for case files and command options.
