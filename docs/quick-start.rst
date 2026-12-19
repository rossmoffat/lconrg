Quick start
===========

Start with a levelised cost of energy (LCOE) calculation from the immutable
v2026.12.19 baseline. Version 2026.12.19.1 adds the annual shared-cost workflow
for calculating LCOE and project net present value (NPV) together. The commands
below select Python 3.12 and assume uv, a POSIX shell and internet access for
the first install.

First LCOE from the v2026.12.19 baseline
----------------------------------------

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

Annual LCOE and project NPV
---------------------------

Install Git as well as uv to obtain the example inputs. Use the pinned release
for the calculation:

.. code-block:: sh

   git clone --branch v2026.12.19.1 https://github.com/rossmoffat/lconrg.git
   uvx --python 3.12 --from 'lconrg-uk==2026.12.19.1' lconrg portfolio lconrg/samples/portfolio/annual-metric-status.json --dcf

From the root of an existing checkout that includes the sample, use the
following command to run that checkout's source and locked dependencies:

.. code-block:: sh

   uv run --locked --python 3.12 lconrg portfolio samples/portfolio/annual-metric-status.json --dcf

The ``shared-costs`` case reports **£2.40/net MWh** and **GBP 19.09 NPV**.
The ``dcf-only`` and ``zero-dispatch`` cases report **GBP 20.00 NPV** with
no LCOE. The ``zero-lcoe`` case reports **0.00 GBP/net MWh** and has no DCF. Amounts are illustrative.
Add ``--json`` to see the full case names and distinguish why each LCOE
is present or missing.

Continue with the :doc:`analyst-guide` for the arithmetic, interpretation
and Python example. See :doc:`usage` for case files and command options.
