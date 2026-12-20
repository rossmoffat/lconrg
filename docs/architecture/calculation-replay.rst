Calculation replay
==================

Save a replay manifest alongside a saved annual or dated LCOE calculation
with ``--replay-manifest``. The option works with ``lconrg run``, including
``--compare``, and with ``lconrg portfolio``. The regular JSON and CSV outputs
retain their existing formats.

From the repository root in a locked environment, capture the dated stub and
replay from another directory using the same installation. Use a fresh
directory for each attempt.

.. code-block:: bash

   lconrg run tests/fixtures/pricing/dated-stub.json --json \
       --replay-manifest dated-run.json --csv dated-ledger.csv \
       --inflation-audit-csv dated-audit.csv
   mkdir offline
   cp dated-run.json offline/
   (cd offline && lconrg replay dated-run.json --json --csv replay-ledger.csv \
       --inflation-audit-csv replay-audit.csv)
   cmp dated-ledger.csv offline/replay-ledger.csv
   cmp dated-audit.csv offline/replay-audit.csv

The JSON and both CSVs agree on replay. The replay manifest alone supplies
the case and market inputs. Copy it to the offline environment along with
the recorded software environment. A change to an original forecast leaves
existing snapshots intact. A new capture records the new forecast bytes
and checksum. An edit to a forecast inside an existing snapshot fails
verification against its recorded checksum.

The headless API :func:`lconrg.capture_replay` returns resolved
:class:`lconrg.ReplayInputs` and the manifest JSON. :func:`lconrg.load_replay`
reads and verifies a saved manifest. Pass the captured entries and
``include_inflation_audit`` to :func:`lconrg.calculate_portfolio` to run an
ordered batch. For a single result, pass the relevant entry's plant,
scenario and financial assumptions to :func:`lconrg.calculate_lcoe`.
The CLI validates the calculation and stages the manifest and requested CSVs
before publishing each complete file without replacing existing outputs.
A handled error rolls back files created by that invocation. A process
interruption during publication can leave some of the complete files.

Manifest and limits
-------------------

Schema version 1 records the calculation type, ordered root inputs and CPI
audit option. It embeds the UTF-8 case, portfolio and market files used by
the calculation, preserving bytes including any CSV BOM and line endings.
The resolved entries record the plant, scenario and finance assumptions
after defaults and market data have been applied. Portfolio entries retain
field sources and market conventions. Replay resolves the embedded files
again and checks the resolved entries against those recorded in the manifest.
Recorded paths serve as identifiers and are never opened during replay.

Schema version 2 records one portfolio project measure and its resolved
quote terms. Schema version 3 records a portfolio comparison from an overlay
or two complete manifests. It also records the selected measures, requested
capacity terms, the original working directory and the resolved reference
paths used in assumption reporting. During replay these paths act as recorded
labels, including when the original reference was a symbolic link. Replaying
a comparison regenerates its JSON and optional annual audit CSV from the
same embedded source bytes. Versions 1 and 2 retain their existing options.

Each embedded file has a SHA-256 checksum of its original bytes. The manifest
checksum covers the version, the request, the runtime, the source snapshots
and the resolved values as compact JSON with sorted keys and ASCII escaping
(using the standard Python JSON separators). These checks detect edits
against the recorded hashes. Keep the manifest alongside the original
audit evidence when the author or history needs to be verified. The embedded
files, assumptions and source paths can contain sensitive project information.

Replay requires the recorded LCONRG package version and Python module source
fingerprint, Python implementation and version, path flavour, and NumPy and
pandas versions. The fingerprint distinguishes builds that share a version
label. Restart any long-running Python process after changing its installed
source. The manifest does not archive the software or pin hardware and native
libraries. The format covers saved LCOE case files and portfolios, with inline
dated CPI assumptions where applicable. Versioned project files, standalone
multi-currency cash ledgers, forecasts fetched from a live service, and the
interactive Studio and wizard are outside this format.
