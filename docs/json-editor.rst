Edit LCONRG JSON in VS Code
===========================

Open the repository root as a folder in VS Code. Its workspace settings load
the Draft 7 schemas from ``schemas/v1/`` using local paths. The version
in the directory names the editor schema set. Existing cases, portfolios
and overrides keep their original structure. Split documents declare a format
and schema version in the file.

.. list-table::
   :header-rows: 1

   * - Input
     - Name for new files
     - Existing example
   * - Single-asset case for ``lconrg run``
     - ``*.case.json``
     - ``samples/desnz/2025/annex-b/market-csv-example/ccgt_h_class__2025_medium.json``
   * - Portfolio for ``lconrg portfolio``
     - ``*.portfolio.json``
     - ``samples/portfolio/named-capacity.json``
   * - Sparse alternative for portfolio ``--overrides``
     - ``*.override.json``
     - ``samples/portfolio/refresh/fuel.json``
   * - Split single-asset case
     - ``*.split-case.json``
     - ``samples/split-case/cases/gross.split-case.json``
   * - Plant specification and default hurdle
     - ``*.plant.json``
     - ``samples/split-case/plants/ccgt.plant.json``
   * - Operating assumptions and source bindings
     - ``*.scenario.json``
     - ``samples/split-case/scenarios/gross.scenario.json``
   * - Valuation and CPI assumptions
     - ``*.finance.json``
     - ``samples/split-case/finance/gbp.finance.json``
   * - Named receipt definition
     - ``*.receipt.json``
     - ``samples/split-case/receipts/capacity.receipt.json``
   * - Deterministic review preview
     - ``*.review.json``
     - ``samples/review/plants.review.json``

The workspace already associates the checked-in inputs under
``samples/desnz/`` and ``samples/portfolio/``. To associate another existing
file, add its workspace-relative path to the appropriate ``fileMatch`` list
in ``.vscode/settings.json``. To use a different workspace, copy the settings
and the entire ``schemas/v1/`` directory into it. Keep the schema files together so the editor can resolve their relative references offline.
The schemas and settings are maintained in the repository checkout. Leave
the model inputs unchanged. Adding a ``$schema`` key to an input causes
LCONRG to reject it.
The separate versioned project input has its own
:doc:`format <architecture/project-case>`. See
`VS Code's JSON documentation <https://code.visualstudio.com/docs/languages/json>`_
for workspace association options.

Walk through an existing CCGT
-----------------------------

#. Open the CCGT JSON from the table. Hover over ``plant.efficiency`` and
   ``scenario.market_data_csv`` to see the HHV unit and where the CSV is
   resolved. The CSV feeding this case lives next to its JSON.
#. In the ``financial`` object, use **Trigger Suggest** (Ctrl+Space on
   Windows and Linux) to see available fields. Temporarily change
   ``discount_rate_basis`` to ``"escalated"`` and check the Problems panel.
   Undo the edit before saving or running the model.
#. Open the named portfolio and the fuel override. Portfolios can use an
   inline plant, a complete ``case_file``, or a DCF-only entry. An override
   replaces only the fields supplied for the selected member, or its shared
   financial and named market inputs. A supplied schedule replaces the
   whole field.

Run the unchanged sample and capture its JSON and CSV in a replay manifest::

    case=samples/desnz/2025/annex-b/market-csv-example/ccgt_h_class__2025_medium.json
    uv run --locked lconrg run "$case" --replay-manifest ccgt-replay.json --json
    uv run --locked lconrg replay ccgt-replay.json --json

The second command reproduces the run from the captured bytes and reports
the same LCOE and market price bases. The original JSON and market CSV can
both be absent during replay. Keep the replay manifest wherever the original
inputs can be stored because it includes their contents.

The equivalent Python calculation from the repository root is::

    from pathlib import Path

    from lconrg import calculate_lcoe, load_case

    path = Path(
        "samples/desnz/2025/annex-b/market-csv-example/"
        "ccgt_h_class__2025_medium.json"
    )
    case = load_case(path)
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    print(result.lcoe_gbp_per_mwh)
    print(result.market_price_bases)

Dates and input checks
----------------------

Use ``financial.base_year`` or ``financial.dated.valuation_date`` for the
discount origin. Use ``price_base_year``, ``price_base_date`` or a per-field
override for the purchasing power of a real **input**. Use
``reporting_price_base_year`` or ``dated.reporting_price_date`` for the
purchasing power of a real **result**. The nominal basis uses payment-period
money. A scalar operating profile applies across all operating years. A
year-keyed operating profile must cover those years. Write year keys with
ASCII digits. A sparse capital
or lifecycle schedule can omit years with no spending.

Editor checks cover the JSON structure, types, basis choices, units and
some local constraints. Run LCONRG to check raw duplicate keys and duplicate
normalised years, resolve files and named inputs, validate CSV content and
coverage, and check field conflicts, profile horizons, CPI continuity and
price conversions after layers are combined. LCONRG also checks whether
an override addresses the selected member or a valid stream and whether
a replaced value is used. A case-file market path is relative to that case,
a manifest-declared path is relative to the manifest, and an override
replacement path is relative to the override.


See :ref:`analyst-split-case` for the ownership rules, calculation and replay
commands for the split format.

See :ref:`analyst-review-preview` for review inputs, preview and offline replay.
