External joint market paths
===========================

Use :func:`lconrg.load_market_paths` to import an ensemble supplied by a
forecaster. A path ID identifies the same joint realization across every
declared series and date. The API returns date-sorted
:class:`lconrg.MarketObservation` records whose values are keyed by series
ID. It preserves the manifest order of the weighted paths and named
stresses. Each weighted path carries the exact supplied decimal weight.
Named stresses have ``weight is None`` and are available separately through
``MarketPathSet.stresses``.

Manifest and table
------------------

Supply a UTF-8 JSON manifest with format ``lconrg.market-paths`` and
``schema_version: 1``. The manifest records ``source_id``, ``vintage``, and
the source publication or as-of date ``as_of``. ``observations_file`` is
a relative POSIX path from the manifest to a UTF-8 CSV or a Parquet table.
Download the example :download:`manifest <../examples/risk/market_paths.json>`
and :download:`observations <../examples/risk/market_paths.csv>`.

* ``calendar`` declares ``frequency`` and inclusive ``start`` and ``end``
  dates. Daily calendars include every date. Monthly calendars use the
  first of the month and annual calendars use 1 January. Dates use
  ``YYYY-MM-DD`` and cover years 1799 through 2401.
* ``paths`` lists objects with ``id`` and ``weight``. Supply weights as
  decimal strings between zero and one inclusive with up to 18 decimal
  places. Their exact sum must be one. ``stresses`` optionally lists
  unweighted IDs that are distinct from all other path and stress IDs.
* ``series`` declares one or more series keyed by stable IDs. Each has a
  ``kind`` and ``unit``. Monetary prices and interest rates also declare
  ``price_basis`` as ``real`` or ``nominal``. Real monetary prices require
  a ``price_base_month`` of the form ``YYYY-MM``.

Include the table columns ``path_id``, ``date``, ``series_id``, ``unit``,
``price_basis``, ``price_base_month`` and ``value``. Each declared
path/date/series combination must occur exactly once. Every row repeats
the unit and applicable basis from the series declaration. Use an empty
cell for inapplicable fields, or a null in Parquet. Parquet dates may also
use the logical date type. Table order can vary. Missing, duplicate,
out-of-calendar and incompatible observations are errors.

.. list-table::
   :header-rows: 1

   * - Kind
     - Unit and convention
   * - ``power``
     - ``GBP/MWh``, ``EUR/MWh`` or ``USD/MWh`` of electricity.
   * - ``fuel``
     - ``GBP/MWh_fuel``, ``EUR/MWh_fuel`` or ``USD/MWh_fuel``.
       The source defines the fuel and its energy basis.
   * - ``carbon``
     - ``GBP/tCO2e``, ``EUR/tCO2e`` or ``USD/tCO2e``.
   * - ``weather``
     - ``degC``, ``m/s``, ``W/m2`` or ``mm``.
   * - ``demand``
     - Nonnegative ``MWh`` for the supplied period.
   * - ``fx``
     - Target units per one source unit, such as ``GBP/EUR`` for GBP per
       EUR. Supply GBP, EUR or USD. Quotes and reciprocals must be
       positive and finite. Supplied reciprocals and triangles agree to
       the existing FX relative tolerance of 1e-9 on each path and date.
   * - ``rate``
     - Annualized interest rate as a ``fraction`` above -1. Negative rates
       within this bound are valid.
   * - ``inflation``
     - Annualized price growth as a ``fraction`` above -1.

Different series may retain distinct price bases. Values are returned
as finite floats. The importer preserves supplied values and calendars.
Further interpretation, such as fuel energy basis, interest rate index,
growth-to-CPI conversion and valuation, belongs to the consumer of the
series and its source documentation. One ensemble uses one calendar.
Hourly observations, transformation between bases, and forecast or risk
simulation are outside this interface.

Capture and replay
------------------

:func:`lconrg.capture_market_paths` returns a JSON-serializable snapshot.
Save it with ``json.dump`` and pass its filename to
:func:`lconrg.replay_market_paths`. The snapshot embeds original bytes of
both input files and records SHA-256 fingerprints using their
manifest-relative names. Replay verifies the snapshot and source hashes
and reruns input validation on the embedded files. These hashes check
integrity. Keep snapshots containing sensitive input files private.

CSV works with the core installation. For Parquet, install the
``lconrg-uk[parquet]`` extra. Within the checkout, select it with
``uv run --locked --extra parquet`` for both import and replay.

Run the example from the repository root::

   uv run --locked python docs/examples/risk/market_paths.py
   uv run --locked --extra parquet pytest tests/test_market_paths.py

The example imports two weighted paths, ``calm`` at 0.25 and
``windy`` at 0.75, and the unweighted ``high-gas`` stress. On leap day
the windy path pairs GBP -6 per MWh with 19 m/s wind. The stress has
GBP 99 per MWh of fuel on that date. The script deletes its copies of
the input files before replay and compares the full result and hashes.

Python API
----------

.. autofunction:: lconrg.load_market_paths

.. autofunction:: lconrg.capture_market_paths

.. autofunction:: lconrg.replay_market_paths

.. autoclass:: lconrg.MarketPathSet

.. autoclass:: lconrg.MarketPathCalendar

.. autoclass:: lconrg.MarketPathSeries

.. autoclass:: lconrg.MarketPath

.. autoclass:: lconrg.MarketObservation
