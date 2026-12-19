# LCONRG refactoring and release checks

The implementation starts from [d8dcec1](https://github.com/rossmoffat/lconrg/commit/d8dcec1253f3bebcee197b2a8935eef1633deca3).
The original checkout was fast-forwarded to that revision. Before any changes,
310 tests passed on Python 3.12.14. The local calendar-version candidate is
`2026.12.18`. Studio requires the matching library because its presenters
consume the new comparison and reporting interfaces.

## What changed

| Plan items | Implementation and evidence |
| --- | --- |
| 00, 01, 03 | Preserved the fixes from #130 and #131 and the deprecated Python API removal in #132. Compared 30 sample cases with the pristine revision. Added dated and annual regression cases and a [migration example](legacy-migration.md). |
| 04–06 | Pricing selects the effective hurdle, timeline and monetary periods. The ledger validates active costs before conversion. Both tariffs use ledger weights. The headline and its breakdown share the discounted capacity-year denominator. |
| 07–09 | CLI, Focus, Matrix and frozen cost tables use the same comparison policy. The public decision records blocking reasons, rate warnings and whether both cases explicitly use matching portfolio hurdles. A single measure fixes the units for both operands. |
| 10–11 | Strict replay verifies the installed version and recalculation. Historical viewing checks structure, integrity and ledger arithmetic without engine evaluation. Opening inputs creates a new draft. Typed Focus presenters preserve widget keys. |
| 12–13 | Schedule fields are registered per section. Both CLI exports are staged before publication. Exclusive hard links prevent overwrites. A failed publication removes files still identified as belonging to that invocation. |
| 14, 16 | The release workflow only responds to a published release. Verification checks tag and version, tests, strict distribution metadata and the installed wheel. Trusted Publishing remains restricted to the PyPI job. |
| 02, 15, 17 | Browser setup has separate reporting. The two Chromium lanes remain mandatory. See [assurance](../apps/studio/docs/assurance.md), [benchmark](../apps/studio/docs/benchmark-refactor.md) and [rollout review](../apps/studio/docs/rollout-review.md). |

## Financial review

The 30 sample comparisons matched exactly across the ledger, annual and
lifetime results, breakdown, pricing metadata and available tariff and audit
outputs. The additional dated fixture was generated from a separate archive
of d8dcec1. It combines a stub, capital before operation, negative nominal
fuel prices, a varying CPI forecast and retirement costs. Tests also check
both discounted revenue identities independently and count timeline builds.

For a dated plant, a field month takes priority over its field year, followed
by the plant month, plant year and financial defaults for that cost. A lone
year resolves to December. Market metadata applies to its supplied columns.
Legacy undated inputs retain their original convention.

Differences in raw input years can now produce a valid comparison after
normalisation. Different physical dispatch windows can withhold SRMC even
when LCOE remains comparable. No financing assumptions are silently changed.

## Release decision

The package follows the normal CI and release process. Classic remains the
default application. Studio rollout is tracked separately.
A supported destination filesystem must permit hard links for CLI exports.
Multi-file publication cannot guarantee atomic recovery across a process
crash or filesystem failure.

The networked Sphinx check could not fetch the Python, NumPy and pandas
intersphinx inventories. With just those mappings disabled for the local
build, strict Sphinx passed. The repository keeps its normal online checks.
The Playwright CDN denied the pinned Chromium download. Local testing used
system Chromium 156.0.8078.79 on both Streamlit 1.51.0 and 1.68.0. Smoke and
polish passed on each, including both sparse Matrix selection orders.

[PR checks on eb53a15](https://github.com/rossmoffat/lconrg/actions/runs/50415113644)
passed the networked documentation build, both pinned Chromium lanes, the
400% extension test and advisory WebKit. The ten-run stability check, manual screen reader and
physical iPhone Safari checks remain outstanding. Keep Classic as default.

## Local verification

| Check | Result |
| --- | --- |
| Library | 153 tests passed on Python 3.11, 3.12 and 3.13. The pandas 2 compatibility run also passed. Coverage on 3.12 was 91.34%. |
| Studio | 186 tests passed in an isolated run with 88.07% coverage. |
| Static checks | Ruff lint and format, mypy, lockfile verification and Git whitespace checks passed. |
| Packaging | Both distributions passed strict Twine checks. A fresh environment installed the wheel and ran the verification script outside the checkout with isolated Python. |
| Zoom | Chromium's extension worker failed to start locally. A fresh profile with native browser zoom changed the viewport from 1280 to 320 CSS pixels and the pixel ratio from 1 to 4. The page fit horizontally and the focused gas field remained fully visible. The extension test subsequently passed in CI. |
| Focus performance | All 200 measured edits displayed the expected revision and values. Warmed p95 acknowledgement was below 13 ms for both scopes. The updated headline took 357 ms for case edits and 309 ms for shared edits at p95, exceeding the 250 ms target. |

## Remaining work in order

1. **CI agent** — Follow the [browser procedure](../apps/studio/docs/assurance.md)
   with ten consecutive passes on each mandatory lane. Record the CI run,
   browser versions, zoom result and WebKit findings. Keep the first failing
   trace if any lane stops.
2. **Performance agent** — Follow the [benchmark commands](../apps/studio/docs/benchmark-refactor.md#reproduce).
   Profile work before the Focus mount and the interval from delivery to
   browser paint separately. Change one source of latency at a time. Repeat
   both 50-edit patterns per scope on the same idle runner. Preserve revision
   checks and report p95 for both acknowledgement and the committed headline.
3. **Accessibility reviewer** — Exercise the same edit, compare and restore
   journeys on physical iPhone Safari and with a screen reader. Record device,
   OS, browser, reader, focus order and announced values. Check that historical
   results remain clearly distinguished from recalculated drafts.
4. **Maintainer** — Review the [workflow gaps](../apps/studio/docs/rollout-review.md)
   and evidence before any default switch. Treat library publication as a
   separate decision. Confirm the calendar version and matching Studio minimum
   before tagging.
