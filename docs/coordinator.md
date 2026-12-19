# Coordinator runbook

## Resume a delivery session

Read [#136](https://github.com/rossmoffat/lconrg/issues/136) and the
[roadmap](roadmap.md). Use a clean clone of rossmoffat/lconrg with Python 3.11–3.13,
uv, Git and GitHub CLI authenticated for this repository. Fetch origin/master and tags.
Check that v2026.12.19 resolves to 3b9079a58c316b97a24758416077be1e63102229
and is an ancestor of origin/master. Preserve local work. Run the trusted coordinator
from master, never a contributor's branch.

1. Run `python .github/scripts/coordinator.py` for read-only JSON. It queries the
   ten trackers under #136 in milestone order and the first open tracker's native
   sub-issues. It uses GitHub's current blocked-by counts and orders P0 before P1,
   then lowest issue number. A changed tracker list or incomplete API response needs
   investigation. Keep priorities on the first line of each task.
2. Check open PRs, outstanding reviews, CI and the latest issue handoff. For
   `inspect open PRs`, inspect the indicated PRs before starting anything else.
   Resolve in-scope comments or failures on the existing trusted branch. For
   `inspect existing branch`, compare its commits with master and locate prior PRs.
   Never overwrite another run's branch. For `blocked` or `review closure`, reconcile
   dependencies or seek a decision. For `review gate`, follow the gate below.
   For `complete`, stop. If nothing has changed since the previous handoff, avoid
   duplicate comments and agent calls.
3. Before writing, obtain the exclusive lock below. Re-run selection under the lock.
   Check the issue is open, unassigned or yours, part of this roadmap, and each
   prerequisite has actually been delivered. Check the tracker and owner decisions
   even if GitHub removed a dependency. If uncertain, report the blocker.
4. For `start`, create `coordinator/<number>` from origin/master. Use one issue per
   cycle. Start small, then run independent tests or review in parallel where useful.
   Use [model routing](model-routing.md) and [validation](validation.md).
5. Push the delivery branch and open a PR against master. Link the issue with
   `Closes #NNN` only when this PR completes it. For a partial change use `Refs #NNN`.
   Monitor CI and review. Follow the repository's protected branch rules.
   Require recorded owner authority for automatic merging. Otherwise leave the PR
   ready for review. A passing test suite by itself grants no merge authority.
6. Record the handoff, release the lock and re-read live state next cycle. After merge
   verify issue closure, parent progress and newly eligible work. Never advance on a
   closed, unmerged PR.

## Exclusive run lock

The parent coordinator alone runs these commands from the same trusted checkout.
Capture the marker in the private run log. Use a finally block or shell exit trap
for release. Keep the marker across tool calls. A failed acquisition means stop all
writes and inspect the error. A failed release needs manual reconciliation.

```sh
python .github/scripts/coordinator.py --lock
# Save the returned 40-character marker, then recheck the queue.
python .github/scripts/coordinator.py
# After completing the cycle, substitute the saved marker.
python .github/scripts/coordinator.py --unlock MARKER
```

The remote branch coordination/active-run holds a unique empty marker commit on
origin/master. Git leases require an absent ref on acquire and the exact marker on
release. No automatic expiry. After a crash confirm the owner has stopped, inspect
the marker and outstanding work, and release only the confirmed abandoned marker.
No manual deletion of an active lock. Never run workers with independent publish rights.

## Acceptance and handoff

Use this short update on the delivery issue when state changes.

```text
Issue / branch / PR / commit
Completed work and independent evidence
Checks, observed results and unresolved differences
Current blocker, requested decision or next eligible action
```

For a gate, confirm every child was completed, reconcile the milestone acceptance
conditions with independent evidence, document supported coverage and unresolved
risks, and obtain a fresh milestone review. Record the decision on the tracker.
Close the tracker and corresponding milestone only on accepted evidence. Check #136
and the selector again. Human specialist approval remains mandatory where specified.

Scheduled runs use the same procedure. Check GitHub read/write, Git access and agent
availability before delegation. A missing capability requires a handoff, never a
second implementation. Keep the first scheduled cycle bounded to one issue.
