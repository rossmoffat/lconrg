"""Exercise scheduling without touching GitHub."""

import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import coordinator as c


def task(number: int, priority: int = 0, blocked: int = 0) -> dict:
    """Make an open child task."""
    return dict(
        number=number,
        state="open",
        body=f"#136 · P{priority}",
        issue_dependencies_summary={"blocked_by": blocked},
    )


class CoordinatorTests(TestCase):
    """Exercise gates, resumption and exclusive ownership."""

    def test_order_and_blockers(self) -> None:
        """Prefer unblocked P0 tasks in numerical order."""
        tasks = [task(138, 1), task(141), task(140), task(139, blocked=2)]
        self.assertEqual(c.select(147, tasks, []), {"action": "start", "issue": 140})
        self.assertEqual(c.select(147, tasks[-1:], [])["action"], "blocked")
        self.assertEqual(c.select(147, tasks[:1], [])["issue"], 138)

    def test_resume(self) -> None:
        """Open PRs and orphaned branches take precedence over duplicate work."""
        pulls = [
            dict(number=1, head={"ref": "fix"}, body="Closes #137"),
            dict(number=2, head={"ref": "other"}, body="Fixes #1370"),
        ]
        self.assertEqual(c.select(147, [task(137)], pulls)["pulls"], [1])
        with (
            patch.object(
                c, "pages", side_effect=[[task(t) for t in c.TRACKERS], [task(137)], []]
            ),
            patch.object(c, "git", return_value="sha"),
        ):
            self.assertEqual(c.run()["action"], "inspect existing branch")

    def test_partial_pr(self) -> None:
        """A partial PR takes precedence even while someone edits its task."""
        row = task(137)
        row["body"] = None
        pr = dict(number=201, head={"ref": "feature"}, body="Refs #137")
        self.assertEqual(c.select(147, [row], [pr])["pulls"], [201])
        with self.assertRaises(ValueError):
            c.select(147, [row], [])

    def test_gates(self) -> None:
        """Closed children alone cannot start the next milestone."""
        rows = [task(t) for t in reversed(c.TRACKERS)]
        self.assertEqual(c.active(rows), 147)
        with self.assertRaises(ValueError):
            c.active(rows[1:])
        rows[-1].update(
            state="closed",
            state_reason="completed",
            sub_issues_summary=dict(completed=10, total=10),
        )
        self.assertEqual(c.active(rows), 154)
        self.assertEqual(c.select(147, rows[-1:], [])["action"], "review gate")
        rows[-1]["state_reason"] = "not_planned"
        with self.assertRaises(ValueError):
            c.active(rows)
        self.assertEqual(c.select(147, rows[-1:], [])["action"], "review closure")

    def test_exclusive_lock(self) -> None:
        """A second run cannot acquire or release an existing local test lock."""
        with TemporaryDirectory() as remote, patch.object(c, "REMOTE", remote):
            c.git("init", "--bare", "-q", remote)
            # Simulate a fresh clone without requiring an upstream branch.
            original = c.git

            def local(*args: str) -> str:
                if args[0] == "rev-parse":
                    return original("rev-parse", "HEAD")
                return original(*args)

            with (
                patch.object(c, "git", local),
                patch.dict(
                    "os.environ",
                    {
                        "GIT_AUTHOR_NAME": "Test",
                        "GIT_AUTHOR_EMAIL": "test@example.org",
                        "GIT_COMMITTER_NAME": "Test",
                        "GIT_COMMITTER_EMAIL": "test@example.org",
                    },
                ),
            ):
                marker = c.lock()
                with self.assertRaises(subprocess.CalledProcessError):
                    c.lock()
                with self.assertRaises(subprocess.CalledProcessError):
                    c.unlock("1" * 40)
                self.assertTrue(c.git("ls-remote", remote, c.LOCK).startswith(marker))
                c.unlock(marker)
                self.assertFalse(c.git("ls-remote", remote, c.LOCK))
