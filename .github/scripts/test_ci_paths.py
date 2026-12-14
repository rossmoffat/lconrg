"""Exercise CI routing independently of application dependencies."""

from unittest import TestCase, main
from unittest.mock import Mock, patch

from ci_paths import FULL, Scope, classify, pull_request_scope


class RoutingTests(TestCase):
    """Tests for route classification and PR diff handling."""

    def test_app_paths_do_not_enable_library_checks(self) -> None:
        """Workspace paths and sample data require app checks only."""
        for path in (
            "apps/studio/docs/guide.md",
            "apps/studio/src/lconrg_app/focus.py",
            "apps/studio/qa/studio_polish.py",
            "samples/desnz/forecast.csv",
            "streamlit_app.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(classify([path]), Scope(False, True, False))

    def test_library_docs_do_not_enable_app_or_matrix(self) -> None:
        """Docs can build without unrelated checks."""
        self.assertEqual(classify(["docs/reference.rst"]), Scope(False, False, True))

    def test_library_code_enables_consumers(self) -> None:
        """Public-facing library changes require all consumer checks."""
        self.assertEqual(classify(["src/lconrg/scenario.py"]), FULL)

    def test_path_sets_are_unioned(self) -> None:
        """Combined changes request every applicable group."""
        self.assertEqual(
            classify(["tests/test_cli.py", "apps/studio/docs/guide.md"]),
            Scope(True, True, False),
        )

    def test_shared_unknown_and_empty_enable_all(self) -> None:
        """Uncertainty must never suppress checks."""
        for paths in (["uv.lock"], [".github/workflows/tests.yml"], ["new-dir/x"], []):
            with self.subTest(paths=paths):
                self.assertEqual(classify(paths), FULL)

    def test_unusable_git_refs_enable_all(self) -> None:
        """Unusable diff data fails open to the full suite."""
        self.assertEqual(pull_request_scope("reference", "other-ref"), FULL)
        with patch("ci_paths.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(pull_request_scope("a" * 40, "b" * 40), FULL)

    def test_git_paths_are_nul_delimited_and_movements_report_both_sides(self) -> None:
        """Diff handling preserves names and both sides of moves."""
        with patch(
            "ci_paths.subprocess.run",
            return_value=Mock(stdout=b"tests/test_old.py\0apps/studio/docs/a\nb.md\0"),
        ) as run:
            self.assertEqual(
                pull_request_scope("a" * 40, "b" * 40), Scope(True, True, False)
            )
        self.assertIn("--no-renames", run.call_args.args[0])
        self.assertIn("-z", run.call_args.args[0])


if __name__ == "__main__":
    main()
