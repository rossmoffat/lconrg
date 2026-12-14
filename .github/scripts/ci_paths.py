"""Identify which test groups a pull request needs; default to the full suite."""

import argparse
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from typing import NamedTuple


class Scope(NamedTuple):
    """Whether each independently scheduled group must run."""

    library: bool
    studio: bool
    docs: bool


FULL = Scope(library=True, studio=True, docs=True)


def classify(paths: Iterable[str]) -> Scope:
    """Classify both sides of moves; make unclassified paths run everything."""
    library = studio = docs = False
    for path in paths:
        if path in {"README.rst", "CHANGELOG.md"}:
            docs = True
        elif path.startswith("apps/studio/") or path == "streamlit_app.py":
            studio = True
        elif path.startswith("samples/") or path.startswith("docs/studio-"):
            studio = True
        elif path.startswith("src/"):
            library = studio = docs = True
        elif path.startswith("tests/"):
            library = True
        elif path.startswith("docs/") or path == ".readthedocs.yml":
            docs = True
        else:
            # Includes all lock/config/workflow changes and unfamiliar paths.
            return FULL
    return Scope(library, studio, docs) if library or studio or docs else FULL


def pull_request_scope(base: str, head: str) -> Scope:
    """Resolve the PR's diff, failing open to the full suite on diff errors."""
    if not all(re.fullmatch(r"[a-f0-9]{40}", sha) for sha in (base, head)):
        return FULL
    git_path = shutil.which("git")
    if git_path is None:
        return FULL
    try:
        diff = subprocess.run(  # noqa: S603
            [
                git_path,
                "diff",
                "--name-only",
                "--no-renames",
                "-z",
                f"{base}...{head}",
                "--",
            ],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return FULL
    return classify(os.fsdecode(path) for path in diff.stdout.split(b"\0") if path)


def main() -> None:
    """Write GitHub Actions step outputs (or print them for a local dry run)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--head", default="")
    args = parser.parse_args()
    scope = (
        pull_request_scope(args.base, args.head)
        if args.event == "pull_request"
        else FULL
    )
    outputs = "".join(f"{k}={str(v).lower()}\n" for k, v in scope._asdict().items())
    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as output:
            output.write(outputs)
    print(outputs, end="")


if __name__ == "__main__":
    main()
