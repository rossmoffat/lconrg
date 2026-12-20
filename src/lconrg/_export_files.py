"""Publish staged exports atomically without overwriting existing files."""

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, TypeVar

_ExportData = TypeVar("_ExportData")


def _publish_exports(
    exports: dict[Path, Callable[[IO[str], _ExportData], None]],
    results: _ExportData,
) -> None:
    """Publish complete text files without replacing existing destinations."""
    staged: dict[Path, Path] = {}
    published: list[Path] = []
    complete = False
    try:
        for target, write in exports.items():
            with tempfile.NamedTemporaryFile(
                mode="w",
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=target.parent,
                encoding="utf-8",
                newline="",
                delete=False,
            ) as output:
                staged[target] = Path(output.name)
                write(output.file, results)
        for target, temporary in staged.items():
            os.link(temporary, target)
            published.append(target)
        complete = True
    finally:
        try:
            if not complete:
                for target in published:
                    if target.exists() and os.path.samestat(
                        target.lstat(), staged[target].stat()
                    ):
                        target.unlink(missing_ok=True)
        finally:
            for temporary in staged.values():
                temporary.unlink(missing_ok=True)
