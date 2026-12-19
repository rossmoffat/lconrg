"""Exercise failure handling and no-overwrite guarantees of CLI exports."""

import json
import os

from click.testing import CliRunner

from lconrg import cli

from .test_dated_pricing import settings


def _run(tmp_path):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(settings()), encoding="utf-8")
    ledger = tmp_path / "ledger.csv"
    audit = tmp_path / "audit.csv"
    result = CliRunner().invoke(
        cli.main,
        ["run", str(case), "--csv", str(ledger), "--inflation-audit-csv", str(audit)],
    )
    assert not list(tmp_path.glob(".*.tmp"))
    return result, ledger, audit


def test_existing_output_is_preserved(tmp_path):
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("existing")
    result, ledger, audit = _run(tmp_path)
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert ledger.read_text() == "existing"
    assert not audit.exists()


def test_file_created_during_publication_is_preserved(tmp_path, monkeypatch):
    link = os.link

    def race(source, target):
        if target.name == "audit.csv":
            target.write_text("created by another writer")
        link(source, target)

    monkeypatch.setattr(cli.os, "link", race)
    result, ledger, audit = _run(tmp_path)
    assert result.exit_code == 1
    assert "Could not publish exports" in result.output
    assert not ledger.exists()
    assert audit.read_text() == "created by another writer"
    assert "saved to" not in result.output


def test_serialization_failure_leaves_no_outputs(tmp_path, monkeypatch):
    def broken_writer(output, results):
        output.write("partial audit")
        raise OSError("disk full")

    monkeypatch.setattr(cli, "write_inflation_audit", broken_writer)
    result, ledger, audit = _run(tmp_path)
    assert result.exit_code == 1
    assert "disk full" in result.output
    assert not ledger.exists()
    assert not audit.exists()
