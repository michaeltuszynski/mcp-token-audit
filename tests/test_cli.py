"""End-to-end CLI tests including CSV output. No network/keys required."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from mcp_token_audit.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_count_prints_table_and_total(capsys):
    rc = main(["count", str(EXAMPLES / "small-server.json")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "tool" in out
    assert "get_weather" in out
    assert "Grand total" in out
    assert "% of a 200,000-token context window" in out


def test_count_csv_output(tmp_path, capsys):
    csv_path = tmp_path / "out.csv"
    rc = main(["count", str(EXAMPLES / "small-server.json"), "--csv", str(csv_path)])
    assert rc == 0
    rows = list(csv.DictReader(csv_path.open()))
    assert {"tool", "tokens", "pct_of_total"} == set(rows[0].keys())
    assert len(rows) == 3
    # Every token count is a positive integer; percentages sum to ~100.
    assert all(int(r["tokens"]) > 0 for r in rows)
    total_pct = sum(float(r["pct_of_total"]) for r in rows)
    assert abs(total_pct - 100.0) < 0.5


def test_count_custom_context_window(capsys):
    main(["count", str(EXAMPLES / "github-like.json"), "--context-window", "50000"])
    out = capsys.readouterr().out
    assert "50,000-token context window" in out


def test_defer_writes_manifest(tmp_path, capsys):
    out_path = tmp_path / "manifest.json"
    rc = main(
        [
            "defer",
            str(EXAMPLES / "github-like.json"),
            "--keep",
            "4",
            "--out",
            str(out_path),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "BEFORE (all resident)" in out
    assert "AFTER  (core only)" in out
    assert "Reduction" in out

    manifest = json.loads(out_path.read_text())
    assert manifest["encoding"] == "cl100k_base"
    resident = [t for t in manifest["tools"] if not t["defer_loading"]]
    deferred = [t for t in manifest["tools"] if t["defer_loading"]]
    assert len(resident) == 4
    assert len(deferred) == len(manifest["tools"]) - 4
    assert manifest["after_resident_tokens"] < manifest["before_resident_tokens"]


def test_defer_requires_a_selector(capsys):
    rc = main(["defer", str(EXAMPLES / "small-server.json")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "--keep" in err


def test_count_missing_file_returns_error(capsys):
    rc = main(["count", "/no/such/file.json"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "error:" in err
