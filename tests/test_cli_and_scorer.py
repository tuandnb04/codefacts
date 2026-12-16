"""Tests for scanner, CLI flags, and scorer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codefacts.cli import main
from codefacts.scorer import score_reports


def test_scanner_skips_test_files_and_unsupported_langs(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import os\nX = os.getenv('X')\n", encoding="utf-8")
    (tmp_path / "foo_test.py").write_text("import os\nY = os.getenv('Y')\n", encoding="utf-8")
    (tmp_path / "main.go").write_text("package main\n", encoding="utf-8")
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert list(data["files"].keys()) == ["app.py"]
    assert [c["variable"] for c in data["config_reads"]] == ["X"]


def test_llm_flag_without_hook_returns_exit_2(tmp_path: Path) -> None:
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out), "--llm"]) == 2


def test_previous_corrupt_cache_falls_back_and_version_matches_extract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "facts.json"
    prev = tmp_path / "prev.json"
    prev.write_text("{}", encoding="utf-8")
    assert main(["extract", str(tmp_path), "--out", str(out), "--previous", str(prev)]) == 0
    assert main(["version"]) == 0
    version_out = capsys.readouterr().out.strip()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["analyzer_version"] == version_out


def test_scorer_checks_unresolved_kind() -> None:
    pred: dict[str, list[dict[str, object]]] = {
        "unresolved": [{"file": "a.py", "line": 10, "kind": "db_access", "reason": "x"}]
    }
    gold: dict[str, list[dict[str, object]]] = {
        "outbound_calls": [{"file": "a.py", "line": 10, "function": "f", "protocol": "http"}]
    }
    sc = score_reports(pred, gold)
    assert sc["silent_miss"]["missed"] == 1


def test_scanner_handles_uppercase_yaml_suffix(tmp_path: Path) -> None:
    (tmp_path / "LOGGING.YAML").write_text(
        "version: 1\nformatters:\n  s:\n    format: '%(levelname)s %(message)s'\n",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert list(data["files"].keys()) == ["LOGGING.YAML"]
    assert len(data["log_formats"]) == 1


def test_cli_missing_or_invalid_inputs_return_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path / "missing_dir"), "--out", str(out)]) == 2
    assert "directory not found" in capsys.readouterr().err

    assert (
        main(
            [
                "extract",
                str(tmp_path),
                "--tables",
                str(tmp_path / "missing_tables.txt"),
                "--out",
                str(out),
            ]
        )
        == 2
    )
    assert "tables file not found" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{", encoding="utf-8")
    truth = tmp_path / "truth.json"
    truth.write_text("{}", encoding="utf-8")
    assert main(["score", str(bad_json), "--truth", str(truth)]) == 2
    assert "failed to read score inputs" in capsys.readouterr().err

    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    assert main(["score", str(list_json), "--truth", str(truth)]) == 2
    assert "JSON objects" in capsys.readouterr().err
