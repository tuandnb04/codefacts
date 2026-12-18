from pathlib import Path

import pytest

from codefacts.cache import load_previous_cache
from codefacts.cli import main
from codefacts.scanner import collect_files
from codefacts.scorer import score_reports
from tests.conftest import ExtractFn


def test_scanner_skips_tests_and_inactive_langs(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": "import os\nX = os.getenv('X')\n",
            "foo_test.py": "import os\nY = os.getenv('Y')\n",
            "main.go": "package main\n",
            ".github/workflows/ci.yml": "name: ci\n",
            ".pre-commit-config.yaml": "repos: []\n",
        }
    )
    assert list(data["files"].keys()) == ["app.py"]
    assert [c["variable"] for c in data["config_reads"]] == ["X"]


def test_llm_flag_without_hook_returns_exit_2(tmp_path: Path) -> None:
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out), "--llm"]) == 2


def test_corrupt_previous_cache_falls_back(extract: ExtractFn, tmp_path: Path) -> None:
    prev = tmp_path / "prev.json"
    prev.write_text("{}", encoding="utf-8")
    data = extract({}, extra_args=["--previous", str(prev)])
    assert data["complete"] is True


def test_cli_version_matches_report(
    extract: ExtractFn,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = extract({})
    assert main(["version"]) == 0
    version_out = capsys.readouterr().out.strip()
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


def test_scanner_handles_uppercase_yaml_suffix(extract: ExtractFn) -> None:
    data = extract(
        {
            "LOGGING.YAML": (
                "version: 1\nformatters:\n  s:\n    format: '%(levelname)s %(message)s'\n"
            )
        }
    )
    assert list(data["files"].keys()) == ["LOGGING.YAML"]
    assert len(data["log_formats"]) == 1


def test_cli_extract_invalid_paths(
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


@pytest.mark.parametrize(
    ("content", "expected_err"),
    [
        ("{", "failed to read score inputs"),
        ("[]", "JSON objects"),
    ],
)
def test_cli_score_invalid_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
    expected_err: str,
) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(content, encoding="utf-8")
    truth = tmp_path / "truth.json"
    truth.write_text("{}", encoding="utf-8")
    assert main(["score", str(bad_json), "--truth", str(truth)]) == 2
    assert expected_err in capsys.readouterr().err


def test_scorer_filter_columns_alignment() -> None:
    pred: dict[str, list[dict[str, object]]] = {
        "db_accesses": [
            {
                "file": "a.py",
                "line": 10,
                "function": "f",
                "table": "public.orders",
                "op": "read",
                "filter_columns": ["id"],
            },
            {
                "file": "a.py",
                "line": 10,
                "function": "f",
                "table": "public.orders",
                "op": "read",
                "filter_columns": [],
            },
        ]
    }
    gold: dict[str, list[dict[str, object]]] = {
        "db_accesses": [
            {
                "file": "a.py",
                "line": 10,
                "function": "f",
                "table": "public.orders",
                "op": "read",
                "filter_columns": [],
            },
            {
                "file": "a.py",
                "line": 10,
                "function": "f",
                "table": "public.orders",
                "op": "read",
                "filter_columns": ["id"],
            },
        ]
    }
    sc = score_reports(pred, gold)
    assert sc["db_accesses"]["tp"] == 2
    assert sc["filter_columns"]["tp"] == 1
    assert sc["filter_columns"]["precision"] == 1.0
    assert sc["filter_columns"]["recall"] == 1.0


def test_scorer_filter_columns_empty_precision() -> None:
    gold_with_filter: dict[str, list[dict[str, object]]] = {
        "db_accesses": [
            {
                "file": "a.py",
                "line": 10,
                "function": "f",
                "table": "public.orders",
                "op": "read",
                "filter_columns": ["id"],
            }
        ]
    }
    sc_miss = score_reports({"db_accesses": []}, gold_with_filter)
    assert sc_miss["filter_columns"]["precision"] == 0.0
    assert sc_miss["filter_columns"]["recall"] == 0.0

    sc_both_empty = score_reports({"db_accesses": []}, {"db_accesses": []})
    assert sc_both_empty["filter_columns"]["precision"] == 1.0
    assert sc_both_empty["filter_columns"]["recall"] == 1.0


def test_scorer_closest_line_tie_breaking() -> None:
    pred: dict[str, list[dict[str, object]]] = {
        "config_reads": [
            {"file": "a.py", "line": 10, "variable": "X"},
            {"file": "a.py", "line": 11, "variable": "X"},
        ]
    }
    gold: dict[str, list[dict[str, object]]] = {
        "config_reads": [
            {"file": "a.py", "line": 10, "variable": "X"},
            {"file": "a.py", "line": 13, "variable": "X"},
        ]
    }
    sc = score_reports(pred, gold)
    assert sc["config_reads"]["tp"] == 2


def test_scanner_skips_unreadable_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = tmp_path / "good.py"
    bad = tmp_path / "bad.py"
    good.write_text("x = 1\n", encoding="utf-8")
    bad.write_text("y = 2\n", encoding="utf-8")

    orig_read_bytes = Path.read_bytes

    def flaky_read_bytes(self: Path) -> bytes:
        if self == bad:
            raise OSError("broken symlink")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read_bytes)
    files = collect_files(tmp_path)
    assert [rel for rel, _, _ in files] == ["good.py"]


def test_scorer_order_independent() -> None:
    sc = score_reports(
        {
            "config_reads": [
                {"file": "a.py", "line": 11, "variable": "X"},
                {"file": "a.py", "line": 10, "variable": "X"},
            ]
        },
        {
            "config_reads": [
                {"file": "a.py", "line": 10, "variable": "X"},
                {"file": "a.py", "line": 13, "variable": "X"},
            ]
        },
    )
    assert sc["config_reads"]["tp"] == 2


def test_cli_score_rejects_bad_types(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"db_accesses": "not-a-list"}', encoding="utf-8")
    truth = tmp_path / "truth.json"
    truth.write_text("{}", encoding="utf-8")
    assert main(["score", str(bad), "--truth", str(truth)]) == 2
    assert "invalid score input" in capsys.readouterr().err


def test_score_and_cache_accept_utf8_bom(tmp_path: Path) -> None:
    empty = (
        b"\xef\xbb\xbf"
        b'{"analyzer_version":"v1","complete":true,"files":{},'
        b'"db_accesses":[],"log_writes":[],"log_formats":[],'
        b'"config_reads":[],"outbound_calls":[],"unresolved":[]}'
    )
    f1 = tmp_path / "facts.json"
    t1 = tmp_path / "truth.json"
    f1.write_bytes(empty)
    t1.write_bytes(empty)
    assert main(["score", str(f1), "--truth", str(t1)]) == 0
    assert load_previous_cache(f1, "v1") is not None
