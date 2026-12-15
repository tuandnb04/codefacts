"""Tests for CodeFactsReport.from_dict and incremental cache helpers."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.cache import load_previous_cache, partition_files, reuse_cached_facts
from codefacts.schema import (
    CodeFactsReport,
    ConfigRead,
    DbAccess,
    LogField,
    LogFormat,
    LogWrite,
    OutboundCall,
    UnresolvedItem,
)


def test_report_from_dict_round_trip() -> None:
    report = CodeFactsReport(
        analyzer_version="codefacts 0.1.0 rules deadbeef",
        complete=True,
        files={"app/a.py": "sha256:111", "app/b.py": "sha256:222"},
        db_accesses=[
            DbAccess(
                file="app/a.py",
                line=10,
                function="load",
                op="read",
                table="public.orders",
                filter_columns=["id"],
                join_columns=["user_id"],
                conditions=["status = 'open'"],
                found_by="llm",
            )
        ],
        log_writes=[
            LogWrite(
                file="app/a.py",
                line=12,
                function="load",
                fields=[LogField(name="order_id", from_="public.orders.id")],
                found_by="llm",
            )
        ],
        log_formats=[LogFormat(file="app/b.py", line=3, format="%(levelname)s %(message)s")],
        config_reads=[
            ConfigRead(
                file="app/b.py",
                line=5,
                name="PAYMENTS_URL",
                variable="PAYMENTS_URL",
                required=False,
                default="http://localhost:8080",
            )
        ],
        outbound_calls=[
            OutboundCall(
                file="app/a.py",
                line=20,
                function="charge",
                protocol="http",
                method="POST",
                base="PAYMENTS_URL",
                path="/v1/charges",
            )
        ],
        unresolved=[
            UnresolvedItem(
                file="app/b.py",
                line=30,
                kind="outbound_call",
                reason="dynamic url",
            )
        ],
    )

    restored = CodeFactsReport.from_dict(report.to_dict())
    assert restored.to_dict() == report.to_dict()


def test_load_previous_cache_missing_and_corrupt(tmp_path: Path) -> None:
    ver = "codefacts 0.1.0 rules deadbeef"
    assert load_previous_cache(None, ver) is None
    assert load_previous_cache(tmp_path / "missing.json", ver) is None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert load_previous_cache(bad_json, ver) is None

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[]", encoding="utf-8")
    assert load_previous_cache(non_dict, ver) is None

    missing_ver = tmp_path / "no_ver.json"
    missing_ver.write_text('{"files": {}}', encoding="utf-8")
    assert load_previous_cache(missing_ver, ver) is None

    bad_ver_type = tmp_path / "bad_ver.json"
    bad_ver_type.write_text('{"analyzer_version": 123}', encoding="utf-8")
    assert load_previous_cache(bad_ver_type, ver) is None


def test_load_previous_cache_version_and_incomplete_invalidation(tmp_path: Path) -> None:
    ver = "codefacts 0.1.0 rules deadbeef"
    prev_path = tmp_path / "prev.json"

    stale = CodeFactsReport(analyzer_version="codefacts 0.1.0 rules 00000000", complete=True)
    prev_path.write_text(stale.to_json(), encoding="utf-8")
    assert load_previous_cache(prev_path, ver) is None

    incomplete = CodeFactsReport(analyzer_version=ver, complete=False)
    prev_path.write_text(incomplete.to_json(), encoding="utf-8")
    assert load_previous_cache(prev_path, ver) is None

    valid = CodeFactsReport(analyzer_version=ver, complete=True, files={"a.py": "sha256:111"})
    prev_path.write_text(valid.to_json(), encoding="utf-8")
    loaded = load_previous_cache(prev_path, ver)
    assert loaded is not None
    assert loaded.files == {"a.py": "sha256:111"}


def test_partition_files_and_reuse_cached_facts(tmp_path: Path) -> None:
    keep_path = tmp_path / "keep.py"
    edit_path = tmp_path / "edit.py"
    added_path = tmp_path / "added.py"
    current_files = [
        ("keep.py", keep_path, "sha256:keep"),
        ("edit.py", edit_path, "sha256:edit-new"),
        ("added.py", added_path, "sha256:added"),
    ]

    changed_none, unchanged_none = partition_files(current_files, None)
    assert changed_none == current_files
    assert unchanged_none == set()

    previous = CodeFactsReport(
        analyzer_version="codefacts 0.1.0 rules deadbeef",
        files={
            "keep.py": "sha256:keep",
            "edit.py": "sha256:edit-old",
            "deleted.py": "sha256:deleted",
        },
        db_accesses=[
            DbAccess(file="keep.py", line=1, function="f", op="read", table="t1"),
            DbAccess(file="edit.py", line=1, function="f", op="read", table="t2"),
            DbAccess(file="deleted.py", line=1, function="f", op="read", table="t3"),
        ],
        log_writes=[
            LogWrite(file="keep.py", line=2, function="f", fields=[LogField(name="id")]),
            LogWrite(file="deleted.py", line=2, function="f", fields=[LogField(name="id")]),
        ],
        log_formats=[
            LogFormat(file="keep.py", line=3, format="%(message)s"),
            LogFormat(file="edit.py", line=3, format="%(message)s"),
        ],
        config_reads=[
            ConfigRead(
                file="keep.py",
                line=4,
                name="A",
                variable="A",
                required=True,
            ),
            ConfigRead(file="deleted.py", line=4, name="B", variable="B", required=True),
        ],
        outbound_calls=[
            OutboundCall(
                file="keep.py",
                line=5,
                function="f",
                protocol="http",
                method="GET",
                base="",
                path="/",
            ),
            OutboundCall(
                file="edit.py",
                line=5,
                function="f",
                protocol="http",
                method="GET",
                base="",
                path="/",
            ),
        ],
        unresolved=[
            UnresolvedItem(file="keep.py", line=6, kind="db_access", reason="r1"),
            UnresolvedItem(file="deleted.py", line=6, kind="db_access", reason="r2"),
        ],
    )

    changed, unchanged = partition_files(current_files, previous)
    assert [rel for rel, _, _ in changed] == ["edit.py", "added.py"]
    assert unchanged == {"keep.py"}

    reused = reuse_cached_facts(previous, unchanged)
    assert [x.file for x in reused.db_accesses] == ["keep.py"]
    assert [x.file for x in reused.log_writes] == ["keep.py"]
    assert [x.file for x in reused.log_formats] == ["keep.py"]
    assert [x.file for x in reused.config_reads] == ["keep.py"]
    assert [x.file for x in reused.outbound_calls] == ["keep.py"]
    assert [x.file for x in reused.unresolved] == ["keep.py"]
    assert json.loads(previous.to_json())["files"]["deleted.py"] == "sha256:deleted"
