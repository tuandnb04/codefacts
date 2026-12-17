"""Tests for CodeFactsReport.from_dict and incremental cache helpers."""

import json
from pathlib import Path

import pytest

from codefacts.cache import load_previous_cache, partition_files, reuse_cached_facts
from codefacts.cli import main
from codefacts.pipeline import extract_repo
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
        analyzer_version="codefacts 0.1.0 rules a1b2c3d4",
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


@pytest.mark.parametrize(
    "payload",
    ["{not valid json", "[]", '{"files": {}}', '{"analyzer_version": 123}'],
)
def test_load_previous_cache_corrupt_inputs(tmp_path: Path, payload: str) -> None:
    ver = "codefacts 0.1.0 rules a1b2c3d4"
    assert load_previous_cache(None, ver) is None
    assert load_previous_cache(tmp_path / "missing.json", ver) is None

    bad_file = tmp_path / "bad.json"
    bad_file.write_text(payload, encoding="utf-8")
    assert load_previous_cache(bad_file, ver) is None


def test_cache_invalidates_stale_or_incomplete(tmp_path: Path) -> None:
    ver = "codefacts 0.1.0 rules a1b2c3d4"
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

    bad_types = tmp_path / "bad_types.json"
    bad_types.write_text(
        json.dumps(
            {
                "analyzer_version": ver,
                "complete": True,
                "files": {},
                "db_accesses": [
                    {"file": "a.py", "line": "bad", "function": "f", "op": "read", "table": "t"}
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_previous_cache(bad_types, ver) is None


def test_partition_files_by_digest(tmp_path: Path) -> None:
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
        analyzer_version="codefacts 0.1.0 rules a1b2c3d4",
        files={
            "keep.py": "sha256:keep",
            "edit.py": "sha256:edit-old",
            "deleted.py": "sha256:deleted",
        },
    )
    changed, unchanged = partition_files(current_files, previous)
    assert [rel for rel, _, _ in changed] == ["edit.py", "added.py"]
    assert unchanged == {"keep.py"}


def test_reuse_cached_facts_filters_by_file() -> None:
    previous = CodeFactsReport(
        analyzer_version="codefacts 0.1.0 rules a1b2c3d4",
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

    reused = reuse_cached_facts(previous, {"keep.py"})
    assert [x.file for x in reused.db_accesses] == ["keep.py"]
    assert [x.file for x in reused.log_writes] == ["keep.py"]
    assert [x.file for x in reused.log_formats] == ["keep.py"]
    assert [x.file for x in reused.config_reads] == ["keep.py"]
    assert [x.file for x in reused.outbound_calls] == ["keep.py"]
    assert [x.file for x in reused.unresolved] == ["keep.py"]


def test_previous_skips_unchanged_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    models_py = repo / "models.py"
    service_py = repo / "service.py"

    models_py.write_text(
        "import os\n"
        "from django.db import models\n"
        "PAYMENTS_URL = os.getenv('PAYMENTS_URL', 'http://localhost:8080')\n"
        "class Order(models.Model):\n"
        "    class Meta:\n"
        "        db_table = 'orders'\n",
        encoding="utf-8",
    )
    service_py.write_text(
        "import logging\n"
        "import requests\n"
        "from models import Order, PAYMENTS_URL\n"
        "logger = logging.getLogger(__name__)\n"
        "def run(order_id: int) -> None:\n"
        "    Order.objects.filter(id=order_id)\n"
        "    logger.info('start', extra={'order_id': order_id})\n"
        "    requests.get(f'{PAYMENTS_URL}/v1/orders')\n",
        encoding="utf-8",
    )

    prev_out = tmp_path / "prev.json"
    assert main(["extract", str(repo), "--out", str(prev_out)]) == 0

    service_py.write_text(
        "import logging\n"
        "import requests\n"
        "from models import Order, PAYMENTS_URL\n"
        "logger = logging.getLogger(__name__)\n"
        "def run(order_id: int) -> None:\n"
        "    Order.objects.filter(id=order_id)\n"
        "    logger.info('updated', extra={'order_id': order_id})\n"
        "    requests.post(f'{PAYMENTS_URL}/v2/orders')\n",
        encoding="utf-8",
    )

    called: list[str] = []
    cached_report = extract_repo(repo, previous_path=prev_out, on_extract_file=called.append)
    assert called == ["service.py"]

    cached_out = tmp_path / "cached.json"
    assert main(["extract", str(repo), "--out", str(cached_out), "--previous", str(prev_out)]) == 0
    assert cached_out.read_text(encoding="utf-8") == cached_report.to_json()

    fresh_out = tmp_path / "fresh.json"
    assert main(["extract", str(repo), "--out", str(fresh_out)]) == 0
    assert cached_out.read_bytes() == fresh_out.read_bytes()


def test_previous_invalidates_on_tables_change(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "models.py").write_text(
        "from django.db import models\n"
        "class Order(models.Model):\n"
        "    class Meta:\n"
        "        db_table = 'orders'\n",
        encoding="utf-8",
    )
    (repo / "views.py").write_text(
        "from models import Order\ndef run() -> None:\n    Order.objects.all()\n",
        encoding="utf-8",
    )

    prev_out = tmp_path / "prev.json"
    assert main(["extract", str(repo), "--out", str(prev_out)]) == 0
    assert json.loads(prev_out.read_text(encoding="utf-8"))["db_accesses"][0]["table"] == (
        "public.orders"
    )

    tables_txt = tmp_path / "tables.txt"
    tables_txt.write_text("billing.orders\n", encoding="utf-8")
    updated_out = tmp_path / "updated.json"
    assert (
        main(
            [
                "extract",
                str(repo),
                "--tables",
                str(tables_txt),
                "--previous",
                str(prev_out),
                "--out",
                str(updated_out),
            ]
        )
        == 0
    )
    updated_data = json.loads(updated_out.read_text(encoding="utf-8"))
    assert updated_data["db_accesses"][0]["table"] == "billing.orders"
    assert " tables " in updated_data["analyzer_version"]
