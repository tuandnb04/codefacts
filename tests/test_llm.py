"""Offline tests for LLM prompts, resolver, --llm CLI, and score_stability."""

import json
from pathlib import Path

import pytest

from codefacts.analyzer import AnalyzerContext
from codefacts.cli import main
from codefacts.llm import LlmStats, load_complete_fn_hook, load_llm_blob, resolve_with_llm
from codefacts.llm.snippets import SnippetCutter
from codefacts.pipeline import _load_rules_blob, extract_repo
from codefacts.schema import (
    CodeFactsReport,
    DbAccess,
    LogField,
    LogWrite,
    OutboundCall,
    UnresolvedItem,
)
from codefacts.scorer import score_stability


def fake_cli_hook(system: str, user: str) -> str:
    if "dynamic" in user.lower():
        return '[{"op": "read", "table": "public.orders", "filter_columns": ["id"]}]'
    return "[]"


def test_load_llm_blob_normalized() -> None:
    blob = load_llm_blob()
    assert b"\r\n" not in blob
    assert b"prompts.py\x00" in blob
    assert b"resolver.py\x00" in blob
    assert blob == load_llm_blob()


def test_rules_blob_excludes_prompts() -> None:
    blob = _load_rules_blob()
    assert b"llm/prompts.py\x00" not in blob
    assert b"llm/resolver.py\x00" not in blob
    assert b"cache.py\x00" not in blob


@pytest.mark.parametrize("spec", ["not_a_valid_spec", "tests.test_llm:__name__"])
def test_load_complete_fn_hook_invalid(spec: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        load_complete_fn_hook(spec)


def test_load_complete_fn_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODEFACTS_LLM_HOOK", raising=False)
    assert load_complete_fn_hook() is None

    fn = load_complete_fn_hook("tests.test_llm:fake_cli_hook")
    assert fn is not None
    assert fn("sys", "usr") == "[]"


def test_snippet_cutter_caps_long_function(tmp_path: Path) -> None:
    body_lines = "\n".join(f"    x_{i} = {i}" for i in range(160))
    (tmp_path / "big.py").write_text(
        f"import os\nfrom pathlib import Path\n\ndef big_fn():\n{body_lines}\n    return x_100\n",
        encoding="utf-8",
    )
    cutter = SnippetCutter(tmp_path)
    fn_name, snippet = cutter.cut("big.py", 105)
    assert fn_name == "big_fn"
    assert "import os" in snippet
    assert "105:" in snippet
    assert len(snippet.splitlines()) <= 125


def test_resolve_db_filters_hallucinations(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        "def load_orders(sql):\n    return db.execute(sql)\n", encoding="utf-8"
    )
    ctx = AnalyzerContext(
        root=tmp_path,
        tables=["public.orders"],
        table_schemas={"public.orders": {"id", "status"}},
    )
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"svc.py": "sha256:1"},
        db_accesses=[
            DbAccess(
                file="svc.py",
                line=2,
                function="load_orders",
                op="read",
                table="public.orders",
                found_by="rule",
            )
        ],
        unresolved=[
            UnresolvedItem(file="svc.py", line=2, kind="db_access", reason="dynamic sql"),
            UnresolvedItem(file="svc.py", line=10, kind="outbound_call", reason="dynamic url"),
        ],
    )

    def fake_llm(system: str, user: str) -> str:
        return (
            "```json\n"
            "["
            '{"op": "read", "table": "public.orders", "filter_columns": ["id"]},'
            '{"op": "write", "table": "public.orders", "filter_columns": ["status", "fake_col"]},'
            '{"op": "read", "table": "public.hallucinated", "filter_columns": ["id"]}'
            "]\n"
            "```"
        )

    stats = resolve_with_llm(report, ctx, fake_llm)
    assert isinstance(stats, LlmStats)
    assert stats.prompts_sent == 1
    assert stats.resolved_db == 1
    assert len(report.db_accesses) == 2
    llm_write = [d for d in report.db_accesses if d.found_by == "llm"][0]
    assert llm_write.table == "public.orders"
    assert llm_write.filter_columns == ["status"]
    assert [u.kind for u in report.unresolved] == ["outbound_call"]


def test_resolve_log_write_and_enrich_lineage(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        "def run(order, dyn):\n"
        "    logger.info('a', extra=dyn)\n"
        "    logger.info('b', extra={'id': order.id, 'k': 1})\n",
        encoding="utf-8",
    )
    ctx = AnalyzerContext(
        root=tmp_path,
        table_schemas={"public.orders": {"id", "status"}},
    )
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"svc.py": "sha256:1", "other.py": "sha256:2"},
        log_writes=[
            LogWrite(
                file="svc.py",
                line=3,
                function="run",
                fields=[
                    LogField(name="id", from_="public.orders.id"),
                    LogField(name="k", from_=""),
                ],
                found_by="rule",
            )
        ],
        outbound_calls=[
            OutboundCall(
                file="other.py",
                line=1,
                function="f",
                protocol="http",
                method="GET",
                base="",
                path="/",
            )
        ],
        unresolved=[
            UnresolvedItem(file="svc.py", line=2, kind="log_write", reason="dynamic extra"),
            UnresolvedItem(file="other.py", line=9, kind="log_write", reason="unchanged"),
        ],
    )

    def fake_llm(system: str, user: str) -> str:
        if "dynamic extra" in user:
            return (
                '[{"name": "status", "from": "public.orders.status"}, '
                '{"name": "bad", "from": "public.nope.col"}]'
            )
        return (
            '[{"name": "id", "from": "public.orders.status"}, '
            '{"name": "k", "from": "public.orders.status"}]'
        )

    stats = resolve_with_llm(report, ctx, fake_llm, changed_files={"svc.py"})
    assert stats.prompts_sent == 2
    assert stats.resolved_logs == 1
    assert stats.enriched_log_fields == 1
    existing_lw = [lw for lw in report.log_writes if lw.line == 3][0]
    assert existing_lw.found_by == "rule"
    assert existing_lw.fields == [
        LogField(name="id", from_="public.orders.id"),
        LogField(name="k", from_="public.orders.status"),
    ]
    assert [u.file for u in report.unresolved] == ["other.py"]


def test_malformed_json_and_token_budget(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    ctx = AnalyzerContext(root=tmp_path)
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"a.py": "sha256:1"},
        unresolved=[
            UnresolvedItem(file="a.py", line=1, kind="db_access", reason="r1"),
            UnresolvedItem(file="a.py", line=2, kind="db_access", reason="r2"),
        ],
    )
    stats_bad = resolve_with_llm(report, ctx, lambda s, u: "not json at all")
    assert stats_bad.prompts_sent == 2
    assert len(report.unresolved) == 2

    stats_budget = resolve_with_llm(report, ctx, lambda s, u: "[]", token_budget=1)
    assert stats_budget.budget_exceeded is True
    assert stats_budget.prompts_sent == 0


def test_extract_repo_with_llm_and_prompt_version(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "models.py").write_text(
        "from django.db import models\n"
        "class Order(models.Model):\n"
        "    status = models.CharField(max_length=20)\n"
        "    class Meta:\n"
        "        db_table = 'orders'\n",
        encoding="utf-8",
    )
    (repo / "svc.py").write_text(
        "import logging\n"
        "from django.db import connection\n"
        "logger = logging.getLogger(__name__)\n"
        "def run(sql: str, dyn: dict) -> None:\n"
        "    with connection.cursor() as cur:\n"
        "        cur.execute(sql)\n"
        "    logger.info('evt', extra=dyn)\n",
        encoding="utf-8",
    )

    def fake_llm(system: str, user: str) -> str:
        if "database access" in user:
            return '[{"op": "read", "table": "public.orders", "filter_columns": ["status"]}]'
        if "log fields" in user:
            return '[{"name": "status", "from": "public.orders.status"}]'
        return "[]"

    no_llm = extract_repo(repo)
    assert " prompt " not in no_llm.analyzer_version
    assert len(no_llm.unresolved) == 2

    with_llm = extract_repo(repo, llm_complete=fake_llm)
    assert " prompt " in with_llm.analyzer_version
    assert with_llm.unresolved == []
    assert any(d.found_by == "llm" and d.table == "public.orders" for d in with_llm.db_accesses)
    assert any(lw.found_by == "llm" for lw in with_llm.log_writes)


def test_llm_previous_skips_unchanged(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "models.py").write_text(
        "from django.db import models\n"
        "class Order(models.Model):\n"
        "    class Meta:\n"
        "        db_table = 'orders'\n",
        encoding="utf-8",
    )
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text(
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def f1(d: dict) -> None:\n"
        "    logger.info('a', extra=d)\n",
        encoding="utf-8",
    )
    b_py.write_text(
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def f2(d: dict) -> None:\n"
        "    logger.info('b', extra=d)\n",
        encoding="utf-8",
    )

    calls: list[str] = []

    def spy_llm(system: str, user: str) -> str:
        calls.append(user)
        return '[{"name": "order_id", "from": "public.orders.id"}]'

    first = extract_repo(repo, llm_complete=spy_llm)
    assert len(calls) == 2
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(first.to_json(), encoding="utf-8")

    b_py.write_text(
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def f2(d: dict) -> None:\n"
        "    logger.info('b2', extra=d)\n",
        encoding="utf-8",
    )
    calls.clear()
    second = extract_repo(repo, previous_path=prev_path, llm_complete=spy_llm)
    assert len(calls) == 1
    assert "b.py" in calls[0]
    assert {lw.file for lw in second.log_writes} == {"a.py", "b.py"}


def test_cli_llm_hook_missing_and_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "from django.db import connection\n"
        "def f(sql: str) -> None:\n"
        "    with connection.cursor() as cur:\n"
        "        cur.execute(sql)\n",
        encoding="utf-8",
    )
    tables_txt = tmp_path / "tables.txt"
    tables_txt.write_text("public.orders\n", encoding="utf-8")
    out = tmp_path / "facts.json"

    monkeypatch.delenv("CODEFACTS_LLM_HOOK", raising=False)
    assert main(["extract", str(repo), "--out", str(out), "--llm"]) == 2
    assert "CODEFACTS_LLM_HOOK" in capsys.readouterr().err

    monkeypatch.setenv("CODEFACTS_LLM_HOOK", "tests.test_llm:fake_cli_hook")
    assert (
        main(["extract", str(repo), "--tables", str(tables_txt), "--out", str(out), "--llm"]) == 0
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    assert " prompt " in data["analyzer_version"]
    assert data["db_accesses"][0]["found_by"] == "llm"


def test_llm_error_marks_report_incomplete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "svc.py").write_text(
        "from django.db import connection\n"
        "def run(sql: str) -> None:\n"
        "    with connection.cursor() as cur:\n"
        "        cur.execute(sql)\n",
        encoding="utf-8",
    )

    def failing_llm(system: str, user: str) -> str:
        raise RuntimeError("provider timeout")

    report = extract_repo(repo, llm_complete=failing_llm)
    assert report.complete is False
    assert len(report.unresolved) == 1


def test_score_stability_levels() -> None:
    def make_report(cols: list[str]) -> CodeFactsReport:
        return CodeFactsReport(
            analyzer_version="v1",
            db_accesses=[
                DbAccess(
                    file="a.py",
                    line=1,
                    function="f",
                    op="read",
                    table="public.orders",
                    filter_columns=cols[:18],
                )
            ],
            log_writes=[
                LogWrite(
                    file="a.py",
                    line=2,
                    function="f",
                    fields=[LogField(name=c, from_=f"public.orders.{c}") for c in cols[18:]],
                )
            ],
        )

    assert score_stability(CodeFactsReport("v1"), CodeFactsReport("v1")) == 1.0

    cols20 = [f"c{i}" for i in range(20)]
    r1 = make_report(cols20)
    assert score_stability(r1, make_report(cols20)) == 1.0
    assert score_stability(r1, make_report(cols20[:19])) == pytest.approx(0.95)
    assert score_stability(r1, make_report(cols20[:18])) == pytest.approx(0.90)


def test_resolve_db_ignores_malformed_fields(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        "def load_orders(sql):\n    return db.execute(sql)\n", encoding="utf-8"
    )
    ctx = AnalyzerContext(root=tmp_path, tables=["public.orders"])
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"svc.py": "sha256:1"},
        unresolved=[UnresolvedItem(file="svc.py", line=2, kind="db_access", reason="dynamic sql")],
    )

    def null_fields_llm(system: str, user: str) -> str:
        return json.dumps(
            [
                {
                    "op": "read",
                    "table": " public.orders ",
                    "filter_columns": None,
                    "join_columns": "id",
                    "conditions": [None, "", " status = 'open' "],
                }
            ]
        )

    stats = resolve_with_llm(report, ctx, null_fields_llm)
    assert stats.resolved_db == 1
    assert report.unresolved == []
    assert len(report.db_accesses) == 1
    assert report.db_accesses[0].table == "public.orders"
    assert report.db_accesses[0].filter_columns == []
    assert report.db_accesses[0].join_columns == []
    assert report.db_accesses[0].conditions == ["status = 'open'"]


def test_llm_non_string_response_incomplete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "svc.py").write_text(
        "from django.db import connection\n"
        "def run(sql: str) -> None:\n"
        "    with connection.cursor() as cur:\n"
        "        cur.execute(sql)\n",
        encoding="utf-8",
    )

    def none_llm(system: str, user: str) -> str:
        return None  # type: ignore[return-value]

    report = extract_repo(repo, llm_complete=none_llm)
    assert report.complete is False
    assert len(report.unresolved) == 1


def test_snippet_cutter_window_near_eof(tmp_path: Path) -> None:
    body_lines = "\n".join(f"    x_{i} = {i}" for i in range(160))
    (tmp_path / "big.py").write_text(
        f"import os\n\ndef big_fn():\n{body_lines}\n    return x_159\n",
        encoding="utf-8",
    )
    cutter = SnippetCutter(tmp_path)
    fn_name, snippet = cutter.cut("big.py", 164)
    assert fn_name == "big_fn"
    assert "164:" in snippet
    # Keep the full remaining budget (119 body + 1 import) instead of halving the window.
    assert "46:" in snippet
    assert len(snippet.splitlines()) <= 122


def test_llm_schema_prioritizes_same_file_tables(tmp_path: Path) -> None:
    (tmp_path / "handler.py").write_text(
        "def run(qs, val):\n    return qs.filter(email=val)\n",
        encoding="utf-8",
    )
    extra_tables = [f"aaa_extra_{i:02d}" for i in range(50)]
    table_schemas: dict[str, set[str]] = {t: {"id", "email", "status"} for t in extra_tables}
    table_schemas["invoices"] = {"id", "email", "total_cents"}

    ctx = AnalyzerContext(
        root=tmp_path,
        tables=[*extra_tables, "invoices"],
        table_schemas=table_schemas,
    )
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"handler.py": "sha256"},
        db_accesses=[
            DbAccess(
                file="handler.py",
                line=1,
                function="run",
                op="read",
                table="invoices",
                filter_columns=["id"],
            )
        ],
        unresolved=[
            UnresolvedItem(
                file="handler.py",
                line=2,
                kind="db_access",
                reason="unknown queryset",
            )
        ],
    )
    prompts: list[str] = []

    def fake_complete(system: str, user: str) -> str:
        prompts.append(user)
        return "[]"

    resolve_with_llm(report, ctx, fake_complete)
    assert prompts
    assert "invoices" in prompts[0]
    assert "aaa_extra_00" not in prompts[0]


def test_llm_rejects_invalid_identifiers(tmp_path: Path) -> None:
    (tmp_path / "handler.py").write_text(
        "def run(qs, val):\n    return qs.filter(email=val)\n",
        encoding="utf-8",
    )
    ctx = AnalyzerContext(
        root=tmp_path,
        tables=["invoices"],
        table_schemas={"invoices": {"id", "email", "total_cents"}},
    )
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"handler.py": "sha256"},
        log_writes=[
            LogWrite(
                file="handler.py",
                line=1,
                function="run",
                fields=[LogField(name="email"), LogField(name="bad_from")],
            )
        ],
        unresolved=[
            UnresolvedItem(
                file="handler.py",
                line=2,
                kind="db_access",
                reason="unknown queryset",
            )
        ],
    )

    def fake_complete(system: str, user: str) -> str:
        if "Infer table.column lineage" in user:
            return json.dumps(
                [
                    {"name": "email", "from": "invoices.email"},
                    {"name": "bad_from", "from": "invoices.bad col!"},
                ]
            )
        return json.dumps(
            [
                {
                    "op": "read",
                    "table": "invoices",
                    "filter_columns": ["email", "id", "bad col; DROP"],
                    "join_columns": ["id", "bad join()"],
                    "conditions": ["email = 'a@b.c'", "ghost_col = 1"],
                }
            ]
        )

    stats = resolve_with_llm(report, ctx, fake_complete)
    assert stats.resolved_db == 1
    assert stats.enriched_log_fields == 1

    resolved_rows = [d for d in report.db_accesses if d.file == "handler.py" and d.line == 2]
    assert len(resolved_rows) == 1
    row = resolved_rows[0]
    assert row.filter_columns == ["email", "id"]
    assert row.join_columns == ["id"]
    assert row.conditions == ["email = 'a@b.c'"]

    enriched_fields = {f.name: f.from_ for f in report.log_writes[0].fields}
    assert enriched_fields["email"] == "invoices.email"
    assert enriched_fields["bad_from"] == ""


def test_llm_bare_table_prefers_public_schema(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        "def run(sql):\n    return db.execute(sql)\n", encoding="utf-8"
    )
    ctx = AnalyzerContext(
        root=tmp_path,
        tables=["audit.orders", "public.orders"],
        table_schemas={"audit.orders": {"id"}, "public.orders": {"id"}},
    )
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"svc.py": "sha256:1"},
        unresolved=[UnresolvedItem(file="svc.py", line=2, kind="db_access", reason="dyn")],
    )
    stats = resolve_with_llm(report, ctx, lambda _s, _u: '[{"op": "read", "table": "orders"}]')
    assert stats.resolved_db == 1
    assert report.db_accesses[0].table == "public.orders"


def test_resolve_with_llm_rejects_malformed_conditions_and_merges_log_lineage(
    tmp_path: Path,
) -> None:
    (tmp_path / "svc.py").write_text("def run(x):\n    pass\n", encoding="utf-8")
    ctx = AnalyzerContext(root=tmp_path, tables=["public.orders"])
    ctx.register_table_schema("public.orders", {"status"})
    report = CodeFactsReport(
        analyzer_version="v1",
        files={"svc.py": "sha256:1"},
        log_writes=[
            LogWrite(
                file="svc.py",
                line=1,
                function="run",
                fields=[LogField(name="s", from_="")],
            )
        ],
        unresolved=[UnresolvedItem(file="svc.py", line=2, kind="db_access", reason="dyn")],
    )

    def fake_complete(system: str, user: str) -> str:
        if "Infer table.column lineage" in user:
            return json.dumps([{"name": "s", "from": ""}, {"name": "s", "from": "orders.status"}])
        return json.dumps(
            [
                {
                    "op": "read",
                    "table": "public.orders",
                    "conditions": [
                        "not a condition",
                        "status =",
                        "status == 'open'",
                        "status = 'open'",
                    ],
                }
            ]
        )

    stats = resolve_with_llm(report, ctx, fake_complete)
    assert stats.resolved_db == 1
    assert stats.enriched_log_fields == 1
    assert report.db_accesses[0].conditions == ["status = 'open'"]
    assert report.log_writes[0].fields == [LogField(name="s", from_="public.orders.status")]
