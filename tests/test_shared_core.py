from pathlib import Path

import pytest

from codefacts.analyzer import AnalyzerContext, FileEntry, FileFacts
from codefacts.languages.python.ast_utils import PY_LANGUAGE, clean_type_annotation
from codefacts.llm.snippets import (
    SnippetCutter,
    SnippetLanguageSpec,
    register_snippet_language,
    unregister_snippet_language,
)
from codefacts.pipeline import extract_repo
from codefacts.registry import SdkSpec, get_sdk_specs, register_sdk_spec, unregister_sdk_spec
from codefacts.scanner import collect_files, load_tables
from codefacts.sql_extract import extract_sql_facts
from codefacts.ts_utils import (
    TreeCache,
    camel_to_snake,
    ident_tokens,
    join_url_paths,
    split_url_base_path,
)


def test_extract_sql_facts_and_whitelist(tmp_path: Path) -> None:
    ctx = AnalyzerContext(root=tmp_path, tables=["public.orders", "public.users"])
    sql = (
        "WITH recent AS (SELECT id FROM public.orders) "
        "SELECT o.id FROM orders o JOIN users u ON o.user_id = u.id "
        "WHERE o.status = 'paid' AND u.id = $1"
    )
    accesses, unresolved = extract_sql_facts(
        sql, file="repo/q.go", line=42, function="loadOrders", ctx=ctx
    )
    assert not unresolved
    by_tbl = {a.table: a for a in accesses}
    assert set(by_tbl) == {"public.orders", "public.users"}
    assert by_tbl["public.orders"].op == "read"
    assert by_tbl["public.orders"].filter_columns == ["status"]
    assert by_tbl["public.orders"].join_columns == ["user_id"]
    assert by_tbl["public.orders"].conditions == ["status = 'paid'"]
    assert by_tbl["public.users"].filter_columns == ["id"]
    assert by_tbl["public.users"].join_columns == ["id"]

    _, missing_unres = extract_sql_facts(
        "SELECT * FROM unknown_tbl", file="repo/q.go", line=10, function="f", ctx=ctx
    )
    assert len(missing_unres) == 1
    assert "unknown_tbl" in missing_unres[0].reason

    _, bad_unres = extract_sql_facts(
        "SELECT FROM (((", file="repo/q.go", line=11, function="f", ctx=ctx
    )
    assert len(bad_unres) == 1
    assert bad_unres[0].reason == "Unparseable SQL expression"


def test_analyzer_context_register_table_schema(tmp_path: Path) -> None:
    ctx = AnalyzerContext(root=tmp_path)
    ctx.register_table_schema("", ["ignored"])
    ctx.register_table_schema("public.orders", ["status", "total"], pk_column="id")
    assert ctx.table_schemas == {"public.orders": {"id", "status", "total"}}


def test_sdk_spec_language_scoping() -> None:
    register_sdk_spec(
        SdkSpec(name="spring_ai", imports=("org.springframework.ai",), language="java")
    )
    try:
        assert "spring_ai" not in get_sdk_specs("python")
        assert "spring_ai" in get_sdk_specs("java")
        assert "spring_ai" in get_sdk_specs()
    finally:
        unregister_sdk_spec("spring_ai", language="java")
    assert "spring_ai" not in get_sdk_specs("java")


def test_snippet_custom_enclosing_name_fn(tmp_path: Path) -> None:
    (tmp_path / "demo.custom").write_text("def handle():\n    return 1\n", encoding="utf-8")
    register_snippet_language(
        (".custom",),
        SnippetLanguageSpec(
            language=PY_LANGUAGE,
            func_types=frozenset({"function_definition"}),
            class_types=frozenset(),
            import_types=frozenset(),
            enclosing_name_fn=lambda _node, _src: "Server.handle",
        ),
    )
    try:
        fn_name, snippet = SnippetCutter(tmp_path).cut("demo.custom", 2)
        assert fn_name == "Server.handle"
        assert "2:     return 1" in snippet
    finally:
        unregister_snippet_language((".custom",))


def test_ts_utils_text_url_and_tree_cache(tmp_path: Path) -> None:
    assert camel_to_snake("OrderItemID") == "order_item_id"
    assert ident_tokens("svc.OrderClient_v2") == {"svc", "order", "client", "orderclient", "v"}
    assert split_url_base_path("{API_URL}/v1/items?x=1", {"API_URL"}) == ("API_URL", "/v1/items")
    assert split_url_base_path("API_URL", {"API_URL"}) == ("API_URL", "")
    assert join_url_paths("https://example.com/api/", "/v1/users?a=1") == (
        "https://example.com/api/v1/users"
    )

    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_bytes(b"x = 1\n")
    f2.write_bytes(b"y = 2\n")
    cache = TreeCache(PY_LANGUAGE)
    parsed = cache.parse_all([("a.py", f1, "sha256:1")])
    assert set(parsed) == {"a.py"}
    src_a, _ = cache.get("a.py", f1)
    src_b, _ = cache.get("b.py", f2)
    assert src_a == b"x = 1\n"
    assert src_b == b"y = 2\n"


def test_pipeline_skips_unused_and_unchanged_analyzers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    calls: list[str] = []

    class _DummyPy:
        suffixes: frozenset[str] = frozenset({".py"})

        def index_repo(self, files: list[FileEntry], ctx: AnalyzerContext) -> None:
            calls.append(f"py:index:{len(files)}")

        def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
            calls.append(f"py:extract:{rel_path}")
            return FileFacts()

    class _DummyGo:
        suffixes: frozenset[str] = frozenset({".go"})

        def index_repo(self, files: list[FileEntry], ctx: AnalyzerContext) -> None:
            calls.append("go:index")

        def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
            calls.append("go:extract")
            return FileFacts()

    monkeypatch.setattr("codefacts.pipeline.get_analyzers", lambda: [_DummyPy(), _DummyGo()])
    report = extract_repo(tmp_path)
    assert calls == ["py:index:1", "py:extract:app.py"]

    prev = tmp_path / "prev.json"
    prev.write_text(report.to_json(), encoding="utf-8")
    calls.clear()
    extract_repo(tmp_path, previous_path=prev)
    assert calls == []


def test_scanner_skips_django_tests_py(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "views.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "app" / "tests.py").write_text("x = 2\n", encoding="utf-8")
    assert [rel for rel, _, _ in collect_files(tmp_path)] == ["app/views.py"]


def test_deep_string_concat_no_recursion_error(tmp_path: Path) -> None:
    deep_add = " + ".join(['"a"'] * 1200)
    (tmp_path / "deep.py").write_text(f"S = {deep_add}\n", encoding="utf-8")
    report = extract_repo(tmp_path)
    assert report.complete is True


def test_load_tables_utf8_bom(tmp_path: Path) -> None:
    tables_file = tmp_path / "tables.txt"
    tables_file.write_bytes(b"\xef\xbb\xbfpublic.orders\r\npublic.items\r\n")
    assert load_tables(tables_file) == ["public.orders", "public.items"]


def test_clean_type_annotation_unwrapping() -> None:
    assert clean_type_annotation("Union[None, Order]") == "Order"
    assert clean_type_annotation("Optional[list[Order]]") == "Order"
    assert clean_type_annotation("list[Order] | None") == "Order"
