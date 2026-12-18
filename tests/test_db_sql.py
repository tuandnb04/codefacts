from pathlib import Path

import pytest

from codefacts.analyzer import AnalyzerContext
from tests.conftest import ExtractFn


def test_raw_sql_builder_and_fstring(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """TBL = "accounts"

def build_query() -> str:
    q = "SELECT i.id FROM invoices i "
    q += "WHERE i.status = 'paid'"
    return q

def run(cursor, uid: int) -> None:
    cursor.execute(build_query())
    cursor.execute(f"SELECT id FROM {TBL} WHERE id = {uid}")
"""
        }
    )
    dbs = data["db_accesses"]
    assert all("__param__" not in c for d in dbs for c in d["conditions"])
    assert any(d["table"] == "invoices" and "status = 'paid'" in d["conditions"] for d in dbs)
    assert any(d["table"] == "accounts" and d["filter_columns"] == ["id"] for d in dbs)


def test_raw_sql_joins_and_using(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor, conn) -> None:
    cursor.execute(
        "SELECT o.id FROM orders o JOIN users u ON o.user_id = u.id "
        "WHERE o.status = 'open' AND u.email = 'a@b.com'"
    )
    conn.execute("SELECT u.id FROM users u JOIN audit_logs a USING (id)")
"""
        }
    )
    dbs = data["db_accesses"]
    sql_orders = [
        d
        for d in dbs
        if d["table"] == "orders"
        and "status" in d["filter_columns"]
        and "status = 'open'" in d["conditions"]
    ]
    sql_users = [d for d in dbs if d["table"] == "users" and "email" in d["filter_columns"]]
    assert sql_orders and "email" not in sql_orders[0]["filter_columns"]
    assert sql_users and "status" not in sql_users[0]["filter_columns"]
    assert any(d["table"] == "users" and d["join_columns"] == ["id"] for d in dbs)
    assert any(d["table"] == "audit_logs" and d["join_columns"] == ["id"] for d in dbs)


def test_raw_sql_cte_and_reversed_eq(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """import asyncpg

async def run(cursor, conn) -> None:
    cursor.execute(
        "WITH recent AS (SELECT id FROM accounts WHERE status = 'open') "
        "SELECT id FROM recent WHERE id = 1"
    )
    await conn.fetch("SELECT id FROM accounts WHERE status = $1", "open")
    with conn.cursor() as c:
        c.execute("SELECT id FROM users WHERE 'active' = status")
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "accounts" and "status = 'open'" in d["conditions"] for d in dbs)
    assert any(d["table"] == "accounts" and d["filter_columns"] == ["status"] for d in dbs)
    assert any(d["table"] == "users" and d["conditions"] == ["status = 'active'"] for d in dbs)


@pytest.mark.parametrize(
    ("tables", "raw_table", "strict_whitelist", "expected"),
    [
        (["audit.users", "public.users"], "audit.users", True, "audit.users"),
        (["audit.users", "public.users"], "AUDIT.users", True, "audit.users"),
        (["audit.users", "public.users"], "other.users", True, None),
        (["audit.users", "public.users"], "other.users", False, "other.users"),
        (["audit.users", "public.users"], "users", True, "public.users"),
        (["tenant_a.users", "tenant_b.users"], "tenant_b.users", True, "tenant_b.users"),
        (["tenant_a.users", "tenant_b.users"], "users", True, None),
        (["tenant_a.users", "tenant_b.users"], "users", False, "users"),
    ],
)
def test_resolve_table_multi_schema(
    tmp_path: Path,
    tables: list[str],
    raw_table: str,
    strict_whitelist: bool,
    expected: str | None,
) -> None:
    ctx = AnalyzerContext(root=tmp_path, tables=tables)
    assert ctx.resolve_table(raw_table, strict_whitelist=strict_whitelist) == expected


def test_raw_sql_augmented_assignment(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """def run(cursor, uid: int) -> None:
    q = "SELECT id FROM users "
    q += f"WHERE id = {uid} "
    q += "AND status = 'open'"
    cursor.execute(q)
"""
        }
    )
    assert any(
        d["table"] == "users" and d["conditions"] == ["status = 'open'"]
        for d in data["db_accesses"]
    )


@pytest.mark.parametrize("receiver", ["security", "currency", "current_user"])
def test_raw_sql_ignores_non_db_receivers(extract: ExtractFn, receiver: str) -> None:
    data = extract(
        {
            "non_sql.py": (
                f"def check({receiver}) -> None:\n"
                f'    {receiver}.execute("SELECT 1 FROM fake")\n'
                f'    {receiver}.fetch("SELECT 1 FROM fake2")\n'
            )
        }
    )
    assert data["db_accesses"] == []

    assert data["unresolved"] == []


@pytest.mark.parametrize("pkg", ["langchain_google_alloydb_pg", "langchain_postgres"])
def test_vectorstore_static_and_config_table(extract: ExtractFn, pkg: str) -> None:
    data = extract(
        {
            "vec.py": f"""import os
from {pkg} import AlloyDBVectorStore

DYN_TBL = os.environ["VEC_TBL"]

def search(engine, query: str) -> None:
    static_vs = AlloyDBVectorStore.create_sync(engine=engine, table_name="product_embeddings")
    static_vs.similarity_search(query)
    dyn_vs = AlloyDBVectorStore.create_sync(engine=engine, table_name=DYN_TBL)
    dyn_vs.similarity_search(query)
"""
        }
    )
    assert any(
        d["file"] == "vec.py" and d["table"] == "product_embeddings" and d["op"] == "read"
        for d in data["db_accesses"]
    )
    assert any(
        u["file"] == "vec.py" and "configuration variable" in u["reason"]
        for u in data["unresolved"]
    )


def test_nested_class_attr_session_param(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa_shadow.py": """from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class Widget(Base):
    __tablename__ = "widget"
    id = Column(Integer, primary_key=True)
    name = Column(String)

def run(session: Session) -> None:
    class LocalShadow:
        session = {}
    session.query(Widget).filter(Widget.name == "x").all()
"""
        }
    )
    assert any(
        d["table"] == "widget" and d["filter_columns"] == ["name"] for d in data["db_accesses"]
    )


def test_raw_sql_subquery_where_scope(extract: ExtractFn) -> None:
    data = extract(
        {
            "raw_subq.py": """def load_orders(cursor) -> None:
    cursor.execute(
        "SELECT o.id FROM orders o WHERE o.status = 'open' "
        "AND o.user_id IN (SELECT id FROM users WHERE active = true)"
    )
"""
        }
    )
    by_table = {d["table"]: d for d in data["db_accesses"]}
    assert "status" in by_table["orders"]["filter_columns"]
    assert "active" in by_table["users"]["filter_columns"]


def test_raw_sql_boolean_condition_normalized(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor) -> None:
    cursor.execute("SELECT id FROM users WHERE active = TRUE AND deleted = FALSE")
"""
        }
    )
    assert data["db_accesses"][0]["conditions"] == ["active = true", "deleted = false"]


def test_sql_insert_select_and_negated_where(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor) -> None:
    cursor.execute("INSERT INTO archive SELECT * FROM orders WHERE status = 'old'")
    cursor.execute("SELECT id FROM users WHERE NOT status = 'deleted'")
"""
        }
    )
    by_tbl = {(d["table"], d["op"]): d for d in data["db_accesses"]}
    assert ("archive", "write") in by_tbl
    assert ("orders", "read") in by_tbl
    assert by_tbl[("orders", "read")]["conditions"] == ["status = 'old'"]
    assert by_tbl[("users", "read")]["filter_columns"] == ["status"]
    assert by_tbl[("users", "read")]["conditions"] == []


def test_raw_sql_subquery_does_not_leak_columns(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor) -> None:
    cursor.execute(
        "SELECT * FROM orders WHERE user_id IN (SELECT id FROM users WHERE active = true)"
    )
    cursor.execute(
        "SELECT * FROM invoices WHERE EXISTS ("
        "SELECT 1 FROM payments WHERE payments.invoice_id = invoices.id AND paid = true)"
    )
"""
        },
        tables=["public.orders", "public.users", "public.invoices", "public.payments"],
    )
    by_tbl = {d["table"]: d for d in data["db_accesses"]}
    assert by_tbl["public.orders"]["filter_columns"] == ["user_id"]
    assert by_tbl["public.orders"]["conditions"] == []
    assert by_tbl["public.users"]["filter_columns"] == ["active"]
    assert by_tbl["public.invoices"]["filter_columns"] == ["id"]
    assert by_tbl["public.invoices"]["conditions"] == []
    assert by_tbl["public.payments"]["conditions"] == ["paid = true"]


def test_sql_cte_delete_uppercase_table(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor) -> None:
    cursor.execute(
        "WITH moved AS (DELETE FROM ORDERS WHERE status = 'old' RETURNING *) "
        "INSERT INTO archive SELECT * FROM moved"
    )
"""
        },
        tables=["public.orders", "public.archive"],
    )
    writes = {(d["line"], d["table"], d["op"]) for d in data["db_accesses"]}
    assert (2, "public.orders", "write") in writes
    assert (2, "public.archive", "write") in writes


def test_sql_dynamic_table_fstring_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor, tbl: str, oid: int) -> None:
    cursor.execute(f"SELECT * FROM {tbl} WHERE id = {oid}")
"""
        },
        tables=["public.orders"],
    )
    assert not any(d["table"] == "__param__" for d in data["db_accesses"])
    assert any(
        u["line"] == 2 and "dynamic table" in u["reason"].lower() for u in data["unresolved"]
    )


def test_sql_format_percent_and_concat_queries(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor, oid: int) -> None:
    cursor.execute("SELECT * FROM orders WHERE id = {}".format(oid))
    cursor.execute("SELECT * FROM orders WHERE id = %s" % oid)
    cursor.execute("SELECT * FROM orders " + f"WHERE status = 'open' AND id = {oid}")
"""
        },
        tables=["public.orders"],
    )
    assert any(d["line"] == 2 and d["table"] == "public.orders" for d in data["db_accesses"])
    assert any(d["line"] == 3 and d["table"] == "public.orders" for d in data["db_accesses"])
    assert any(
        d["line"] == 4 and d["table"] == "public.orders" and "status = 'open'" in d["conditions"]
        for d in data["db_accesses"]
    )


def test_raw_sql_chained_cursor_and_script(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import sqlite3

def run(conn: sqlite3.Connection) -> None:
    conn.cursor().execute("SELECT * FROM orders WHERE id = 1")
    cur = conn.cursor()
    cur.execute("SELECT * FROM items WHERE sku = 'a'").fetchall()
    cur.executescript("SELECT * FROM a WHERE x = 1; SELECT * FROM b WHERE y = 2;")
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "orders" and d["filter_columns"] == ["id"] for d in dbs)
    assert any(d["table"] == "items" and d["filter_columns"] == ["sku"] for d in dbs)
    assert any(d["table"] == "a" and d["op"] == "read" for d in dbs)
    assert any(d["table"] == "b" and d["op"] == "read" for d in dbs)


def test_raw_sql_scoped_subquery_aliases(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import sqlite3

def run(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM orders t WHERE t.status = 'open' "
        "AND t.id IN (SELECT t.order_id FROM items t WHERE t.sku = 'X')"
    )
"""
        }
    )
    assert any(
        d["table"] == "orders" and d["op"] == "read" and d["conditions"] == ["status = 'open'"]
        for d in data["db_accesses"]
    )


def test_raw_sql_kwarg_query(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import sqlite3

def run(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(query="SELECT * FROM orders WHERE id = 1")
"""
        }
    )
    assert any(
        d["table"] == "orders" and d["filter_columns"] == ["id"] for d in data["db_accesses"]
    )


def test_sql_ctas_and_cte_computed_column_filter(extract: ExtractFn) -> None:
    data = extract(
        {
            "queries.py": """import sqlite3

def run(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("CREATE TABLE report AS SELECT * FROM orders WHERE status = 'new'")
    cur.execute(
        "WITH summary AS (SELECT user_id, count(*) AS cnt FROM orders GROUP BY user_id) "
        "SELECT * FROM summary WHERE cnt > 5"
    )
"""
        }
    )
    ctas = [d for d in data["db_accesses"] if d["line"] == 5]
    assert {(d["table"], d["op"]) for d in ctas} == {("report", "write"), ("orders", "read")}
    cte = [d for d in data["db_accesses"] if d["line"] == 6]
    assert cte[0]["filter_columns"] == []


def test_multistatement_sql_deduplicates_columns(extract: ExtractFn) -> None:
    data = extract(
        {
            "db.py": """import sqlite3

def run(conn: sqlite3.Connection) -> None:
    conn.execute("SELECT * FROM orders WHERE id = 1; SELECT * FROM orders WHERE id = 2;")
""",
        }
    )
    accesses = data["db_accesses"]
    assert len(accesses) == 1
    assert accesses[0]["filter_columns"] == ["id"]
    assert accesses[0]["conditions"] == ["id = 1", "id = 2"]
