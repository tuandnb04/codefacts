"""Offline unit tests for M1 DB edge cases (Django, SQLAlchemy, raw SQL)."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.cli import main


def test_sqlalchemy_v2_and_multitable_sql(tmp_path: Path) -> None:
    app = tmp_path / "sa2"
    app.mkdir()
    (app / "models.py").write_text(
        """class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String)

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    status = Column(String)
    user = relationship("User")
""",
        encoding="utf-8",
    )
    (app / "repo.py").write_text(
        """from sqlalchemy import select, update, delete, insert
from sqlalchemy.orm import Session
from sa2.models import Order, User

def run_v2(session: Session, cursor) -> None:
    stmt = select(Order).join(Order.user).where(Order.status == "paid")
    session.scalars(stmt)
    session.execute(update(Order).where(Order.id == 1).values(status="done"))
    session.execute(delete(Order).where(Order.id == 2))
    session.execute(insert(User).values(email="a@b.com"))
    session.bulk_save_objects([User(email="x@y.com")])
    cursor.execute(
        "SELECT o.id FROM orders o JOIN users u ON o.user_id = u.id "
        "WHERE o.status = 'open' AND u.email = 'a@b.com'"
    )
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "orders" and d["op"] == "read" and "user_id" in d["join_columns"] for d in dbs
    )
    assert any(
        d["table"] == "orders" and d["op"] == "write" and "id" in d["filter_columns"] for d in dbs
    )
    assert any(d["table"] == "users" and d["op"] == "write" for d in dbs)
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


def test_django_in_bulk_dict_get_and_through_table(tmp_path: Path) -> None:
    app = tmp_path / "shop"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models

class GiftCard(models.Model):
    code = models.CharField(max_length=20)

class Order(models.Model):
    gift_cards = models.ManyToManyField(GiftCard)
""",
        encoding="utf-8",
    )
    (app / "views.py").write_text(
        """from shop.models import Order

def run(keys: list[int], order: dict) -> None:
    orders = Order.objects.in_bulk(keys)
    _ = orders.get(1)
    _ = list(orders.values())
    _ = order.get("notes")
    qs = Order.gift_cards.through.objects.all()
    qs.delete()
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    tables = [d["table"] for d in dbs]
    assert "public.shop_order" in tables
    assert "public.shop_order_gift_cards" in tables
    assert len([d for d in dbs if d["table"] == "public.shop_order"]) == 1


def test_sqlalchemy_session_context_manager_no_http_conflict(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        """from sqlalchemy.orm import Session, DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)

def load_user(engine, uid: int) -> None:
    with Session(engine) as s:
        u = s.get(User, uid)
        s.delete(u)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["outbound_calls"] == []
    assert data["unresolved"] == []
    assert {(d["op"], d["table"]) for d in data["db_accesses"]} == {
        ("read", "users"),
        ("write", "users"),
    }


def test_sql_builder_function_and_sa2_join_conditions(tmp_path: Path) -> None:
    (tmp_path / "models.py").write_text(
        """from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import ForeignKey, String

class Base(DeclarativeBase):
    pass

class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(200))

class Invoice(Base):
    __tablename__ = "invoices"
    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"))
    status: Mapped[str] = mapped_column(String(50))
    account: Mapped["Account"] = relationship("Account")
""",
        encoding="utf-8",
    )
    (tmp_path / "ops.py").write_text(
        """from sqlalchemy import select
from sqlalchemy.orm import Session
from models import Account, Invoice

def build_query() -> str:
    q = "SELECT i.id FROM invoices i "
    q += "WHERE i.status = 'paid'"
    return q

def run(db: Session, cur) -> None:
    sql = build_query()
    cur.execute(sql)
    stmt = select(Invoice).join(Invoice.account).where(
        Invoice.status == "open", Account.email == "x@y.com"
    )
    db.execute(stmt)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    assert any(
        d["table"] == "invoices" and "status = 'paid'" in d["conditions"] for d in dbs
    )
    assert any(
        d["table"] == "accounts"
        and "email" in d["filter_columns"]
        and "email = 'x@y.com'" in d["conditions"]
        for d in dbs
    )


def test_fstring_sql_multistep_sa2_and_django_edge_cases(tmp_path: Path) -> None:
    app = tmp_path / "audit_db"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models

class SortableModel(models.Model):
    sort_order = models.IntegerField(null=True)
    class Meta:
        abstract = True
    def get_ordering_queryset(self):
        raise NotImplementedError()
    def delete(self):
        qs = self.get_ordering_queryset()
        qs.filter(sort_order__gt=self.sort_order).update(sort_order=0)

class Tag(models.Model):
    name = models.CharField(max_length=20)

class Alpha(SortableModel):
    tags = models.ManyToManyField(Tag)
    status = models.CharField(max_length=20)
    def get_ordering_queryset(self):
        return Alpha.objects.all()

class Beta(SortableModel):
    def get_ordering_queryset(self):
        return Beta.objects.all()
""",
        encoding="utf-8",
    )
    (app / "sa_models.py").write_text(
        """from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str] = mapped_column()
""",
        encoding="utf-8",
    )
    (app / "ops.py").write_text(
        """import asyncpg
from sqlalchemy import select
from sqlalchemy.orm import Session
from audit_db.models import Alpha, Tag
from audit_db.sa_models import Account

TBL = "accounts"

async def run(
    session: Session, cursor, conn, uid: int, dyn_sql: str, unknown_cls, alpha: Alpha, tag: Tag
) -> None:
    cursor.execute(f"SELECT id FROM {TBL} WHERE id = {uid}")
    cursor.execute(
        "WITH recent AS (SELECT id FROM accounts WHERE status = 'open') "
        "SELECT id FROM recent WHERE id = 1"
    )
    stmt = select(Account)
    stmt = stmt.where(Account.status == "active")
    session.execute(stmt)
    session.execute(dyn_sql)
    session.query(unknown_cls).all()
    await conn.fetch("SELECT id FROM accounts WHERE status = $1", "open")

    Alpha(status="new").save()
    Alpha.objects.annotate(computed=1).filter(computed__isnull=True, status="ok").first()
    Alpha.objects.none()
    Alpha.objects.raw(dyn_sql)
    alpha.tags.add(tag)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    dbs = data["db_accesses"]

    # 1. No bogus '__param__' conditions from f-string SQL
    assert all("__param__" not in c for d in dbs for c in d["conditions"])
    # 2. CTE/subquery WHERE extracted & asyncpg fetch extracted
    assert any(d["table"] == "accounts" and "status = 'open'" in d["conditions"] for d in dbs)
    assert any(d["table"] == "accounts" and d["filter_columns"] == ["status"] for d in dbs)
    # 3. Multi-step SA2 emits one access with filter_columns & conditions
    sa_active = [
        d for d in dbs if d["table"] == "accounts" and "status = 'active'" in d["conditions"]
    ]
    assert len(sa_active) == 1
    assert sa_active[0]["filter_columns"] == ["status"]
    # 4. Direct Model(...).save()
    assert any(d["table"] == "public.audit_db_alpha" and d["op"] == "write" for d in dbs)
    # 5. Annotated alias does not leak into filter_columns
    alpha_reads = [
        d for d in dbs if d["table"] == "public.audit_db_alpha" and "status" in d["filter_columns"]
    ]
    assert alpha_reads and "computed" not in alpha_reads[0]["filter_columns"]
    # 6. M2M .add() writes to join table, not tag table
    assert any(d["table"] == "public.audit_db_alpha_tags" and d["op"] == "write" for d in dbs)
    assert not any(d["table"] == "public.audit_db_tag" for d in dbs)
    # 7. Abstract SortableModel.delete does not get hijacked by Beta
    assert not any(
        d["function"] == "SortableModel.delete" and d["table"] == "public.audit_db_beta"
        for d in dbs
    )
    # 8. Dynamic session.execute, session.query, Model.objects.raw recorded in unresolved
    unres_reasons = [u["reason"] for u in data["unresolved"] if u["kind"] == "db_access"]
    assert len(unres_reasons) >= 3


def test_sqlalchemy_core_table_cursor_context_and_join_using(tmp_path: Path) -> None:
    app = tmp_path / "hidden_db"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models

class SomeModel(models.Model):
    code = models.CharField(max_length=20)

class BaseLoader:
    model = None
    def load(self):
        return self.model.objects.filter(code="x").first()

class ChildLoader(BaseLoader):
    model = SomeModel
""",
        encoding="utf-8",
    )
    (app / "core_sa.py").write_text(
        """from sqlalchemy import Table, MetaData, Column, Integer, String, select
from sqlalchemy.orm import Session

metadata = MetaData()
audit_logs = Table(
    "audit_logs",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("action", String),
)

def run_core(session: Session, conn) -> None:
    with conn.cursor() as c:
        c.execute("SELECT id FROM users WHERE 'active' = status")
    conn.execute("SELECT u.id FROM users u JOIN audit_logs a USING (id)")
    session.execute(select(audit_logs).where(audit_logs.c.action == "login"))
    session.execute(audit_logs.insert().values(action="logout"))
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]

    # 1. self.model.objects resolved via class_model_bindings
    assert any(
        d["table"] == "public.hidden_db_somemodel" and d["filter_columns"] == ["code"] for d in dbs
    )
    # 2. with conn.cursor() as c: c.execute(...)
    assert any(d["table"] == "users" and d["conditions"] == ["status = 'active'"] for d in dbs)
    # 3. JOIN USING records join_columns on BOTH tables
    using_users = [d for d in dbs if d["line"] == 15 and d["table"] == "users"]
    using_audit = [d for d in dbs if d["line"] == 15 and d["table"] == "audit_logs"]
    assert using_users and using_users[0]["join_columns"] == ["id"]
    assert using_audit and using_audit[0]["join_columns"] == ["id"]
    # 4. SQLAlchemy Core Table(...) select + insert
    assert any(
        d["table"] == "audit_logs"
        and d["op"] == "read"
        and d["filter_columns"] == ["action"]
        and "action = 'login'" in d["conditions"]
        for d in dbs
    )
    assert any(d["table"] == "audit_logs" and d["op"] == "write" for d in dbs)
