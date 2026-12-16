"""Tests for db_accesses extraction (Django, SQLAlchemy, raw SQL)."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.analyzer import AnalyzerContext
from codefacts.cli import main
from codefacts.languages.python.indexing.models import RepoIndex


def test_django_orm_and_tables_whitelist(tmp_path: Path) -> None:
    app = tmp_path / "shop"
    app.mkdir()
    (app / "apps.py").write_text("name = 'shop'\n", encoding="utf-8")
    (app / "models.py").write_text(
        """from django.db import models

class CustomerEvent(models.Model):
    user = models.ForeignKey("User", on_delete=models.CASCADE)
    is_active = models.BooleanField(default=True)

class CustomCheckout(models.Model):
    token = models.UUIDField(primary_key=True)
    email = models.EmailField()
""",
        encoding="utf-8",
    )
    (app / "views.py").write_text(
        """from shop.models import CustomerEvent, CustomCheckout

def run(checkout: CustomCheckout, dyn_model) -> None:
    CustomerEvent.objects.using("replica").filter(user=1, is_active=True).update(is_active=False)
    CustomCheckout.objects.filter(pk__in=["a", "b"]).first()
    checkout.save()
    dyn_model.objects.filter(id=1)
""",
        encoding="utf-8",
    )
    tables_txt = tmp_path / "tables.txt"
    tables_txt.write_text(
        "public.shop_customerevent\npublic.shop_customcheckout\n", encoding="utf-8"
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out), "--tables", str(tables_txt)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))

    dbs = data["db_accesses"]
    assert {d["table"] for d in dbs} == {"public.shop_customerevent", "public.shop_customcheckout"}
    ce_update = [d for d in dbs if d["table"] == "public.shop_customerevent"][0]
    assert ce_update["op"] == "write"
    assert "user_id" in ce_update["filter_columns"]
    assert "is_active = True" in ce_update["conditions"]

    cc_read = [d for d in dbs if d["table"] == "public.shop_customcheckout" and d["op"] == "read"][
        0
    ]
    assert cc_read["filter_columns"] == ["token"]
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_django_in_bulk_and_m2m_through(tmp_path: Path) -> None:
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


def test_django_self_save_and_queryset_factory(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models
from django.db.models import QuerySet

class Order(models.Model):
    status = models.CharField(max_length=20)

    def mark_paid(self) -> None:
        self.save()
        self.refresh_from_db()

def active_orders() -> QuerySet[Order]:
    return Order.objects.filter(status="active")

def run() -> None:
    active_orders().first()
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    assert any(d["table"] == "public.app_order" and d["op"] == "write" for d in dbs)
    assert any(
        d["table"] == "public.app_order" and d["op"] == "read" and d["filter_columns"] == ["status"]
        for d in dbs
    )


def test_django_abstract_model_and_annotated_filter(tmp_path: Path) -> None:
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
    (app / "ops.py").write_text(
        """from audit_db.models import Alpha, Tag

def run(dyn_sql: str, alpha: Alpha, tag: Tag) -> None:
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

    assert any(d["table"] == "public.audit_db_alpha" and d["op"] == "write" for d in dbs)
    alpha_reads = [
        d for d in dbs if d["table"] == "public.audit_db_alpha" and "status" in d["filter_columns"]
    ]
    assert alpha_reads and "computed" not in alpha_reads[0]["filter_columns"]
    assert any(d["table"] == "public.audit_db_alpha_tags" and d["op"] == "write" for d in dbs)
    assert not any(d["table"] == "public.audit_db_tag" for d in dbs)
    assert not any(
        d["function"] == "SortableModel.delete" and d["table"] == "public.audit_db_beta"
        for d in dbs
    )
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_django_class_model_binding(tmp_path: Path) -> None:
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
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    assert any(
        d["table"] == "public.hidden_db_somemodel" and d["filter_columns"] == ["code"] for d in dbs
    )


def test_sqlalchemy_v1_schema_and_delete(tmp_path: Path) -> None:
    app = tmp_path / "svc"
    app.mkdir()
    (app / "models.py").write_text(
        """class Case(Base):
    __table_args__ = {"schema": "dispatch_organization_default"}
    id = Column(Integer, primary_key=True)
    status = Column(String)
""",
        encoding="utf-8",
    )
    (app / "service.py").write_text(
        """from sqlalchemy.orm import Session
from svc.models import Case

def delete_case(db_session: Session, case_id: int) -> None:
    db_session.query(Case).filter(Case.id == case_id, Case.status == "closed").delete()
    c = Case(id=2)
    db_session.add(c)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["outbound_calls"] == []
    assert data["unresolved"] == []
    assert len(data["db_accesses"]) == 2
    del_acc = [d for d in data["db_accesses"] if "id" in d["filter_columns"]][0]
    assert del_acc["table"] == "dispatch_organization_default.case"
    assert del_acc["op"] == "write"
    assert "status = 'closed'" in del_acc["conditions"]


def test_sqlalchemy_v1_join_filter(tmp_path: Path) -> None:
    (tmp_path / "sa.py").write_text(
        """from sqlalchemy.orm import Session

class Item(Base):
    __tablename__ = "item"
    id = Column(Integer, primary_key=True)
    name = Column(String)

class Tag(Base):
    __tablename__ = "tag"
    id = Column(Integer, primary_key=True)
    label = Column(String)

def find_item(db_session: Session) -> None:
    db_session.query(Item).join(Tag).filter(Item.id == 1, Tag.label == "x").first()
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    item_q = [d for d in dbs if d["table"] == "item"][0]
    assert item_q["filter_columns"] == ["id"]
    tag_q = [d for d in dbs if d["table"] == "tag"][0]
    assert tag_q["filter_columns"] == ["label"]


def test_sqlalchemy_v2_statements(tmp_path: Path) -> None:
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

def run_v2(session: Session, dyn_sql: str, unknown_cls) -> None:
    stmt = select(Order).join(Order.user).where(Order.status == "paid")
    session.scalars(stmt)
    stmt2 = select(Order)
    stmt2 = stmt2.where(Order.status == "active")
    session.execute(stmt2)
    session.execute(update(Order).where(Order.id == 1).values(status="done"))
    session.execute(delete(Order).where(Order.id == 2))
    session.execute(insert(User).values(email="a@b.com"))
    session.bulk_save_objects([User(email="x@y.com")])
    session.execute(dyn_sql)
    session.query(unknown_cls).all()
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
    sa_active = [
        d for d in dbs if d["table"] == "orders" and "status = 'active'" in d["conditions"]
    ]
    assert len(sa_active) == 1
    assert sa_active[0]["filter_columns"] == ["status"]
    assert any(
        d["table"] == "orders" and d["op"] == "write" and "id" in d["filter_columns"] for d in dbs
    )
    assert any(d["table"] == "users" and d["op"] == "write" for d in dbs)
    assert len([u for u in data["unresolved"] if u["kind"] == "db_access"]) >= 2


def test_sqlalchemy_session_context_manager(tmp_path: Path) -> None:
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


def test_sqlalchemy_core_table(tmp_path: Path) -> None:
    (tmp_path / "core_sa.py").write_text(
        """from sqlalchemy import Table, MetaData, Column, Integer, String, select
from sqlalchemy.orm import Session

metadata = MetaData()
audit_logs = Table(
    "audit_logs",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("action", String),
)

def run_core(session: Session) -> None:
    session.execute(select(audit_logs).where(audit_logs.c.action == "login"))
    session.execute(audit_logs.insert().values(action="logout"))
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    assert any(
        d["table"] == "audit_logs"
        and d["op"] == "read"
        and d["filter_columns"] == ["action"]
        and "action = 'login'" in d["conditions"]
        for d in dbs
    )
    assert any(d["table"] == "audit_logs" and d["op"] == "write" for d in dbs)


def test_raw_sql_joins_cte_and_builder(tmp_path: Path) -> None:
    (tmp_path / "ops.py").write_text(
        """import asyncpg

TBL = "accounts"

def build_query() -> str:
    q = "SELECT i.id FROM invoices i "
    q += "WHERE i.status = 'paid'"
    return q

async def run(cursor, conn, uid: int) -> None:
    cursor.execute(build_query())
    cursor.execute(
        "SELECT o.id FROM orders o JOIN users u ON o.user_id = u.id "
        "WHERE o.status = 'open' AND u.email = 'a@b.com'"
    )
    cursor.execute(f"SELECT id FROM {TBL} WHERE id = {uid}")
    cursor.execute(
        "WITH recent AS (SELECT id FROM accounts WHERE status = 'open') "
        "SELECT id FROM recent WHERE id = 1"
    )
    await conn.fetch("SELECT id FROM accounts WHERE status = $1", "open")
    with conn.cursor() as c:
        c.execute("SELECT id FROM users WHERE 'active' = status")
    conn.execute("SELECT u.id FROM users u JOIN audit_logs a USING (id)")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]

    assert all("__param__" not in c for d in dbs for c in d["conditions"])
    assert any(d["table"] == "invoices" and "status = 'paid'" in d["conditions"] for d in dbs)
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
    assert any(d["table"] == "accounts" and "status = 'open'" in d["conditions"] for d in dbs)
    assert any(d["table"] == "accounts" and d["filter_columns"] == ["status"] for d in dbs)
    assert any(d["table"] == "users" and d["conditions"] == ["status = 'active'"] for d in dbs)
    assert any(d["table"] == "users" and d["join_columns"] == ["id"] for d in dbs)
    assert any(d["table"] == "audit_logs" and d["join_columns"] == ["id"] for d in dbs)


def test_sqlalchemy_bulk_cyclic_assignment_does_not_recurse(tmp_path: Path) -> None:
    (tmp_path / "cyclic_sa.py").write_text(
        """from sqlalchemy.orm import Session

def save_cyclic(session: Session) -> None:
    a = b
    b = a
    session.bulk_save_objects(a)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["db_accesses"] == []


def test_resolve_table_prefers_public_and_rejects_ambiguous_multi_schema(tmp_path: Path) -> None:
    idx = RepoIndex()
    ctx_with_public = AnalyzerContext(root=tmp_path, tables=["audit.users", "public.users"])
    assert idx.resolve_table("audit.users", ctx_with_public) == "audit.users"
    assert idx.resolve_table("users", ctx_with_public) == "public.users"

    ctx_ambiguous = AnalyzerContext(root=tmp_path, tables=["tenant_a.users", "tenant_b.users"])
    assert idx.resolve_table("tenant_b.users", ctx_ambiguous) == "tenant_b.users"
    assert idx.resolve_table("users", ctx_ambiguous, strict_whitelist=True) is None
    assert idx.resolve_table("users", ctx_ambiguous, strict_whitelist=False) == "users"


def test_sa_comment_false_positive_schema_fk_and_sql_augments(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        """from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Session, relationship

class Base(DeclarativeBase):
    pass

class HelperOnly:
    '''Docstring mentioning __tablename__ and Column("x") is not a model.'''
    pass

class User(Base):
    __tablename__ = "users"
    __table_args__ = {"schema": "billing"}
    id = Column(Integer, primary_key=True)

class Order(Base):
    __tablename__ = "orders"
    __table_args__ = {"schema": "billing"}
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("billing.users.id"))
    user = relationship("User")

def run(session: Session, uid: int, cursor) -> None:
    session.query(Order).join(Order.user).all()
    q = "SELECT id FROM users "
    q += f"WHERE id = {uid} "
    q += "AND status = 'open'"
    cursor.execute(q)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    dbs = json.loads(out.read_text(encoding="utf-8"))["db_accesses"]
    assert not any("helper" in d["table"] for d in dbs)
    assert any(d["table"] == "billing.orders" and d["join_columns"] == ["user_id"] for d in dbs)
    assert any(
        d["table"] == "users" and d["conditions"] == ["status = 'open'"] for d in dbs
    )
