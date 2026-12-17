"""Tests for db_accesses extraction (Django, SQLAlchemy, raw SQL, vector stores)."""

from pathlib import Path

import pytest

from codefacts.analyzer import AnalyzerContext
from tests.conftest import ExtractFn


def test_django_orm_whitelist(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/apps.py": "name = 'shop'\n",
            "shop/models.py": """from django.db import models

class AccountEvent(models.Model):
    user = models.ForeignKey("User", on_delete=models.CASCADE)
    is_active = models.BooleanField(default=True)

class CartSession(models.Model):
    token = models.UUIDField(primary_key=True)
    email = models.EmailField()
""",
            "shop/views.py": """from shop.models import AccountEvent, CartSession

def run(checkout: CartSession, dyn_model) -> None:
    AccountEvent.objects.using("replica").filter(user=1, is_active=True).update(is_active=False)
    CartSession.objects.filter(pk__in=["a", "b"]).first()
    checkout.save()
    dyn_model.objects.filter(id=1)
""",
        },
        tables=["public.shop_accountevent", "public.shop_cartsession"],
    )

    dbs = data["db_accesses"]
    assert {d["table"] for d in dbs} == {"public.shop_accountevent", "public.shop_cartsession"}
    ae_update = [d for d in dbs if d["table"] == "public.shop_accountevent"][0]
    assert ae_update["op"] == "write"
    assert "user_id" in ae_update["filter_columns"]
    assert "is_active = true" in ae_update["conditions"]

    cs_read = [d for d in dbs if d["table"] == "public.shop_cartsession" and d["op"] == "read"][0]
    assert cs_read["filter_columns"] == ["token"]
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_django_in_bulk_dict_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)
""",
            "shop/views.py": """from shop.models import Order

def run(keys: list[int], order: dict) -> None:
    orders = Order.objects.in_bulk(keys)
    _ = orders.get(1)
    _ = list(orders.values())
    _ = order.get("notes")
""",
        }
    )
    dbs = [d for d in data["db_accesses"] if d["table"] == "public.shop_order"]
    assert len(dbs) == 1
    assert dbs[0]["op"] == "read"


def test_django_m2m_through_delete(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class Coupon(models.Model):
    code = models.CharField(max_length=20)

class Order(models.Model):
    coupons = models.ManyToManyField(Coupon)
""",
            "shop/views.py": """from shop.models import Order

def run() -> None:
    qs = Order.coupons.through.objects.all()
    qs.delete()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.shop_order_coupons" and d["op"] == "write" for d in dbs)


def test_django_instance_save_and_refresh(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)

    def mark_paid(self) -> None:
        self.save()
        self.refresh_from_db()
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.app_order" and d["op"] == "write" for d in dbs)
    assert any(d["table"] == "public.app_order" and d["op"] == "read" for d in dbs)


def test_django_queryset_factory_function(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models
from django.db.models import QuerySet

class Order(models.Model):
    status = models.CharField(max_length=20)

def active_orders() -> QuerySet[Order]:
    return Order.objects.filter(status="active")

def run() -> None:
    active_orders().first()
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "public.app_order" and d["op"] == "read" and d["filter_columns"] == ["status"]
        for d in dbs
    )


_ABSTRACT_HIERARCHY = """from django.db import models

class OrderedModel(models.Model):
    sort_order = models.IntegerField(null=True)
    class Meta:
        abstract = True
    def get_base_queryset(self):
        raise NotImplementedError()
    def delete(self):
        qs = self.get_base_queryset()
        qs.filter(sort_order__gt=self.sort_order).update(sort_order=0)

class Tag(models.Model):
    name = models.CharField(max_length=20)

class Alpha(OrderedModel):
    tags = models.ManyToManyField(Tag)
    status = models.CharField(max_length=20)
    def get_base_queryset(self):
        return Alpha.objects.all()

class Beta(OrderedModel):
    def get_base_queryset(self):
        return Beta.objects.all()
"""


def test_django_abstract_model_not_emitted(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha

def run(alpha: Alpha) -> None:
    Alpha(status="new").save()
    Alpha.objects.none()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.inventory_alpha" and d["op"] == "write" for d in dbs)
    assert not any(
        d["function"] == "OrderedModel.delete" and d["table"] == "public.inventory_beta"
        for d in dbs
    )


def test_django_annotated_alias_excluded_from_filters(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha

def run() -> None:
    Alpha.objects.annotate(computed=1).filter(computed__isnull=True, status="ok").first()
""",
        }
    )
    alpha_reads = [
        d
        for d in data["db_accesses"]
        if d["table"] == "public.inventory_alpha" and "status" in d["filter_columns"]
    ]
    assert alpha_reads and "computed" not in alpha_reads[0]["filter_columns"]


def test_django_m2m_add_writes_join_table(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha, Tag

def run(alpha: Alpha, tag: Tag) -> None:
    alpha.tags.add(tag)
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "public.inventory_alpha_tags" and d["op"] == "write" for d in dbs)
    assert not any(d["table"] == "public.inventory_tag" for d in dbs)


def test_django_dynamic_raw_sql_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "inventory/models.py": _ABSTRACT_HIERARCHY,
            "inventory/ops.py": """from inventory.models import Alpha

def run(dyn_sql: str) -> None:
    Alpha.objects.raw(dyn_sql)
""",
        }
    )
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_django_class_model_binding(extract: ExtractFn) -> None:
    data = extract(
        {
            "loaders/models.py": """from django.db import models

class SomeModel(models.Model):
    code = models.CharField(max_length=20)

class BaseLoader:
    model = None
    def load(self):
        return self.model.objects.filter(code="x").first()

class ChildLoader(BaseLoader):
    model = SomeModel
"""
        }
    )
    assert any(
        d["table"] == "public.loaders_somemodel" and d["filter_columns"] == ["code"]
        for d in data["db_accesses"]
    )


def test_sqlalchemy_v1_schema_delete(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/models.py": """class Case(Base):
    __table_args__ = {"schema": "tenant_default"}
    id = Column(Integer, primary_key=True)
    status = Column(String)
""",
            "svc/service.py": """from sqlalchemy.orm import Session
from svc.models import Case

def delete_case(db_session: Session, case_id: int) -> None:
    db_session.query(Case).filter(Case.id == case_id, Case.status == "closed").delete()
    c = Case(id=2)
    db_session.add(c)
""",
        }
    )
    assert data["outbound_calls"] == []
    assert data["unresolved"] == []
    assert len(data["db_accesses"]) == 2
    del_acc = [d for d in data["db_accesses"] if "id" in d["filter_columns"]][0]
    assert del_acc["table"] == "tenant_default.case"
    assert del_acc["op"] == "write"
    assert "status = 'closed'" in del_acc["conditions"]


def test_sqlalchemy_v1_join_filter(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa.py": """from sqlalchemy.orm import Session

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
"""
        }
    )
    dbs = data["db_accesses"]
    item_q = [d for d in dbs if d["table"] == "item"][0]
    assert item_q["filter_columns"] == ["id"]
    tag_q = [d for d in dbs if d["table"] == "tag"][0]
    assert tag_q["filter_columns"] == ["label"]


_SA2_MODELS = """class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String)

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    status = Column(String)
    user = relationship("User")
"""


def test_sqlalchemy_v2_select_join_and_reassignment(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa2/models.py": _SA2_MODELS,
            "sa2/repo.py": """from sqlalchemy import select
from sqlalchemy.orm import Session
from sa2.models import Order

def run_v2(session: Session) -> None:
    stmt = select(Order).join(Order.user).where(Order.status == "paid")
    session.scalars(stmt)
    stmt2 = select(Order)
    stmt2 = stmt2.where(Order.status == "active")
    session.execute(stmt2)
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "orders" and d["op"] == "read" and "user_id" in d["join_columns"] for d in dbs
    )
    sa_active = [
        d for d in dbs if d["table"] == "orders" and "status = 'active'" in d["conditions"]
    ]
    assert len(sa_active) == 1
    assert sa_active[0]["filter_columns"] == ["status"]


def test_sqlalchemy_v2_writes_and_bulk(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa2/models.py": _SA2_MODELS,
            "sa2/repo.py": """from sqlalchemy import update, delete, insert
from sqlalchemy.orm import Session
from sa2.models import Order, User

def run_v2(session: Session) -> None:
    session.execute(update(Order).where(Order.id == 1).values(status="done"))
    session.execute(delete(Order).where(Order.id == 2))
    session.execute(insert(User).values(email="a@b.com"))
    session.bulk_save_objects([User(email="x@y.com")])
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "orders" and d["op"] == "write" and "id" in d["filter_columns"] for d in dbs
    )
    assert any(d["table"] == "users" and d["op"] == "write" for d in dbs)


def test_sqlalchemy_dynamic_sql_and_unknown_model_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa2/repo.py": """from sqlalchemy.orm import Session

def run_v2(session: Session, dyn_sql: str, unknown_cls) -> None:
    session.execute(dyn_sql)
    session.query(unknown_cls).all()
""",
        }
    )
    assert len([u for u in data["unresolved"] if u["kind"] == "db_access"]) >= 2


def test_sqlalchemy_session_context_manager(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """from sqlalchemy.orm import Session, DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)

def load_user(engine, uid: int) -> None:
    with Session(engine) as s:
        u = s.get(User, uid)
        s.delete(u)
"""
        }
    )
    assert data["outbound_calls"] == []
    assert data["unresolved"] == []
    assert {(d["op"], d["table"]) for d in data["db_accesses"]} == {
        ("read", "users"),
        ("write", "users"),
    }


def test_sqlalchemy_core_table(extract: ExtractFn) -> None:
    data = extract(
        {
            "core_sa.py": """from sqlalchemy import Table, MetaData, Column, Integer, String, select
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
"""
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "audit_logs"
        and d["op"] == "read"
        and d["filter_columns"] == ["action"]
        and "action = 'login'" in d["conditions"]
        for d in dbs
    )
    assert any(d["table"] == "audit_logs" and d["op"] == "write" for d in dbs)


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


def test_raw_sql_cte_postgres_params_and_reversed_eq(extract: ExtractFn) -> None:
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


def test_sqlalchemy_cyclic_bulk_assignment(extract: ExtractFn) -> None:
    data = extract(
        {
            "cyclic_sa.py": """from sqlalchemy.orm import Session

def save_cyclic(session: Session) -> None:
    a = b
    b = a
    session.bulk_save_objects(a)
"""
        }
    )
    assert data["db_accesses"] == []



@pytest.mark.parametrize(
    ("tables", "raw_table", "strict_whitelist", "expected"),
    [
        (["audit.users", "public.users"], "audit.users", True, "audit.users"),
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


def test_sqlalchemy_ignores_docstring_markers(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """from sqlalchemy.orm import Session

class HelperOnly:
    '''Docstring mentioning __tablename__ and Column("x") is not a model.'''
    pass

def run(session: Session) -> None:
    session.query(HelperOnly).all()
"""
        }
    )
    assert data["db_accesses"] == []

    assert len([u for u in data["unresolved"] if u["kind"] == "db_access"]) == 1


def test_sqlalchemy_schema_qualified_fk_join(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """from sqlalchemy import Column, ForeignKey, Integer
from sqlalchemy.orm import DeclarativeBase, Session, relationship

class Base(DeclarativeBase):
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

def run(session: Session) -> None:
    session.query(Order).join(Order.user).all()
"""
        }
    )
    assert any(
        d["table"] == "billing.orders" and d["join_columns"] == ["user_id"]
        for d in data["db_accesses"]
    )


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


def test_django_same_name_models_isolated(extract: ExtractFn) -> None:
    data = extract(
        {
            "app_a/__init__.py": "",
            "app_b/__init__.py": "",
            "app_a/models.py": """from django.db import models

class Order(models.Model):
    a_only = models.CharField(max_length=32)
    class Meta:
        db_table = 'a_orders'
""",
            "app_b/models.py": """from django.db import models

class Order(models.Model):
    b_only = models.CharField(max_length=32)
    class Meta:
        db_table = 'b_orders'
""",
            "app_a/views.py": """from app_a.models import Order

def list_a():
    return list(Order.objects.filter(a_only='x'))

def dict_false_positive():
    order_map = {}
    order_map.update({'k': 'v'})
""",
            "app_b/views.py": """from app_b.models import Order

def list_b():
    return list(Order.objects.filter(b_only='y'))
""",
        }
    )
    dbs = data["db_accesses"]
    assert [d["table"] for d in dbs if d["file"].endswith("app_a/views.py")] == ["public.a_orders"]
    assert [d["table"] for d in dbs if d["file"].endswith("app_b/views.py")] == ["public.b_orders"]
    assert not any(d["op"] == "write" and d["file"].endswith("app_a/views.py") for d in dbs)


def test_non_sqlalchemy_sessions_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "non_sa.py": """import requests

def fetch(db):
    session = requests.Session()
    session.get('https://example.com/items')
    db.get('cache_key')
    other_session = object()
    other_session.query('x')
"""
        }
    )
    assert data["db_accesses"] == []

    assert not any(u["kind"] == "db_access" for u in data["unresolved"])


def test_sqlalchemy_session_local_annotation(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa_models.py": """from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Item(Base):
    __tablename__ = 'items'
    id = Column(Integer, primary_key=True)
    sku = Column(String)
""",
            "sa_service.py": """from myapp.db import SessionLocal
from sa_models import Item

def get_item(db_session: SessionLocal, item_id: int):
    return (db_session.query(Item).filter(Item.id == item_id).one_or_none())

def remove_item(db_session: SessionLocal, item: Item):
    db_session.delete(item)
""",
        }
    )
    sa_rows = [d for d in data["db_accesses"] if d["file"].endswith("sa_service.py")]
    assert any(
        d["table"] in ("items", "public.items")
        and d["op"] == "read"
        and "id" in d["filter_columns"]
        for d in sa_rows
    )
    assert any(d["table"] in ("items", "public.items") and d["op"] == "write" for d in sa_rows)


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


def test_django_unknown_model_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "empty_dj.py": """from django.db import models

def fetch_unknown():
    return GhostModel.objects.filter(id=1).first()
"""
        }
    )
    assert data["db_accesses"] == []

    assert any(u["file"] == "empty_dj.py" and u["kind"] == "db_access" for u in data["unresolved"])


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


def test_sqlalchemy_custom_base_and_tenant_schema(extract: ExtractFn) -> None:
    files_with_default = {
        "sa_custom.py": """from sqlalchemy import Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session

# schema_translate_map={None: "comment_only_ignored"}
AppModelBase = declarative_base()

def make_tenant_engine(engine, params: dict):
    slug = params.get("tenant", "acme")
    return engine.execution_options(schema_translate_map={None: f"tenant_{slug}"})

class Widget(AppModelBase):
    __tablename__ = "widget"
    id = Column(Integer, primary_key=True)
    name = Column(String)

def run(session: Session) -> None:
    session.query(Widget).filter(Widget.name == "x").all()
"""
    }
    data = extract(files_with_default)
    assert any(
        d["file"] == "sa_custom.py" and d["table"] == "tenant_acme.widget"
        for d in data["db_accesses"]
    )
    assert not any("comment_only_ignored" in d["table"] for d in data["db_accesses"])

    files_no_default = {
        "sa_custom.py": files_with_default["sa_custom.py"].replace(
            'slug = params.get("tenant", "acme")', 'slug = params["tenant"]'
        )
    }
    no_wl = extract(files_no_default)
    assert any(d["table"] == "widget" for d in no_wl["db_accesses"])
    assert not any("tenant_default" in d["table"] for d in no_wl["db_accesses"])

    with_wl = extract(files_no_default, tables=["tenant_prod.widget"])
    assert any(d["table"] == "tenant_prod.widget" for d in with_wl["db_accesses"])


def test_nested_class_attr_does_not_shadow_session_param(extract: ExtractFn) -> None:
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


def test_django_negated_exclude_and_q_omit_conditions(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)
""",
            "shop/views.py": """from django.db.models import Q
from shop.models import Order

def run() -> None:
    Order.objects.exclude(status="cancelled").all()
    Order.objects.filter(~Q(status="deleted")).all()
""",
        }
    )
    dbs = data["db_accesses"]
    assert len(dbs) == 2
    for row in dbs:
        assert row["filter_columns"] == ["status"]
        assert row["conditions"] == []


def test_django_root_level_model_table_name(extract: ExtractFn) -> None:
    data = extract(
        {
            "models.py": """from django.db import models

class RootOrder(models.Model):
    status = models.CharField(max_length=20)

def run() -> None:
    RootOrder.objects.filter(status="open").first()
"""
        }
    )
    assert [d["table"] for d in data["db_accesses"]] == ["public.rootorder"]


def test_sqlalchemy_multimodel_query(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa_multi.py": """from sqlalchemy import Column, Integer, String, select
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)

def run(session: Session) -> None:
    session.query(Order, User).filter(Order.status == "open", User.id == 1).all()
    session.execute(select(Order, User).where(Order.id == 2, User.id == 3))
"""
        }
    )
    dbs = data["db_accesses"]
    q_orders = [d for d in dbs if d["table"] == "orders" and "status" in d["filter_columns"]]
    q_users = [d for d in dbs if d["table"] == "users" and d["filter_columns"] == ["id"]]
    assert q_orders and "status = 'open'" in q_orders[0]["conditions"]
    assert len(q_users) == 2


def test_sqlalchemy_reversed_literal_comparison(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa_rev.py": """from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)

def run(session: Session) -> None:
    session.query(Order).filter("open" == Order.status).all()
"""
        }
    )
    assert data["db_accesses"][0]["filter_columns"] == ["status"]
    assert data["db_accesses"][0]["conditions"] == ["status = 'open'"]


def test_sqlalchemy_func_count_query(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa_count.py": """from sqlalchemy import Column, Integer, func
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)

def run(session: Session) -> None:
    _ = session.query(func.count(Order)).scalar()
"""
        }
    )
    assert len(data["db_accesses"]) == 1
    assert data["db_accesses"][0]["table"] == "orders"
    assert data["db_accesses"][0]["op"] == "read"


def test_sqlalchemy_v2_multi_var_chain(extract: ExtractFn) -> None:
    data = extract(
        {
            "sa_chain.py": """from sqlalchemy import Column, Integer, String, select
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)

def run(session: Session) -> None:
    stmt1 = select(Order).where(Order.status == "open")
    stmt2 = stmt1.where(Order.id == 1)
    session.execute(stmt2)
"""
        }
    )
    assert len(data["db_accesses"]) == 1
    assert data["db_accesses"][0]["filter_columns"] == ["id", "status"]


def test_django_non_write_method_prefix(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)

    def create_context(self) -> dict:
        return {"v": self.status}
""",
            "app/views.py": """from app.models import Order

def run() -> None:
    Order.objects.create_context()
""",
        }
    )
    assert not any(d["op"] == "write" for d in data["db_accesses"])


def test_django_decorated_write_method(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models, transaction

class Order(models.Model):
    status = models.CharField(max_length=20)
    metadata = models.JSONField(default=dict)

    @transaction.atomic
    def mark_paid(self) -> None:
        self.save()

    def store_metadata(self) -> None:
        self.metadata.update({"k": "v"})
""",
            "app/views.py": """from app.models import Order

def run(order: Order) -> None:
    order.mark_paid()
    order.store_metadata()
""",
        }
    )
    view_writes = [
        d
        for d in data["db_accesses"]
        if d["file"] == "app/views.py" and d["table"] == "public.app_order" and d["op"] == "write"
    ]
    assert len(view_writes) == 1
    assert view_writes[0]["line"] == 4


def test_django_manager_and_custom_pk(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class SecretManagerField(models.CharField):
    pass

class User(models.Model):
    email = models.EmailField()

class Profile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, primary_key=True)
    secret_ref = SecretManagerField(max_length=64)

class CustomItem(models.Model):
    code = models.CharField(max_length=32, primary_key=True, db_column="custom_pk")
""",
            "app/views.py": """from app.models import CustomItem, Profile

def run() -> None:
    Profile.objects.filter(pk=1).first()
    CustomItem.objects.filter(pk="x").first()
""",
        }
    )
    by_tbl = {d["table"]: d for d in data["db_accesses"] if d["file"] == "app/views.py"}
    assert by_tbl["public.app_profile"]["filter_columns"] == ["user_id"]
    assert by_tbl["public.app_customitem"]["filter_columns"] == ["custom_pk"]


def test_raw_sql_boolean_condition_normalized(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor) -> None:
    cursor.execute("SELECT id FROM users WHERE active = TRUE AND deleted = FALSE")
"""
        }
    )
    assert data["db_accesses"][0]["conditions"] == ["active = true", "deleted = false"]


def test_django_meta_model_bindings(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Alpha(models.Model):
    name = models.CharField(max_length=20)

class Beta(models.Model):
    name = models.CharField(max_length=20)
""",
            "app/types.py": """from app.models import Alpha, Beta

class AlphaType:
    class Meta:
        model = Alpha

class BetaType:
    class Meta:
        model = Beta
""",
        }
    )
    assert data["db_accesses"] == []



def test_django_fk_instance_methods_and_multihop_joins(extract: ExtractFn) -> None:
    data = extract(
        {
            "shop/models.py": """from django.db import models

class User(models.Model):
    email = models.EmailField()

class Product(models.Model):
    owner = models.ForeignKey(User, on_delete=models.CASCADE)

class Variant(models.Model):
    product = models.ForeignKey(Product, on_delete=models.CASCADE)
    def is_shipping_required(self) -> bool:
        return True

class Line(models.Model):
    variant = models.ForeignKey(Variant, on_delete=models.CASCADE)
    def check(self) -> None:
        self.variant.is_shipping_required()
        self.variant.save()
""",
            "shop/views.py": """from shop.models import Line

def run() -> None:
    Line.objects.filter(variant__product__owner__email="a@b.com").first()
""",
        }
    )
    dbs = data["db_accesses"]
    assert not any(
        d["function"] == "Line.check" and d["table"] == "public.shop_variant" and d["op"] == "read"
        for d in dbs
    )
    assert any(
        d["function"] == "Line.check" and d["table"] == "public.shop_variant" and d["op"] == "write"
        for d in dbs
    )
    by_tbl = {d["table"]: d for d in dbs if d["file"] == "shop/views.py"}
    assert by_tbl["public.shop_product"]["join_columns"] == ["id", "owner_id"]
    assert by_tbl["public.shop_user"]["join_columns"] == ["id"]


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


def test_non_sa_db_session_ignored_and_mro_mixins(extract: ExtractFn) -> None:
    no_sa = extract({"plain.py": "def f(db_session):\n    return db_session.query('x')\n"})
    assert no_sa["db_accesses"] == []
    assert no_sa["unresolved"] == []

    with_sa = extract(
        {
            "sa.py": """from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class TimestampMixin:
    created_at = Column(String)

class AuditMixin(TimestampMixin):
    updated_by = Column(String)

class Item(AuditMixin, Base):
    __tablename__ = "items"
    id = Column(Integer, primary_key=True)
"""
        }
    )
    assert with_sa["db_accesses"] == []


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


def test_django_non_orm_cache_delete_not_guessed(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Cache(models.Model):
    key = models.CharField(max_length=50)
""",
            "other/util.py": """def clear_it(cache) -> None:
    cache.delete("k")
""",
        }
    )
    assert data["db_accesses"] == []


def test_sql_cte_delete_uppercase_dynamic_table_and_format(extract: ExtractFn) -> None:
    data = extract(
        {
            "ops.py": """def run(cursor, tbl: str, oid: int) -> None:
    cursor.execute(
        "WITH moved AS (DELETE FROM ORDERS WHERE status = 'old' RETURNING *) "
        "INSERT INTO archive SELECT * FROM moved"
    )
    cursor.execute(f"SELECT * FROM {tbl} WHERE id = {oid}")
    cursor.execute("SELECT * FROM orders WHERE id = {}".format(oid))
    cursor.execute("SELECT * FROM orders WHERE id = %s" % oid)
    cursor.execute("SELECT * FROM orders " + f"WHERE status = 'open' AND id = {oid}")
"""
        },
        tables=["public.orders", "public.archive"],
    )
    writes = {(d["line"], d["table"], d["op"]) for d in data["db_accesses"]}
    assert (2, "public.orders", "write") in writes
    assert (2, "public.archive", "write") in writes
    assert not any(d["table"] == "__param__" for d in data["db_accesses"])
    assert any(
        u["line"] == 6 and "dynamic table" in u["reason"].lower() for u in data["unresolved"]
    )
    assert any(d["line"] == 7 and d["table"] == "public.orders" for d in data["db_accesses"])
    assert any(d["line"] == 8 and d["table"] == "public.orders" for d in data["db_accesses"])
    assert any(
        d["line"] == 9
        and d["table"] == "public.orders"
        and "status = 'open'" in d["conditions"]
        for d in data["db_accesses"]
    )


def test_django_chained_lookups_jsonfield_and_super_queryset(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class OrderQuerySet(models.QuerySet["Order"]):
    def active(self):
        return super().get_queryset().filter(status="open")

class Order(models.Model):
    status = models.CharField(max_length=20)
    created_at = models.DateTimeField()
    metadata = models.JSONField()
    objects = OrderQuerySet.as_manager()
""",
            "app/views.py": """from app.models import Order

def f() -> None:
    Order.objects.filter(created_at__date__gte="2025-01-01", metadata__source="web").all()
""",
        }
    )
    assert any(
        d["file"] == "app/models.py"
        and d["function"] == "OrderQuerySet.active"
        and d["table"] == "public.app_order"
        and d["filter_columns"] == ["status"]
        for d in data["db_accesses"]
    )
    view_reads = [d for d in data["db_accesses"] if d["file"] == "app/views.py"]
    assert len(view_reads) == 1
    assert sorted(view_reads[0]["filter_columns"]) == ["created_at", "metadata"]
    assert view_reads[0]["conditions"] == []


def test_sqlalchemy_mapped_base_skipped_qualified_and_negated(
    extract: ExtractFn, tmp_path: Path
) -> None:
    from codefacts.languages.python import PythonAnalyzer
    from codefacts.languages.python.ast_utils import clean_type_annotation

    assert clean_type_annotation("Union[None, Order]") == "Order"
    assert clean_type_annotation("Optional[list[Order]]") == "Order"
    assert clean_type_annotation("list[Order] | None") == "Order"

    m = tmp_path / "models.py"
    m.write_text(
        """from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
class Base(DeclarativeBase):
    pass
class Order(Base):
    __tablename__ = "orders"
    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str]
""",
        encoding="utf-8",
    )
    ctx = AnalyzerContext(root=tmp_path)
    PythonAnalyzer().index_repo([("models.py", m, "sha256:1")], ctx)
    assert "base" not in ctx.table_schemas
    assert ctx.table_schemas["orders"] == {"id", "status"}

    data = extract(
        {
            "models.py": m.read_text(encoding="utf-8"),
            "svc.py": """from sqlalchemy import select, func, not_
from sqlalchemy.orm import Session
import models

def run(db: Session) -> None:
    db.query(models.Order).filter(models.Order.status == "open").all()
    db.query(models.Order).filter(~(models.Order.status == "cancelled")).all()
    db.query(models.Order).filter(not_(models.Order.status == "deleted")).all()
    db.execute(select(func.count(models.Order.id)).where(models.Order.status == "paid"))
""",
        }
    )
    by_line = {d["line"]: d for d in data["db_accesses"]}
    assert by_line[6]["filter_columns"] == ["status"]
    assert by_line[6]["conditions"] == ["status = 'open'"]
    assert by_line[7]["filter_columns"] == ["status"]
    assert by_line[7]["conditions"] == []
    assert by_line[8]["filter_columns"] == ["status"]
    assert by_line[8]["conditions"] == []
    assert by_line[9]["table"] == "orders"
    assert by_line[9]["conditions"] == ["status = 'paid'"]


def test_sa_inherited_base_kwargs_aliases_and_django_rawsql_extra(
    extract: ExtractFn, tmp_path: Path
) -> None:
    m = tmp_path / "models.py"
    m.write_text(
        """from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    id: Mapped[int] = mapped_column(primary_key=True)

class Order(Base):
    __tablename__ = "orders"
    real_pk = Column("real_pk", Integer, primary_key=True)
    status: Mapped[str]
""",
        encoding="utf-8",
    )
    from codefacts.analyzer import AnalyzerContext
    from codefacts.languages.python import PythonAnalyzer

    ctx = AnalyzerContext(root=tmp_path)
    PythonAnalyzer().index_repo([("models.py", m, "sha256:1")], ctx)
    assert "base" not in ctx.table_schemas
    assert ctx.table_schemas["orders"] == {"id", "real_pk", "status"}

    data = extract(
        {
            "models.py": m.read_text(encoding="utf-8"),
            "app/models.py": """from django.db import models

class Item(models.Model):
    name = models.CharField(max_length=50)
""",
            "svc.py": """import sqlite3
from django.db.models.expressions import RawSQL
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, aliased
from models import Order
from app.models import Item

def run(db: Session, conn: sqlite3.Connection) -> None:
    O = aliased(Order)
    db.execute(statement=select(O).where(O.status == "open"))
    db.execute(pg_insert(Order).values(status="new"))
    cur = conn.cursor()
    cur.execute(query="SELECT * FROM orders WHERE id = 1")
    Item.objects.extra(where=["1=1"]).all()
    Item.objects.annotate(v=RawSQL("SELECT 1", [])).all()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "orders" and d["op"] == "read" and d["conditions"] == ["status = 'open'"]
        for d in dbs
    )
    assert any(d["table"] == "orders" and d["op"] == "write" for d in dbs)
    assert any(d["table"] == "orders" and d["filter_columns"] == ["id"] for d in dbs)
    unres_reasons = [u["reason"] for u in data["unresolved"] if u["kind"] == "db_access"]
    assert any(".extra(" in r for r in unres_reasons)
    assert any("RawSQL(" in r for r in unres_reasons)


def test_chained_raw_sql_django_async_q_tuple_and_sql_scoped_aliases(
    extract: ExtractFn,
) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    status = models.CharField(max_length=20)
""",
            "svc.py": """import sqlite3
from django.db.models import Q
from app.models import Order

async def run(conn: sqlite3.Connection, order: Order) -> None:
    conn.cursor().execute("SELECT * FROM orders WHERE id = 1")
    cur = conn.cursor()
    cur.execute("SELECT * FROM items WHERE sku = 'a'").fetchall()
    cur.executescript("SELECT * FROM a WHERE x = 1; SELECT * FROM b WHERE y = 2;")
    cur.execute(
        "SELECT * FROM orders t WHERE t.status = 'open' "
        "AND t.id IN (SELECT t.order_id FROM items t WHERE t.sku = 'X')"
    )
    await Order.objects.aget(status="open")
    await Order.objects.acreate(status="new")
    await Order.objects.filter(Q(("status", "old"))).aupdate(status="done")
    await order.asave()
    await order.adelete()
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(d["table"] == "orders" and d["filter_columns"] == ["id"] for d in dbs)
    assert any(d["table"] == "items" and d["filter_columns"] == ["sku"] for d in dbs)
    assert any(d["table"] == "a" and d["op"] == "read" for d in dbs)
    assert any(d["table"] == "b" and d["op"] == "read" for d in dbs)
    assert any(
        d["table"] == "orders" and d["op"] == "read" and d["conditions"] == ["status = 'open'"]
        for d in dbs
    )
    assert any(
        d["table"] == "public.app_order"
        and d["op"] == "write"
        and d["conditions"] == ["status = 'old'"]
        for d in dbs
    )
    assert sum(1 for d in dbs if d["table"] == "public.app_order" and d["op"] == "write") >= 4


def test_sa_aliased_text_query_get_and_sql_ctas_cte_computed(extract: ExtractFn) -> None:
    data = extract(
        {
            "m.py": """import sqlite3
from sqlalchemy import Column, Integer, String, select, text as sa_text
from sqlalchemy.orm import DeclarativeBase, Session, aliased as sa_aliased

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)

def run(db: Session, conn: sqlite3.Connection) -> None:
    O = sa_aliased(Order)
    db.execute(select(O).where(O.status == "open"))
    db.execute(sa_text("SELECT * FROM orders WHERE status = 'paid'"))
    db.query(Order).get(1)
    cur = conn.cursor()
    cur.execute("CREATE TABLE report AS SELECT * FROM orders WHERE status = 'new'")
    cur.execute(
        "WITH summary AS (SELECT user_id, count(*) AS cnt FROM orders GROUP BY user_id) "
        "SELECT * FROM summary WHERE cnt > 5"
    )
""",
        }
    )
    by_line = {d["line"]: d for d in data["db_accesses"]}
    assert by_line[15]["conditions"] == ["status = 'open'"]
    assert by_line[16]["conditions"] == ["status = 'paid'"]
    assert by_line[17]["filter_columns"] == ["id"]
    ctas = [d for d in data["db_accesses"] if d["line"] == 19]
    assert {(d["table"], d["op"]) for d in ctas} == {("report", "write"), ("orders", "read")}
    assert by_line[20]["filter_columns"] == []


def test_sa2_select_from_and_not_in_is_not(extract: ExtractFn) -> None:
    data = extract(
        {
            "m.py": """from sqlalchemy import Column, Integer, String, select, func
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)
    code = Column(String)

def run(db: Session) -> None:
    db.scalar(select(func.count()).select_from(Order).where(Order.status == "open"))
    db.execute(select(Order).where(Order.status.not_in(["x", "y"]), Order.code.is_not(None)))
""",
        }
    )
    by_line = {d["line"]: d for d in data["db_accesses"]}
    assert by_line[14]["table"] == "orders"
    assert by_line[14]["conditions"] == ["status = 'open'"]
    assert set(by_line[15]["filter_columns"]) == {"status", "code"}


def test_flask_sqlalchemy_db_session(extract: ExtractFn) -> None:
    data = extract(
        {
            "m.py": """from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import Column, Integer, String, select

db = SQLAlchemy()

class Order(db.Model):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)

def run() -> None:
    db.session.query(Order).filter(Order.status == "open").all()
    db.session.execute(select(Order).where(Order.id == 1))
    db.session.add(Order(status="new"))
""",
        }
    )
    by_line = {d["line"]: d for d in data["db_accesses"]}
    assert by_line[12]["op"] == "read"
    assert by_line[12]["conditions"] == ["status = 'open'"]
    assert by_line[13]["filter_columns"] == ["id"]
    assert by_line[14]["op"] == "write"
