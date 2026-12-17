"""Tests for SQLAlchemy ORM/Core db_accesses extraction."""

from pathlib import Path

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python import PythonAnalyzer
from tests.conftest import ExtractFn

_SA2_MODELS = """from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, relationship

class Base(DeclarativeBase):
    pass

class User(Base):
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


def test_sqlalchemy_declarative_base_not_indexed_as_table(tmp_path: Path) -> None:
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


def test_sqlalchemy_qualified_model_and_negated_filters(extract: ExtractFn) -> None:
    data = extract(
        {
            "models.py": """from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
class Base(DeclarativeBase):
    pass
class Order(Base):
    __tablename__ = "orders"
    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str]
""",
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


def test_sqlalchemy_inherited_base_columns_and_aliased_kwargs(
    extract: ExtractFn, tmp_path: Path
) -> None:
    m = tmp_path / "models.py"
    m.write_text(
        """from sqlalchemy import Column, Integer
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
    ctx = AnalyzerContext(root=tmp_path)
    PythonAnalyzer().index_repo([("models.py", m, "sha256:1")], ctx)
    assert "base" not in ctx.table_schemas
    assert ctx.table_schemas["orders"] == {"id", "real_pk", "status"}

    data = extract(
        {
            "models.py": m.read_text(encoding="utf-8"),
            "svc.py": """from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, aliased
from models import Order

def run(db: Session) -> None:
    O = aliased(Order)
    db.execute(statement=select(O).where(O.status == "open"))
    db.execute(pg_insert(Order).values(status="new"))
""",
        }
    )
    dbs = data["db_accesses"]
    assert any(
        d["table"] == "orders" and d["op"] == "read" and d["conditions"] == ["status = 'open'"]
        for d in dbs
    )
    assert any(d["table"] == "orders" and d["op"] == "write" for d in dbs)


def test_sqlalchemy_aliased_import_text_and_query_get(extract: ExtractFn) -> None:
    data = extract(
        {
            "models.py": """from sqlalchemy import Column, Integer, String, select, text as sa_text
from sqlalchemy.orm import DeclarativeBase, Session, aliased as sa_aliased

class Base(DeclarativeBase):
    pass

class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    status = Column(String)

def run(db: Session) -> None:
    O = sa_aliased(Order)
    db.execute(select(O).where(O.status == "open"))
    db.execute(sa_text("SELECT * FROM orders WHERE status = 'paid'"))
    db.query(Order).get(1)
""",
        }
    )
    by_line = {d["line"]: d for d in data["db_accesses"]}
    assert by_line[14]["conditions"] == ["status = 'open'"]
    assert by_line[15]["conditions"] == ["status = 'paid'"]
    assert by_line[16]["filter_columns"] == ["id"]


def test_sqlalchemy_select_from_and_negated_column_ops(extract: ExtractFn) -> None:
    data = extract(
        {
            "models.py": """from sqlalchemy import Column, Integer, String, select, func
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
            "models.py": """from flask_sqlalchemy import SQLAlchemy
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
