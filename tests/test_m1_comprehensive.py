"""Comprehensive offline unit tests for M1 Python static analyzer and core contracts."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.cli import main, score_reports
from codefacts.registry import SdkSpec, register_sdk_spec


def test_config_reads_all_patterns(tmp_path: Path) -> None:
    app = tmp_path / "cfg"
    app.mkdir()
    (app / "settings.py").write_text(
        """import os
from pathlib import Path
from starlette.config import Config
from pydantic_settings import BaseSettings, SettingsConfigDict
from environs import Env
import dj_database_url

os.environ["WRITE_ONLY"] = "1"
dyn = "FOO"
_ = os.environ[dyn]

def get_bool_from_env(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() == "true"

DEBUG = get_bool_from_env("DEBUG", True)
PORT = int(os.getenv("PORT", "8080"))
if "FEATURE_X" in os.environ:
    pass

cfg = Config(".env")
SECRET = cfg("SECRET_KEY")

env = Env()
TIMEOUT = env.int("TIMEOUT", default=30)

DATABASES = {
    "default": dj_database_url.config(env="DATABASE_URL", default="postgres://localhost/db")
}

with open("/run/secrets/db_password") as f:
    DB_PASS = f.read()

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    host: str = "0.0.0.0"
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    vars_found = {c["variable"]: c for c in data["config_reads"]}

    assert "WRITE_ONLY" not in vars_found
    assert "dyn" not in vars_found
    assert "DEBUG" in vars_found
    assert vars_found["PORT"]["name"] == "PORT"
    assert "FEATURE_X" in vars_found
    assert vars_found["SECRET_KEY"]["required"] is True
    assert vars_found["TIMEOUT"]["default"] == "30"
    assert vars_found["DATABASE_URL"]["name"] == "DATABASES.default"
    assert "/run/secrets/db_password" in vars_found
    assert "APP_HOST" in vars_found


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
    tables = {d["table"] for d in dbs}
    assert tables == {"public.shop_customerevent", "public.shop_customcheckout"}
    ce_update = [d for d in dbs if d["table"] == "public.shop_customerevent"][0]
    assert ce_update["op"] == "write"
    assert "user_id" in ce_update["filter_columns"]
    assert "is_active = True" in ce_update["conditions"]

    cc_read = [d for d in dbs if d["table"] == "public.shop_customcheckout" and d["op"] == "read"][
        0
    ]
    assert cc_read["filter_columns"] == ["token"]
    assert any(u["kind"] == "db_access" for u in data["unresolved"])


def test_sqlalchemy_and_no_http_false_positives(tmp_path: Path) -> None:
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


def test_outbound_grpc_kafka_redis_and_custom_sdk(tmp_path: Path) -> None:
    register_sdk_spec(
        SdkSpec(
            name="mycustomsdk",
            imports=("mycustomsdk",),
            client_classes=("CustomClient",),
        )
    )
    app = tmp_path / "net"
    app.mkdir()
    (app / "client.py").write_text(
        """import os
import grpc
import redis
from kafka import KafkaProducer
import mycustomsdk

CATALOG_ADDR = os.getenv("CATALOG_ADDR", "localhost:50051")
channel = grpc.insecure_channel(CATALOG_ADDR)
stub = ProductCatalogServiceStub(channel)

def call_all() -> None:
    stub.ListProducts(None)
    r = redis.Redis(host="localhost")
    r.get("session:1")
    p = KafkaProducer(bootstrap_servers="localhost:9092")
    p.send("orders.created", b"1")
    c = mycustomsdk.CustomClient()
    c.send_event(id=1)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_proto = {c["protocol"]: c for c in data["outbound_calls"]}
    assert by_proto["grpc"]["path"] == "ProductCatalogService/ListProducts"
    assert by_proto["grpc"]["base"] == "CATALOG_ADDR"
    assert by_proto["redis"]["method"] == "GET"
    assert by_proto["kafka"]["path"] == "orders.created"
    assert any(c["path"] == "mycustomsdk/send_event" for c in data["outbound_calls"])


def test_log_formats_yaml_dict_and_scorer(tmp_path: Path) -> None:
    (tmp_path / "logging.yaml").write_text(
        "version: 1\nformatters:\n  simple:\n    format: '%(levelname)s %(message)s'\n",
        encoding="utf-8",
    )
    (tmp_path / "settings.py").write_text(
        'LOGGING = {"formatters": {"json": {"format": "%(asctime)s %(message)s"}}}\n',
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    fmts = {f["format"] for f in data["log_formats"]}
    assert "%(levelname)s %(message)s" in fmts
    assert "%(asctime)s %(message)s" in fmts

    scores = score_reports(data, data)
    assert scores["log_formats"]["recall"] == 1.0
    assert scores["silent_miss"]["rate"] == 0.0


def test_django_self_qs_factory_and_sa_join_filter(tmp_path: Path) -> None:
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
    (app / "sa.py").write_text(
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
    data = json.loads(out.read_text(encoding="utf-8"))
    item_q = [d for d in data["db_accesses"] if d["table"] == "item"][0]
    assert item_q["filter_columns"] == ["id"]
    assert any(d["table"] == "public.app_order" and d["op"] == "write" for d in data["db_accesses"])


def test_grpc_literal_base_empty_and_chained_http_json(tmp_path: Path) -> None:
    app = tmp_path / "svc"
    app.mkdir()
    (app / "client.py").write_text(
        """import grpc
import requests
from google.cloud import secretmanager_v1

ch = grpc.insecure_channel("localhost:50051")
stub = PingServiceStub(ch)
sm = secretmanager_v1.SecretManagerServiceClient()

def run() -> None:
    stub.Ping(None)
    requests.get("https://example.com/jwks").json()["keys"]
    sm.access_secret_version(request={"name": "x"})
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    grpc_calls = [c for c in data["outbound_calls"] if c["protocol"] == "grpc"]
    assert len(grpc_calls) == 1
    assert grpc_calls[0]["base"] == ""
    assert any(c["path"] == "https://example.com/jwks" for c in data["outbound_calls"])
    assert any("access_secret_version" in c["path"] for c in data["outbound_calls"])


def test_django_self_qs_factory_and_sa_join_filter(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "models.py").write_text(
        '''from django.db import models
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
''',
        encoding="utf-8",
    )
    (app / "sa.py").write_text(
        '''from sqlalchemy.orm import Session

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
''',
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    item_q = [d for d in data["db_accesses"] if d["table"] == "item"][0]
    assert item_q["filter_columns"] == ["id"]
    assert any(d["table"] == "public.app_order" and d["op"] == "write" for d in data["db_accesses"])


def test_grpc_literal_base_empty_and_chained_http_json(tmp_path: Path) -> None:
    app = tmp_path / "svc"
    app.mkdir()
    (app / "client.py").write_text(
        '''import grpc
import requests
from google.cloud import secretmanager_v1

ch = grpc.insecure_channel("localhost:50051")
stub = PingServiceStub(ch)
sm = secretmanager_v1.SecretManagerServiceClient()

def run() -> None:
    stub.Ping(None)
    requests.get("https://example.com/jwks").json()["keys"]
    sm.access_secret_version(request={"name": "x"})
''',
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    grpc_calls = [c for c in data["outbound_calls"] if c["protocol"] == "grpc"]
    assert len(grpc_calls) == 1
    assert grpc_calls[0]["base"] == ""
    assert any(c["path"] == "https://example.com/jwks" for c in data["outbound_calls"])
    assert any("access_secret_version" in c["path"] for c in data["outbound_calls"])
