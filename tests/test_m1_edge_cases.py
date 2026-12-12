"""Offline unit tests for M1 edge cases and hidden-test generalization."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.demo_microservices import build_service_graph

from codefacts.cli import main


def test_local_http_clients_and_url_expressions(tmp_path: Path) -> None:
    app = tmp_path / "svc"
    app.mkdir()
    (app / "clients.py").write_text(
        """import os
from urllib.parse import urljoin
import requests
import httpx
import aiohttp

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

class Settings:
    PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://localhost:8080")

settings = Settings()

def _raw_call(method: str, path: str) -> None:
    requests.request(method, f"{API_BASE}{path}")

def api_post(path: str) -> None:
    _raw_call("POST", path)

async def call_all() -> None:
    s = requests.Session()
    s.get(f"{settings.PAYMENTS_URL}/v1/charges")
    with httpx.Client(base_url=API_BASE) as hc:
        hc.post("/v1/orders")
    async with aiohttp.ClientSession() as ac:
        await ac.delete("{}/{}".format(API_BASE, "items/1"))
    requests.get("%s/v1/items" % API_BASE)
    requests.put(urljoin(API_BASE, "/v1/sync"))
    api_post("/v1/events")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    calls = data["outbound_calls"]
    paths = {(c["method"], c["base"], c["path"]) for c in calls}
    assert ("GET", "PAYMENTS_URL", "/v1/charges") in paths
    assert ("POST", "API_BASE", "/v1/orders") in paths
    assert ("DELETE", "API_BASE", "/items/1") in paths
    assert ("GET", "API_BASE", "/v1/items") in paths
    assert ("PUT", "API_BASE", "/v1/sync") in paths
    assert ("POST", "API_BASE", "/v1/events") in paths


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
    # Per-table raw SQL attribution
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


def test_logs_kwargs_json_splat_and_except_extra(tmp_path: Path) -> None:
    app = tmp_path / "logs"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models
class Order(models.Model):
    status = models.CharField(max_length=20)
""",
        encoding="utf-8",
    )
    (app / "svc.py").write_text(
        """import json
import logging
import structlog
from logs.models import Order

logger = logging.getLogger(__name__)
slog = structlog.get_logger()

class TruncationError(Exception):
    def __init__(self, limit: int) -> None:
        self.extra = {"bytes_limit": limit}

def _extra_data(order: Order) -> dict:
    data = {"order_status": order.status}
    return data

def handle(order: Order) -> None:
    base = {"req_id": "1"}
    logger.warning(msg="warn", extra={**base, "code": 400})
    logger.info("helper", extra=_extra_data(order))
    try:
        pass
    except TruncationError as err:
        logger.warning("dropped", extra=err.extra)
    logger.info(json.dumps({"event": "paid", "order_status": order.status}))
    slog.info("evt", order_status=order.status)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    lws = data["log_writes"]
    all_fields = {f["name"]: f["from"] for lw in lws for f in lw["fields"]}
    assert "msg" not in all_fields
    assert "req_id" in all_fields and "code" in all_fields
    assert all_fields.get("order_status") == "public.logs_order.status"
    assert "bytes_limit" in all_fields
    assert "event" in all_fields


def test_scanner_skips_test_py_and_cli_filters_files(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import os\nX = os.getenv('X')\n", encoding="utf-8")
    (tmp_path / "foo_test.py").write_text("import os\nY = os.getenv('Y')\n", encoding="utf-8")
    (tmp_path / "main.go").write_text("package main\n", encoding="utf-8")
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert list(data["files"].keys()) == ["app.py"]
    assert [c["variable"] for c in data["config_reads"]] == ["X"]


def test_demo_microservices_graph_offline(tmp_path: Path) -> None:
    k8s = tmp_path / "kubernetes-manifests"
    k8s.mkdir()
    (k8s / "recommendationservice.yaml").write_text(
        """apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommendationservice
spec:
  template:
    spec:
      containers:
      - name: server
        env:
        - name: PRODUCT_CATALOG_SERVICE_ADDR
          value: "productcatalogservice:3550"
---
apiVersion: v1
kind: Service
metadata:
  name: productcatalogservice
""",
        encoding="utf-8",
    )
    facts = {
        "config_reads": [
            {
                "file": "src/recommendationservice/recommendation_server.py",
                "name": "catalog_addr",
                "variable": "PRODUCT_CATALOG_SERVICE_ADDR",
            }
        ],
        "outbound_calls": [
            {
                "file": "src/recommendationservice/recommendation_server.py",
                "protocol": "grpc",
                "base": "catalog_addr",
                "path": "ProductCatalogService/ListProducts",
            }
        ],
    }
    edges = build_service_graph(facts, k8s, languages="python")
    assert ("recommendationservice", "productcatalogservice") in edges
