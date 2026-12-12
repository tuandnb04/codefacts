"""Offline unit tests for M1 outbound_calls and microservices graph edge cases."""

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


def test_class_http_wrapper_messaging_and_inline_grpc(tmp_path: Path) -> None:
    (tmp_path / "net.py").write_text(
        """import os
import requests
import httpx
import grpc
import redis
from kafka import KafkaProducer
import aio_pika

PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://localhost:8080")
GRPC_HOST = os.getenv("GRPC_HOST", "localhost:50051")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
KAFKA_BROKERS = os.getenv("KAFKA_BROKERS", "localhost:9092")
AMQP_URL = os.getenv("AMQP_URL", "amqp://localhost")

class PaymentClient:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.base_url = PAYMENTS_URL

    def refund(self, tx_id: str) -> None:
        self._request("POST", f"/v1/refunds/{tx_id}")

    def _request(self, method: str, path: str) -> None:
        self.session.request(method, f"{self.base_url}{path}")

async def fetch_data(client: httpx.AsyncClient) -> None:
    await client.get(f"{PAYMENTS_URL}/v1/data")

async def messaging(ws) -> None:
    ws.send("not-kafka")
    r = redis.from_url(REDIS_URL)
    r.set("k", "v")
    p = KafkaProducer(bootstrap_servers=KAFKA_BROKERS)
    p.send("order-events", b"1")
    conn = await aio_pika.connect_robust(AMQP_URL)
    await conn.default_exchange.publish(b"msg", routing_key="order.created")

def grpc_inline() -> None:
    stub = BillingServiceStub(grpc.insecure_channel(GRPC_HOST))
    stub.CreateInvoice(None)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
    assert all(c["method"] != "METHOD" for c in calls)
    assert any(
        c["function"] == "PaymentClient.refund"
        and c["method"] == "POST"
        and c["base"] == "PAYMENTS_URL"
        and c["path"] == "/v1/refunds/{tx_id}"
        for c in calls
    )
    assert any(
        c["function"] == "fetch_data" and c["base"] == "PAYMENTS_URL" and c["path"] == "/v1/data"
        for c in calls
    )
    assert any(c["protocol"] == "redis" and c["base"] == "REDIS_URL" for c in calls)
    assert any(
        c["protocol"] == "kafka" and c["base"] == "KAFKA_BROKERS" and c["path"] == "order-events"
        for c in calls
    )
    assert not any(c["protocol"] == "kafka" and c["path"] == "not-kafka" for c in calls)
    assert any(c["protocol"] == "amqp" and c["path"] == "order.created" for c in calls)
    assert any(
        c["protocol"] == "grpc"
        and c["base"] == "GRPC_HOST"
        and c["path"] == "BillingService/CreateInvoice"
        for c in calls
    )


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


def test_tuple_return_sdk_factory_and_keyword_request_method(tmp_path: Path) -> None:
    (tmp_path / "pub.py").write_text(
        """import requests
from google.cloud import pubsub_v1

def get_client():
    client = pubsub_v1.PublisherClient()
    retry_cfg = object()
    return client, retry_cfg

def publish_msg() -> None:
    client, _ = get_client()
    client.publish("projects/p/topics/t", b"hello")
    requests.request(method="POST", url="https://api.example.com/v1/req")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
    assert any(c["path"] == "google.cloud.pubsub_v1/publish" for c in calls)
    assert any(
        c["method"] == "POST" and c["path"] == "https://api.example.com/v1/req" for c in calls
    )


def test_httpx_absolute_url_and_grpc_context_manager(tmp_path: Path) -> None:
    (tmp_path / "net.py").write_text(
        """import os, grpc, httpx

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
GRPC_ADDR = os.getenv("GRPC_ADDR", "localhost:50051")

def call_ctx() -> None:
    with httpx.Client(base_url=API_BASE) as client:
        client.get("/v1/orders")
        client.get("https://external.example.com/health")
    with grpc.insecure_channel(GRPC_ADDR) as channel:
        stub = PaymentServiceStub(channel)
        stub.Charge(None)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
    assert any(c["base"] == "API_BASE" and c["path"] == "/v1/orders" for c in calls)
    assert any(
        c["base"] == "" and c["path"] == "https://external.example.com/health" for c in calls
    )
    assert any(
        c["protocol"] == "grpc"
        and c["base"] == "GRPC_ADDR"
        and c["path"] == "PaymentService/Charge"
        for c in calls
    )
