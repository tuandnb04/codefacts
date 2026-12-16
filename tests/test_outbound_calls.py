"""Tests for outbound_calls extraction and microservices service graph."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.demo_microservices import build_service_graph

from codefacts.cli import main
from codefacts.registry import SdkSpec, get_sdk_specs, register_sdk_spec, unregister_sdk_spec


def test_http_clients_and_url_expressions(tmp_path: Path) -> None:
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
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
    paths = {(c["method"], c["base"], c["path"]) for c in calls}
    assert ("GET", "PAYMENTS_URL", "/v1/charges") in paths
    assert ("POST", "API_BASE", "/v1/orders") in paths
    assert ("DELETE", "API_BASE", "/items/1") in paths
    assert ("GET", "API_BASE", "/v1/items") in paths
    assert ("PUT", "API_BASE", "/v1/sync") in paths
    assert ("POST", "API_BASE", "/v1/events") in paths


def test_class_http_wrapper_and_messaging(tmp_path: Path) -> None:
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


def test_grpc_kafka_redis_and_custom_sdk(tmp_path: Path) -> None:
    register_sdk_spec(
        SdkSpec(
            name="mycustomsdk",
            imports=("mycustomsdk",),
            client_classes=("CustomClient",),
        )
    )
    try:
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
    finally:
        unregister_sdk_spec("mycustomsdk")


def test_grpc_literal_host_and_chained_http(tmp_path: Path) -> None:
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


def test_sdk_tuple_factory_and_keyword_request(tmp_path: Path) -> None:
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


def test_microservices_service_graph(tmp_path: Path) -> None:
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


def test_custom_sdk_override_is_preserved_across_extract(tmp_path: Path) -> None:
    orig_stripe = get_sdk_specs()["stripe"]
    register_sdk_spec(
        SdkSpec(
            name="stripe",
            imports=("stripe",),
            module_call_style=True,
            allow_methods=frozenset({"custom_charge"}),
        )
    )
    try:
        (tmp_path / "pay.py").write_text(
            "import stripe\n"
            "def pay() -> None:\n"
            "    stripe.Charge.custom_charge()\n"
            "    stripe.Charge.create()\n",
            encoding="utf-8",
        )
        out = tmp_path / "facts.json"
        assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
        calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
        assert [c["path"] for c in calls] == ["stripe/Charge.custom_charge"]
    finally:
        register_sdk_spec(orig_stripe)


def test_url_augmented_fstring_and_declarative_subresource_sdk(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        """import requests
import braintree
from jira import JIRA

def run(uid: str) -> None:
    url = "https://api.example.com/v1/"
    url += f"{uid}"
    requests.get(url)

    gw = braintree.BraintreeGateway()
    tx = gw.transaction
    tx.sale({"amount": "10"})

    jira_client = JIRA("https://jira.example.com")
    issue = jira_client.issue("PROJ-1")
    issue.update(summary="fixed")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
    paths = [c["path"] for c in calls]
    assert "braintree/transaction.sale" in paths
    assert "jira/issue.update" in paths
    assert all("__param__" not in p for p in paths)


def test_cross_file_config_and_http_wrapper_scoping(tmp_path: Path) -> None:
    (tmp_path / "svc_a").mkdir()
    (tmp_path / "svc_b").mkdir()
    (tmp_path / "svc_a" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "svc_b" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "svc_a" / "config.py").write_text(
        "import os\n"
        "\n"
        "BILLING_URL = os.environ['BILLING_URL']\n"
        "url = os.getenv('LEAKED_URL', 'http://ignored.local')\n",
        encoding="utf-8",
    )
    (tmp_path / "svc_a" / "settings.py").write_text(
        "import os\n"
        "\n"
        "WEBHOOK_URL = os.environ['WEBHOOK_URL']\n",
        encoding="utf-8",
    )
    (tmp_path / "svc_a" / "client.py").write_text(
        "import requests\n"
        "from django.conf import settings\n"
        "from svc_a import config as cfg\n"
        "\n"
        "def send_events():\n"
        "    requests.get(cfg.BILLING_URL)\n"
        "    requests.post(settings.WEBHOOK_URL)\n",
        encoding="utf-8",
    )
    (tmp_path / "svc_b" / "row_caller.py").write_text(
        "import requests\n"
        "\n"
        "def call_row(row):\n"
        "    return requests.post(row.url)\n",
        encoding="utf-8",
    )
    (tmp_path / "svc_a" / "wrappers.py").write_text(
        "import requests\n"
        "\n"
        "def dispatch_req(path: str):\n"
        "    return requests.get(f'https://a.example.com/{path}')\n",
        encoding="utf-8",
    )
    (tmp_path / "svc_b" / "wrappers.py").write_text(
        "def dispatch_req(path: str):\n"
        "    return {'local': path}\n",
        encoding="utf-8",
    )
    (tmp_path / "svc_b" / "caller.py").write_text(
        "from svc_b.wrappers import dispatch_req\n"
        "\n"
        "def run():\n"
        "    return dispatch_req('ok')\n",
        encoding="utf-8",
    )

    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]

    a_calls = [c for c in calls if c["file"].endswith("svc_a/client.py")]
    a_bases = {c["base"] for c in a_calls}
    assert any("BILLING_URL" in b for b in a_bases)
    assert any("WEBHOOK_URL" in b for b in a_bases)

    b_row = [c for c in calls if c["file"].endswith("svc_b/row_caller.py")]
    assert b_row == []
    assert not any("LEAKED_URL" in c["base"] for c in calls)

    assert not any(c["file"].endswith("svc_b/caller.py") for c in calls)


def test_sdk_dispatch_method_from_spec_and_clean_unregister(tmp_path: Path) -> None:
    (tmp_path / "slack_and_other.py").write_text(
        """from slack_sdk import WebClient

def make_call(client: WebClient, endpoint: str):
    return client.api_call(endpoint)

def send_slack(client: WebClient) -> None:
    make_call(client, "users.info")

class CustomService:
    def api_call(self, name: str) -> str:
        return name

def call_custom(svc: CustomService) -> None:
    svc.api_call("local_only")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    calls = json.loads(out.read_text(encoding="utf-8"))["outbound_calls"]
    assert [c["path"] for c in calls] == ["slack_sdk/users.info"]
