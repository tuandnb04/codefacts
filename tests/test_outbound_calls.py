"""Tests for outbound_calls extraction and microservices service graph."""

from pathlib import Path

import pytest
from scripts.demo_microservices import build_service_graph

from codefacts.languages.python.client_specs import PythonSdkSpec
from codefacts.registry import SdkSpec, get_sdk_specs, register_sdk_spec, unregister_sdk_spec
from tests.conftest import ExtractFn


def test_http_client_sessions_and_base_url(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/clients.py": """import os
import requests
import httpx

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

class Settings:
    PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://localhost:8080")

settings = Settings()

def call_all() -> None:
    s = requests.Session()
    s.get(f"{settings.PAYMENTS_URL}/v1/charges")
    with httpx.Client(base_url=API_BASE) as hc:
        hc.post("/v1/orders")
"""
        }
    )
    paths = {(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert paths == {
        ("GET", "PAYMENTS_URL", "/v1/charges"),
        ("POST", "API_BASE", "/v1/orders"),
    }


def test_http_url_formatting_variants(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/clients.py": """import os
from urllib.parse import urljoin
import requests
import aiohttp

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

async def call_all() -> None:
    async with aiohttp.ClientSession() as ac:
        await ac.delete("{}/{}".format(API_BASE, "items/1"))
    requests.get("%s/v1/items" % API_BASE)
    requests.put(urljoin(API_BASE, "/v1/sync"))
"""
        }
    )
    paths = {(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert paths == {
        ("DELETE", "API_BASE", "/items/1"),
        ("GET", "API_BASE", "/v1/items"),
        ("PUT", "API_BASE", "/v1/sync"),
    }


def test_http_two_hop_module_wrapper(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/clients.py": """import os
import requests

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

def _raw_call(method: str, path: str) -> None:
    requests.request(method, f"{API_BASE}{path}")

def api_post(path: str) -> None:
    _raw_call("POST", path)

def run() -> None:
    api_post("/v1/events")
"""
        }
    )
    assert any(
        c["function"] == "run"
        and c["method"] == "POST"
        and c["base"] == "API_BASE"
        and c["path"] == "/v1/events"
        for c in data["outbound_calls"]
    )


def test_class_http_wrapper_and_async_client(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import requests
import httpx

PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://localhost:8080")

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
"""
        }
    )
    calls = data["outbound_calls"]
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


def test_messaging_clients_redis_kafka_amqp(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import redis
from kafka import KafkaProducer
import aio_pika

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
KAFKA_BROKERS = os.getenv("KAFKA_BROKERS", "localhost:9092")
AMQP_URL = os.getenv("AMQP_URL", "amqp://localhost")

async def messaging(ws) -> None:
    ws.send("not-kafka")
    r = redis.from_url(REDIS_URL)
    r.set("k", "v")
    p = KafkaProducer(bootstrap_servers=KAFKA_BROKERS)
    p.send("order-events", b"1")
    conn = await aio_pika.connect_robust(AMQP_URL)
    await conn.default_exchange.publish(b"msg", routing_key="order.created")
"""
        }
    )
    calls = data["outbound_calls"]
    assert any(c["protocol"] == "redis" and c["base"] == "REDIS_URL" for c in calls)
    assert any(
        c["protocol"] == "kafka" and c["base"] == "KAFKA_BROKERS" and c["path"] == "order-events"
        for c in calls
    )
    assert not any(c["protocol"] == "kafka" and c["path"] == "not-kafka" for c in calls)
    assert any(c["protocol"] == "amqp" and c["path"] == "order.created" for c in calls)


def test_grpc_inline_channel_stub(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import grpc

GRPC_HOST = os.getenv("GRPC_HOST", "localhost:50051")

def grpc_inline() -> None:
    stub = BillingServiceStub(grpc.insecure_channel(GRPC_HOST))
    stub.CreateInvoice(None)
"""
        }
    )
    assert data["outbound_calls"] == [
        {
            "file": "net.py",
            "line": 8,
            "function": "grpc_inline",
            "protocol": "grpc",
            "method": "CALL",
            "base": "GRPC_HOST",
            "path": "BillingService/CreateInvoice",
            "found_by": "rule",
        }
    ]


def test_grpc_module_channel_and_messaging_literals(extract: ExtractFn) -> None:
    data = extract(
        {
            "net/client.py": """import os
import grpc
import redis
from kafka import KafkaProducer

CATALOG_ADDR = os.getenv("CATALOG_ADDR", "localhost:50051")
channel = grpc.insecure_channel(CATALOG_ADDR)
stub = ProductCatalogServiceStub(channel)

def call_all() -> None:
    stub.ListProducts(None)
    r = redis.Redis(host="localhost")
    r.get("session:1")
    p = KafkaProducer(bootstrap_servers="localhost:9092")
    p.send("orders.created", b"1")
"""
        }
    )
    by_proto = {c["protocol"]: c for c in data["outbound_calls"]}
    assert by_proto["grpc"]["path"] == "ProductCatalogService/ListProducts"
    assert by_proto["grpc"]["base"] == "CATALOG_ADDR"
    assert by_proto["redis"]["method"] == "GET"
    assert by_proto["kafka"]["path"] == "orders.created"


def test_custom_sdk_registration(extract: ExtractFn) -> None:
    register_sdk_spec(
        SdkSpec(
            name="mycustomsdk",
            imports=("mycustomsdk",),
            client_classes=("CustomClient",),
        )
    )
    try:
        data = extract(
            {
                "net/client.py": """import mycustomsdk

def call_all() -> None:
    c = mycustomsdk.CustomClient()
    c.send_event(id=1)
"""
            }
        )
        assert [c["path"] for c in data["outbound_calls"]] == ["mycustomsdk/send_event"]
    finally:
        unregister_sdk_spec("mycustomsdk")


def test_grpc_literal_host_empty_base(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/client.py": """import grpc

ch = grpc.insecure_channel("localhost:50051")
stub = PingServiceStub(ch)

def run() -> None:
    stub.Ping(None)
"""
        }
    )
    grpc_calls = [c for c in data["outbound_calls"] if c["protocol"] == "grpc"]
    assert len(grpc_calls) == 1
    assert grpc_calls[0]["base"] == ""
    assert grpc_calls[0]["path"] == "PingService/Ping"


def test_chained_http_call_and_secretmanager_sdk(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/client.py": """import requests
from google.cloud import secretmanager_v1

sm = secretmanager_v1.SecretManagerServiceClient()

def run() -> None:
    requests.get("https://example.com/jwks").json()["keys"]
    sm.access_secret_version(request={"name": "x"})
"""
        }
    )
    paths = [c["path"] for c in data["outbound_calls"]]
    assert "https://example.com/jwks" in paths
    assert any("access_secret_version" in p for p in paths)


def test_sdk_tuple_factory_unpacking(extract: ExtractFn) -> None:
    data = extract(
        {
            "pub.py": """from google.cloud import pubsub_v1

def get_client():
    client = pubsub_v1.PublisherClient()
    retry_cfg = object()
    return client, retry_cfg

def publish_msg() -> None:
    client, _ = get_client()
    client.publish("projects/p/topics/t", b"hello")
"""
        }
    )
    assert any(c["path"] == "google.cloud.pubsub_v1/publish" for c in data["outbound_calls"])


def test_requests_keyword_args(extract: ExtractFn) -> None:
    data = extract(
        {
            "req.py": """import requests
def call() -> None:
    requests.request(method="POST", url="https://api.example.com/v1/req")
"""
        }
    )
    assert any(
        c["method"] == "POST" and c["path"] == "https://api.example.com/v1/req"
        for c in data["outbound_calls"]
    )


def test_httpx_base_url_override(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os, httpx

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

def call_ctx() -> None:
    with httpx.Client(base_url=API_BASE) as client:
        client.get("/v1/orders")
        client.get("https://external.example.com/health")
"""
        }
    )
    calls = data["outbound_calls"]
    assert any(c["base"] == "API_BASE" and c["path"] == "/v1/orders" for c in calls)
    assert any(
        c["base"] == "" and c["path"] == "https://external.example.com/health" for c in calls
    )


def test_grpc_channel_context_manager(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os, grpc

GRPC_ADDR = os.getenv("GRPC_ADDR", "localhost:50051")

def call_ctx() -> None:
    with grpc.insecure_channel(GRPC_ADDR) as channel:
        stub = PaymentServiceStub(channel)
        stub.Charge(None)
"""
        }
    )
    assert any(
        c["protocol"] == "grpc"
        and c["base"] == "GRPC_ADDR"
        and c["path"] == "PaymentService/Charge"
        for c in data["outbound_calls"]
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


def test_custom_sdk_override_preserved(extract: ExtractFn) -> None:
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
        data = extract(
            {
                "pay.py": """import stripe
def pay() -> None:
    stripe.Charge.custom_charge()
    stripe.Charge.create()
"""
            }
        )
        assert [c["path"] for c in data["outbound_calls"]] == ["stripe/Charge.custom_charge"]
    finally:
        register_sdk_spec(orig_stripe)


def test_url_augmented_fstring(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """import requests

def run(uid: str) -> None:
    url = "https://api.example.com/v1/"
    url += f"{uid}"
    requests.get(url)
"""
        }
    )
    paths = [c["path"] for c in data["outbound_calls"]]
    assert paths == ["https://api.example.com/v1/{uid}"]


def test_url_reassignment_and_branching(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """import os
import requests

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

def run(item_id: str, sandbox: bool) -> None:
    url = f"{API_BASE}/v1/items"
    url = url + f"/{item_id}"
    requests.get(url)

    if sandbox:
        branch_url = "https://sandbox.example.com/v1"
    else:
        branch_url = "https://prod.example.com/v1"
    requests.post(branch_url)

    base = API_BASE
    requests.get(f"{base}/v1/a")
"""
        }
    )
    calls = [(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]]
    assert ("GET", "API_BASE", "/v1/items/{item_id}") in calls
    assert not any("/v1/items/{item_id}/{item_id}" in p for _, _, p in calls)
    assert ("POST", "", "https://sandbox.example.com/v1") in calls
    assert ("POST", "", "https://prod.example.com/v1") in calls
    assert ("GET", "API_BASE", "/v1/a") in calls


def test_url_rstrip_and_format_kwargs(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """import os
import requests

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

class Settings:
    PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://localhost:8080")

settings = Settings()

def run(item_id: str) -> None:
    requests.get(f"{API_BASE.rstrip('/')}/v1/b")
    requests.get(f"{str(settings.PAYMENTS_URL).rstrip('/')}/v1/c")
    requests.put("{base}/v1/{item_id}".format(base=API_BASE, item_id=item_id))
"""
        }
    )
    calls = [(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]]
    assert ("GET", "API_BASE", "/v1/b") in calls
    assert ("GET", "PAYMENTS_URL", "/v1/c") in calls
    assert ("PUT", "API_BASE", "/v1/{item_id}") in calls


def test_decorated_class_http_wrapper(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import requests

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

def retry(fn):
    return fn

class ApiClient:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.base_url = API_BASE

    @retry
    def _request(self, method: str, path: str) -> None:
        self.session.request(method, f"{self.base_url}{path}")

    def ping(self) -> None:
        self._request("GET", "/health")
"""
        }
    )
    assert any(
        c["function"] == "ApiClient.ping"
        and c["method"] == "GET"
        and c["base"] == "API_BASE"
        and c["path"] == "/health"
        for c in data["outbound_calls"]
    )


def test_sdk_chained_and_subresource_calls(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """import braintree
from jira import JIRA

def run() -> None:
    gw = braintree.BraintreeGateway()
    tx = gw.transaction
    tx.sale({"amount": "10"})

    jira_client = JIRA("https://jira.example.com")
    issue = jira_client.issue("PROJ-1")
    issue.update(summary="fixed")
"""
        }
    )
    paths = [c["path"] for c in data["outbound_calls"]]
    assert "braintree/transaction.sale" in paths
    assert "jira/issue.update" in paths


def test_cross_file_config_scoping(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc_a/__init__.py": "",
            "svc_b/__init__.py": "",
            "svc_a/config.py": """import os

BILLING_URL = os.environ['BILLING_URL']
url = os.getenv('LEAKED_URL', 'http://ignored.local')
""",
            "svc_a/settings.py": "import os\n\nWEBHOOK_URL = os.environ['WEBHOOK_URL']\n",
            "svc_a/client.py": """import requests
from django.conf import settings
from svc_a import config as cfg

def send_events():
    requests.get(cfg.BILLING_URL)
    requests.post(settings.WEBHOOK_URL)
""",
            "svc_b/row_caller.py": """import requests

def call_row(row):
    return requests.post(row.url)
""",
        }
    )
    calls = data["outbound_calls"]
    a_bases = {c["base"] for c in calls if c["file"].endswith("svc_a/client.py")}
    assert any("BILLING_URL" in b for b in a_bases)
    assert any("WEBHOOK_URL" in b for b in a_bases)
    assert [c for c in calls if c["file"].endswith("svc_b/row_caller.py")] == []
    assert not any("LEAKED_URL" in c["base"] for c in calls)


def test_cross_file_http_wrapper_isolation(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc_a/__init__.py": "",
            "svc_b/__init__.py": "",
            "svc_a/wrappers.py": """import requests

def dispatch_req(path: str):
    return requests.get(f'https://a.example.com/{path}')
""",
            "svc_b/wrappers.py": "def dispatch_req(path: str):\n    return {'local': path}\n",
            "svc_b/caller.py": """from svc_b.wrappers import dispatch_req

def run():
    return dispatch_req('ok')
""",
        }
    )
    assert not any(c["file"].endswith("svc_b/caller.py") for c in data["outbound_calls"])


def test_sdk_dispatch_method_scoping(extract: ExtractFn) -> None:
    data = extract(
        {
            "slack_and_other.py": """from slack_sdk import WebClient

def make_call(client: WebClient, endpoint: str):
    return client.api_call(endpoint)

def send_slack(client: WebClient) -> None:
    make_call(client, "users.info")

class CustomService:
    def api_call(self, name: str) -> str:
        return name

def call_custom(svc: CustomService) -> None:
    svc.api_call("local_only")
"""
        }
    )
    assert [c["path"] for c in data["outbound_calls"]] == ["slack_sdk/users.info"]


@pytest.mark.parametrize(
    ("code", "expected_path"),
    [
        (
            """import anthropic
client = anthropic.Anthropic()
def ask():
    return client.messages.create(model='claude', messages=[])
""",
            "anthropic/messages.create",
        ),
        (
            """from twilio.rest import Client
client = Client('sid', 'tok')
def send():
    return client.messages.create(to='+1', from_='+2', body='hi')
""",
            "twilio/messages.create",
        ),
    ],
)
def test_chained_sdk_clients(extract: ExtractFn, code: str, expected_path: str) -> None:
    data = extract({"sdk.py": code})
    assert [c["path"] for c in data["outbound_calls"]] == [expected_path]


def test_sdk_terminal_method_and_untyped_dispatch(extract: ExtractFn) -> None:
    register_sdk_spec(
        PythonSdkSpec(
            name="builder_sdk",
            imports=("builder_sdk",),
            factory_funcs=("builder_sdk.build",),
            chained_resource_style=True,
            service_arg_idx=0,
            terminal_method="execute",
            infer_untyped_dispatch=True,
        )
    )
    try:
        data = extract(
            {
                "svc.py": """import builder_sdk

def make_call(resource, op: str):
    return getattr(resource, op)().execute()

def run() -> None:
    client = builder_sdk.build("drive")
    client.items().list().execute()
    make_call(client.items(), "get")
"""
            }
        )
        paths = [c["path"] for c in data["outbound_calls"]]
        assert "builder_sdk/drive.items.list" in paths
        assert "builder_sdk/drive.items.get" in paths
    finally:
        unregister_sdk_spec("builder_sdk")


def test_service_graph_resolves_dockerfile_host_flag(tmp_path: Path) -> None:
    k8s = tmp_path / "kubernetes-manifests"
    k8s.mkdir()
    (k8s / "worker.yaml").write_text(
        """apiVersion: apps/v1
kind: Deployment
metadata:
  name: worker
spec:
  template:
    spec:
      containers:
      - name: main
        env:
        - name: API_ADDR
          value: "api:8080"
---
apiVersion: v1
kind: Service
metadata:
  name: api
""",
        encoding="utf-8",
    )
    df_dir = tmp_path / "src" / "worker"
    df_dir.mkdir(parents=True)
    (df_dir / "Dockerfile").write_text(
        'FROM python:3.12-slim\nENTRYPOINT runner --host="http://${API_ADDR}"\n',
        encoding="utf-8",
    )
    facts = {
        "config_reads": [],
        "outbound_calls": [
            {
                "file": "src/worker/run.py",
                "protocol": "http",
                "base": "",
                "path": "/health",
            }
        ],
    }
    edges = build_service_graph(facts, k8s, languages="all")
    assert ("worker", "api") in edges


def test_sdk_url_constants_scoped_to_sdk_import(extract: ExtractFn) -> None:
    data = extract(
        {
            "gw.py": """import requests
from authorizenet.apicontrollers import constants

def check(other_cfg) -> None:
    requests.post(constants.SANDBOX)
    requests.post(other_cfg.PRODUCTION)
"""
        }
    )
    assert [c["path"] for c in data["outbound_calls"]] == [
        "https://apitest.authorize.net/xml/v1/request.api"
    ]
    assert len(data["unresolved"]) == 1
    assert data["unresolved"][0]["line"] == 6


def test_method_local_string_not_indexed_as_class_enum(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """from slack_sdk import WebClient

class Order:
    DEFAULT_STATUS = "OPEN"

    def create_context(self) -> dict:
        local_val = "SHOULD_NOT_BE_ENUM"
        return {"v": local_val}

def make_call(client: WebClient, endpoint: str):
    return client.api_call(endpoint)

def run(client: WebClient) -> None:
    make_call(client, Order.DEFAULT_STATUS)
    make_call(client, Order.local_val)
"""
        }
    )
    paths = [c["path"] for c in data["outbound_calls"]]
    assert "slack_sdk/OPEN" in paths
    assert "slack_sdk/SHOULD_NOT_BE_ENUM" not in paths


def test_messaging_dynamic_args_and_constants(extract: ExtractFn) -> None:
    data = extract(
        {
            "msg.py": """import redis
from kafka import KafkaProducer

TOPIC = "events"

def publish(cache_key: str, topic_var: str) -> None:
    r = redis.Redis(host="localhost")
    r.get(cache_key)
    p = KafkaProducer(bootstrap_servers="localhost:9092")
    p.send(topic_var, b"1")
    p.send(TOPIC, b"2")
"""
        }
    )
    redis_calls = [c for c in data["outbound_calls"] if c["protocol"] == "redis"]
    kafka_calls = [c for c in data["outbound_calls"] if c["protocol"] == "kafka"]
    assert [c["path"] for c in redis_calls] == [""]
    assert [c["path"] for c in kafka_calls] == ["", "events"]


def test_url_branched_fstring_and_urljoin(extract: ExtractFn) -> None:
    data = extract(
        {
            "branch.py": """from urllib.parse import urljoin
import requests

def call_svc(use_sandbox: bool) -> None:
    if use_sandbox:
        host = "https://sandbox.example.com"
    else:
        host = "https://prod.example.com"
    requests.post(f"{host}/v1/pay")
    requests.get(urljoin(host, "/v1/status"))
"""
        }
    )
    paths = {(c["method"], c["path"]) for c in data["outbound_calls"]}
    assert paths == {
        ("POST", "https://sandbox.example.com/v1/pay"),
        ("POST", "https://prod.example.com/v1/pay"),
        ("GET", "https://sandbox.example.com/v1/status"),
        ("GET", "https://prod.example.com/v1/status"),
    }


def test_non_enum_lowercase_attr_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "app.py": """from enum import Enum
from slack_sdk import WebClient

class PlainConfig:
    endpoint = "should_not_resolve"
    DEFAULT_ENDPOINT = "conversations.info"

class ApiEndpoints(str, Enum):
    post_msg = "chat.postMessage"

def make_call(client: WebClient, endpoint: str):
    return client.api_call(endpoint)

def run(client: WebClient) -> None:
    make_call(client, PlainConfig.endpoint)
    make_call(client, PlainConfig.DEFAULT_ENDPOINT)
    make_call(client, ApiEndpoints.post_msg)
"""
        }
    )
    paths = [c["path"] for c in data["outbound_calls"]]
    assert "slack_sdk/should_not_resolve" not in paths
    assert "slack_sdk/conversations.info" in paths
    assert "slack_sdk/chat.postMessage" in paths


def test_unresolved_url_reasons_describe_cause(extract: ExtractFn) -> None:
    data = extract(
        {
            "unres.py": """import requests

def fetch(url_param: str, cfg, make_url) -> None:
    requests.get(url_param)
    requests.get(cfg.endpoint)
    requests.get(make_url())
"""
        }
    )
    reasons = [u["reason"] for u in data["unresolved"]]
    assert len(reasons) == 3
    assert any("parameter 'url_param'" in r for r in reasons)
    assert any("attribute 'cfg.endpoint'" in r for r in reasons)
    assert any("call 'make_url(...)'" in r for r in reasons)


def test_concatenated_and_scheme_fstring_urls(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import requests

API_HOST = os.getenv("API_HOST", "api.example.com")

def run() -> None:
    requests.get(
        "https://api.example.com"
        "/v1/items"
    )
    requests.post(f"https://{API_HOST}/v1/orders")
"""
        }
    )
    calls = {(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("GET", "", "https://api.example.com/v1/items") in calls
    assert ("POST", "API_HOST", "/v1/orders") in calls


def test_self_sdk_and_grpc_variants(extract: ExtractFn) -> None:
    data = extract(
        {
            "clients.py": """import os
import grpc
from openai import OpenAI

GRPC_ADDR = os.getenv("GRPC_ADDR", "localhost:50051")

class Gateway:
    def __init__(self) -> None:
        self.ai = OpenAI()
        self.stub = OrderServiceStub(grpc.insecure_channel(target=GRPC_ADDR))

    def ask(self) -> None:
        self.ai.chat.completions.create(model="gpt-4", messages=[])
        self.stub.GetOrder.with_call(None)
"""
        }
    )
    calls = {(c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "", "openai/chat.completions.create") in calls
    assert ("grpc", "GRPC_ADDR", "OrderService/GetOrder") in calls


def test_aliased_http_imports_and_dict_percent_url(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import requests as req
from requests import post
from urllib import request as url_req

API = os.getenv("API", "http://localhost:8000")
HOST = os.environ["HOST"]

def run() -> None:
    req.get(f"{API}/a")
    post(f"{API}/b")
    url_req.urlopen(f"{API}/c")
    req.get("%(host)s/v2/items" % {"host": HOST})
"""
        }
    )
    calls = {(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("GET", "API", "/a") in calls
    assert ("POST", "API", "/b") in calls
    assert ("GET", "API", "/c") in calls
    assert ("GET", "HOST", "/v2/items") in calls


def test_grpc_inline_stub_and_non_grpc_stub_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "grpc_svc.py": """import os
import grpc

HOST = os.getenv("HOST", "localhost:50051")

def f() -> None:
    ch = grpc.insecure_channel(HOST)
    BillingServiceStub(ch).Charge(None)
    BillingServiceStub(grpc.insecure_channel(HOST)).Refund(None)
""",
            "plain_stub.py": """class EmailStub:
    def send(self) -> None:
        pass

def g() -> None:
    s = EmailStub()
    s.send()
""",
        }
    )
    calls = [(c["file"], c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]]
    assert ("grpc_svc.py", "grpc", "HOST", "BillingService/Charge") in calls
    assert ("grpc_svc.py", "grpc", "HOST", "BillingService/Refund") in calls
    assert not any(c[0] == "plain_stub.py" for c in calls)


def test_aio_pika_async_base_and_unrelated_publish_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "amqp_svc.py": """import os
import aio_pika

AMQP_URL = os.getenv("AMQP_URL", "amqp://localhost")

async def send_msg() -> None:
    conn = await aio_pika.connect_robust(AMQP_URL)
    await conn.default_exchange.publish(b"msg", routing_key="orders.created")
""",
            "bus.py": """import aio_pika

def emit(bus) -> None:
    bus.publish("evt")
""",
        }
    )
    calls = [(c["file"], c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]]
    assert ("amqp_svc.py", "amqp", "AMQP_URL", "orders.created") in calls
    assert not any(c[0] == "bus.py" for c in calls)


def test_init_httpx_and_grpc_fstring_preserve_base(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

class Settings:
    API_URL = os.getenv("API_URL")

settings = Settings()
""",
            "svc.py": """import os
import grpc
import httpx
from cfg import settings

GRPC_HOST = os.getenv("GRPC_HOST")

class Client:
    def __init__(self) -> None:
        self.http = httpx.Client(base_url=settings.API_URL)
        self.stub = OrderServiceStub(grpc.insecure_channel(f"{GRPC_HOST}:50051"))

    def fetch(self) -> None:
        self.http.get("/v1/items")
        self.stub.GetOrder(None)
""",
        }
    )
    calls = {(c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "API_URL", "/v1/items") in calls
    assert ("grpc", "GRPC_HOST", "OrderService/GetOrder") in calls


def test_aliased_http_and_grpc_constructors(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
from requests import Session as ReqSession
from httpx import Client as HxClient
from grpc import insecure_channel as mk_ch
import aiohttp

API = os.getenv("API")
GRPC = os.getenv("GRPC")

async def run() -> None:
    s = ReqSession()
    s.get(f"{API}/a")
    hc = HxClient(base_url=f"{API}/v1")
    hc.post("/items")
    async with aiohttp.ClientSession(API) as ac:
        await ac.get("/ping")
    stub = OrderServiceStub(mk_ch(GRPC))
    stub.GetOrder(None)
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "GET", "API", "/a") in calls
    assert ("http", "POST", "API", "/v1/items") in calls
    assert ("http", "GET", "API", "/ping") in calls
    assert ("grpc", "CALL", "GRPC", "OrderService/GetOrder") in calls


def test_httpx_client_base_url_prefix(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
from httpx import Client as HxClient

API = os.getenv("API")

class ApiClient:
    def __init__(self) -> None:
        self.hc = HxClient(base_url=f"{API}/v2")

    def call(self) -> None:
        self.hc.get("/orders")
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "GET", "API", "/v2/orders") in calls


def test_aliased_sdk_and_messaging_imports(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import stripe as st
import redis as rlib
from kafka import KafkaProducer as KP
import pika as pk

REDIS_URL = os.getenv("REDIS_URL")
KAFKA_URL = os.getenv("KAFKA_URL")
AMQP_URL = os.getenv("AMQP_URL")

def run() -> None:
    st.Customer.create(name="x")
    r = rlib.from_url(REDIS_URL)
    r.set("k", "v")
    p = KP(bootstrap_servers=KAFKA_URL)
    p.send("topic-1", b"1")
    conn = pk.BlockingConnection(AMQP_URL)
    ch = conn.channel()
    ch.basic_publish(exchange="", routing_key="rk", body=b"1")
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "CALL", "", "stripe/Customer.create") in calls
    assert ("redis", "SET", "REDIS_URL", "k") in calls
    assert ("kafka", "PRODUCE", "KAFKA_URL", "topic-1") in calls
    assert ("amqp", "PUBLISH", "AMQP_URL", "rk") in calls


def test_http_wrapper_kwarg_url_and_class_base_concat(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import httpx

API = os.getenv("API_URL", "https://api.example.com")

def api_post(path: str) -> None:
    httpx.post(f"{API}{path}")

class PayClient:
    def __init__(self) -> None:
        self.hc = httpx.Client(base_url="https://api.example.com" + "/v1")

    def charge(self, path: str) -> None:
        self.hc.get(path)

def run() -> None:
    api_post(path="/v1/kw")
    pc = PayClient()
    pc.charge("/items")
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "POST", "API", "/v1/kw") in calls
    assert ("http", "GET", "", "https://api.example.com/v1/items") in calls
    assert [u for u in data["unresolved"] if u["kind"] == "outbound_call"] == []


def test_aliased_openai_client_and_urllib_request_object(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import urllib.request
from openai import OpenAI as OA

API = os.getenv("API_URL", "https://api.example.com")

def run() -> None:
    oa = OA()
    oa.chat.completions.create(model="gpt-4o", messages=[])
    req = urllib.request.Request(f"{API}/v1/req", method="POST")
    urllib.request.urlopen(req)
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "CALL", "", "openai/chat.completions.create") in calls
    assert ("http", "POST", "API", "/v1/req") in calls


def test_messaging_keyword_and_positional_args(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import redis
from kafka import KafkaProducer
import pika

AMQP = os.getenv("AMQP_URL", "amqp://localhost")

def run() -> None:
    p = KafkaProducer(bootstrap_servers="localhost:9092")
    p.send(topic="kw-topic", value=b"1")
    r = redis.Redis(host="localhost")
    r.set(name="kw-key", value="v")
    ch = pika.BlockingConnection(pika.URLParameters(AMQP)).channel()
    ch.basic_publish("ex", "pos-rk", b"1")
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("kafka", "PRODUCE", "", "kw-topic") in calls
    assert ("redis", "SET", "", "kw-key") in calls
    assert ("amqp", "PUBLISH", "AMQP", "pos-rk") in calls


def test_inline_http_client_ctor_preserves_base_url(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import httpx
from httpx import Client

API = os.getenv("API_URL", "https://api.example.com")

def run() -> None:
    httpx.Client(base_url=API).get("/v1/inline")
    Client(base_url=f"{API}/v1").post("/items")
"""
        }
    )
    calls = {(c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert calls == {
        ("GET", "API", "/v1/inline"),
        ("POST", "API", "/v1/items"),
    }


def test_deep_client_base_url_concat_no_recursion_error(extract: ExtractFn) -> None:
    deep_plus = " + ".join(['"a"'] * 1200)
    data = extract(
        {
            "client.py": f"""import httpx

class C:
    def __init__(self) -> None:
        self.c = httpx.Client(base_url={deep_plus})
""",
        }
    )
    assert data["complete"] is True


def test_redis_asyncio_and_confluent_kafka_dict_config(extract: ExtractFn) -> None:
    data = extract(
        {
            "messaging.py": """import os
from redis.asyncio import Redis as AsyncRedis
from confluent_kafka import Producer

REDIS_URL = os.getenv("REDIS_URL")
KAFKA_URL = os.getenv("KAFKA_URL")

async def run() -> None:
    r = AsyncRedis.from_url(REDIS_URL)
    await r.get("k")
    p = Producer({"bootstrap.servers": KAFKA_URL})
    p.produce("orders", b"1")
""",
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("redis", "GET", "REDIS_URL", "k") in calls
    assert ("kafka", "PRODUCE", "KAFKA_URL", "orders") in calls


def test_untyped_dispatch_requires_matching_terminal_method(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """from googleapiclient.discovery import build

def call_plain(obj, op: str):
    return getattr(obj, op)()

def run(other_obj) -> None:
    _ = build("drive", "v3")
    call_plain(other_obj.items(), "list")
"""
        }
    )
    assert data["outbound_calls"] == []
