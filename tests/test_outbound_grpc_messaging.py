from pathlib import Path

from scripts.demo_microservices import build_service_graph

from tests.conftest import ExtractFn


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


def test_grpc_module_channel_and_literals(extract: ExtractFn) -> None:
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


def test_service_graph_dockerfile_host_flag(tmp_path: Path) -> None:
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


def test_grpc_inline_and_non_grpc_stub(extract: ExtractFn) -> None:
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


def test_aio_pika_base_and_unrelated_publish(extract: ExtractFn) -> None:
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


def test_redis_asyncio_and_confluent_kafka(extract: ExtractFn) -> None:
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


def test_init_grpc_fstring_base(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import os
import grpc

GRPC_HOST = os.getenv("GRPC_HOST")

class Client:
    def __init__(self) -> None:
        self.stub = OrderServiceStub(grpc.insecure_channel(f"{GRPC_HOST}:50051"))

    def fetch(self) -> None:
        self.stub.GetOrder(None)
"""
        }
    )
    assert ("grpc", "GRPC_HOST", "OrderService/GetOrder") in {
        (c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]
    }


def test_aliased_grpc_channel_ctor(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
from grpc import insecure_channel as mk_ch

GRPC = os.getenv("GRPC")

def run() -> None:
    stub = OrderServiceStub(mk_ch(GRPC))
    stub.GetOrder(None)
"""
        }
    )
    assert ("grpc", "CALL", "GRPC", "OrderService/GetOrder") in {
        (c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]
    }


def test_self_grpc_stub_with_call(extract: ExtractFn) -> None:
    data = extract(
        {
            "clients.py": """import os
import grpc

GRPC_ADDR = os.getenv("GRPC_ADDR", "localhost:50051")

class Gateway:
    def __init__(self) -> None:
        self.stub = OrderServiceStub(grpc.insecure_channel(target=GRPC_ADDR))

    def ask(self) -> None:
        self.stub.GetOrder.with_call(None)
"""
        }
    )
    assert ("grpc", "GRPC_ADDR", "OrderService/GetOrder") in {
        (c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]
    }


def test_aliased_messaging_imports(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import redis as rlib
from kafka import KafkaProducer as KP
import pika as pk

REDIS_URL = os.getenv("REDIS_URL")
KAFKA_URL = os.getenv("KAFKA_URL")
AMQP_URL = os.getenv("AMQP_URL")

def run() -> None:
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
    assert ("redis", "SET", "REDIS_URL", "k") in calls
    assert ("kafka", "PRODUCE", "KAFKA_URL", "topic-1") in calls
    assert ("amqp", "PUBLISH", "AMQP_URL", "rk") in calls
