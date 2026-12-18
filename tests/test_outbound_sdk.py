import pytest

from codefacts.languages.python.client_specs import PythonSdkSpec
from codefacts.registry import SdkSpec, get_sdk_specs, register_sdk_spec, unregister_sdk_spec
from tests.conftest import ExtractFn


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
            "from openai import OpenAI\nc = OpenAI()\nc.chat.completions.create(model='gpt-4o')\n",
            "openai/chat.completions.create",
        ),
        (
            "from anthropic import Anthropic\nc = Anthropic()\nc.messages.create(model='claude')\n",
            "anthropic/messages.create",
        ),
        (
            "from twilio.rest import Client\nc = Client('a', 'b')\nc.messages.create(to='+1')\n",
            "twilio/messages.create",
        ),
    ],
)
def test_chained_sdk_clients(extract: ExtractFn, code: str, expected_path: str) -> None:
    data = extract({"sdk.py": code})
    assert [c["path"] for c in data["outbound_calls"]] == [expected_path]


def test_sdk_terminal_and_untyped_dispatch(extract: ExtractFn) -> None:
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


def test_method_local_string_not_enum(extract: ExtractFn) -> None:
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


def test_self_sdk_client(extract: ExtractFn) -> None:
    data = extract(
        {
            "clients.py": """from openai import OpenAI

class Gateway:
    def __init__(self) -> None:
        self.ai = OpenAI()

    def ask(self) -> None:
        self.ai.chat.completions.create(model="gpt-4", messages=[])
"""
        }
    )
    calls = {(c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "", "openai/chat.completions.create") in calls


def test_aliased_sdk_import(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import stripe as st

def run() -> None:
    st.Customer.create(name="x")
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "CALL", "", "stripe/Customer.create") in calls


def test_secretmanager_sdk_call(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/client.py": """from google.cloud import secretmanager_v1

sm = secretmanager_v1.SecretManagerServiceClient()

def run() -> None:
    sm.access_secret_version(request={"name": "x"})
"""
        }
    )
    assert any("access_secret_version" in c["path"] for c in data["outbound_calls"])


def test_aliased_openai_client(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """from openai import OpenAI as OA

def run() -> None:
    oa = OA()
    oa.chat.completions.create(model="gpt-4o", messages=[])
"""
        }
    )
    assert ("http", "CALL", "", "openai/chat.completions.create") in {
        (c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]
    }


def test_untyped_dispatch_terminal_method(extract: ExtractFn) -> None:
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


def test_method_dispatch_wrapper_name_collision(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """from openai import OpenAI

def invoke(client, method_name: str):
    return getattr(client, method_name)()

class Worker:
    def __init__(self) -> None:
        self.client = OpenAI()

    def invoke(self) -> None:
        self.client.chat.completions.create(model="gpt-4o", messages=[])
"""
        }
    )
    assert any(
        c["function"] == "Worker.invoke" and c["path"] == "openai/chat.completions.create"
        for c in data["outbound_calls"]
    )
