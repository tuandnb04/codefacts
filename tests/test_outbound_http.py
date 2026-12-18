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


def test_chained_http_call(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc/client.py": """import requests

def run() -> None:
    requests.get("https://example.com/jwks").json()["keys"]
"""
        }
    )
    paths = [c["path"] for c in data["outbound_calls"]]
    assert "https://example.com/jwks" in paths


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


def test_aliased_http_and_dict_percent_url(extract: ExtractFn) -> None:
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


def test_init_httpx_preserves_base(extract: ExtractFn) -> None:
    data = extract(
        {
            "cfg.py": """import os

class Settings:
    API_URL = os.getenv("API_URL")

settings = Settings()
""",
            "svc.py": """import httpx
from cfg import settings

class Client:
    def __init__(self) -> None:
        self.http = httpx.Client(base_url=settings.API_URL)

    def fetch(self) -> None:
        self.http.get("/v1/items")
""",
        }
    )
    calls = {(c["protocol"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "API_URL", "/v1/items") in calls


def test_aliased_http_constructors(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
from requests import Session as ReqSession
from httpx import Client as HxClient
import aiohttp

API = os.getenv("API")

async def run() -> None:
    s = ReqSession()
    s.get(f"{API}/a")
    hc = HxClient(base_url=f"{API}/v1")
    hc.post("/items")
    async with aiohttp.ClientSession(API) as ac:
        await ac.get("/ping")
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "GET", "API", "/a") in calls
    assert ("http", "POST", "API", "/v1/items") in calls
    assert ("http", "GET", "API", "/ping") in calls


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


def test_http_wrapper_kwarg_and_base_concat(extract: ExtractFn) -> None:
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


def test_urllib_request_object(extract: ExtractFn) -> None:
    data = extract(
        {
            "net.py": """import os
import urllib.request

API = os.getenv("API_URL", "https://api.example.com")

def run() -> None:
    req = urllib.request.Request(f"{API}/v1/req", method="POST")
    urllib.request.urlopen(req)
"""
        }
    )
    calls = {(c["protocol"], c["method"], c["base"], c["path"]) for c in data["outbound_calls"]}
    assert ("http", "POST", "API", "/v1/req") in calls


def test_inline_http_client_base_url(extract: ExtractFn) -> None:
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


def test_deep_client_base_url_no_recursion(extract: ExtractFn) -> None:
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
