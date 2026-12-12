"""Offline unit tests for M1 config_reads, log_writes, scanner, scorer, and CLI edge cases."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.cli import main
from codefacts.scorer import score_reports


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


def test_direct_env_imports_mounted_secrets_and_pydantic_v1(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "cfg.py").write_text(
        """from os import getenv, environ
from pathlib import Path
import pathlib
from pydantic import BaseSettings
from decouple import config as env_config

A = getenv("VAR_A")
B = environ["VAR_B"]
C = environ.get("VAR_C", "def_c")
D = env_config("DECOUPLE_VAR", default="x")
SECRET = Path("/run/secrets/db_password").read_text().strip()
CERT = pathlib.Path("/etc/ssl/cert.pem").read_text()

class V1Settings(BaseSettings):
    db_host: str = "localhost"
    class Config:
        env_prefix = "MYAPP_"
""",
        encoding="utf-8",
    )
    (app / "caller.py").write_text(
        """import requests
from app.cfg import A

def call() -> None:
    requests.post(f"{A}/v2/items")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["VAR_A"]["required"] is False
    assert by_var["VAR_B"]["required"] is True
    assert by_var["VAR_C"]["default"] == "def_c"
    assert by_var["DECOUPLE_VAR"]["default"] == "x"
    assert by_var["/run/secrets/db_password"]["name"] == "SECRET"
    assert by_var["/etc/ssl/cert.pem"]["name"] == "CERT"
    assert "MYAPP_DB_HOST" in by_var
    assert any(
        c["base"] == "A" and c["path"] == "/v2/items" for c in data["outbound_calls"]
    )


def test_structlog_bound_logger_short_name_and_scorer_kind(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models
class Invoice(models.Model):
    status = models.CharField(max_length=20)
""",
        encoding="utf-8",
    )
    (app / "svc.py").write_text(
        """import structlog
from app.models import Invoice

slog = structlog.get_logger()

def do_log(inv: Invoice) -> None:
    b = slog.bind(invoice_id=inv.id)
    b.info("created", status=inv.status)
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    lws = json.loads(out.read_text(encoding="utf-8"))["log_writes"]
    assert len(lws) == 1
    fmap = {f["name"]: f["from"] for f in lws[0]["fields"]}
    assert fmap["invoice_id"] == "public.app_invoice.id"
    assert fmap["status"] == "public.app_invoice.status"

    pred = {"unresolved": [{"file": "a.py", "line": 10, "kind": "db_access", "reason": "x"}]}
    gold = {
        "outbound_calls": [
            {"file": "a.py", "line": 10, "function": "f", "protocol": "http"}
        ]
    }
    sc = score_reports(pred, gold)
    assert sc["silent_miss"]["missed"] == 1


def test_cli_m2_flags_rejected_clearly(tmp_path: Path) -> None:
    out = tmp_path / "facts.json"
    prev = tmp_path / "prev.json"
    prev.write_text("{}", encoding="utf-8")
    assert main(["extract", str(tmp_path), "--out", str(out), "--llm"]) == 2
    assert main(["extract", str(tmp_path), "--out", str(out), "--previous", str(prev)]) == 2


def test_comparison_env_assignment_secrets_path_and_nested_yaml_log_format(
    tmp_path: Path,
) -> None:
    (tmp_path / "cfg.py").write_text(
        """import os
from pathlib import Path

IS_PROD = os.getenv("ENV") == "prod"
API_KEY = Path("/secrets/api_key").read_text()
""",
        encoding="utf-8",
    )
    (tmp_path / "logging.yaml").write_text(
        "logging:\n  formatters:\n    json:\n      format: '%(levelname)s %(message)s'\n",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["ENV"]["name"] == "IS_PROD"
    assert by_var["/secrets/api_key"]["name"] == "API_KEY"
    assert any(f["format"] == "%(levelname)s %(message)s" for f in data["log_formats"])


def test_environs_direct_call_pydantic_default_factory_and_inline_bind(
    tmp_path: Path,
) -> None:
    app = tmp_path / "hidden_cfg"
    app.mkdir()
    (app / "models.py").write_text(
        """from django.db import models
class User(models.Model):
    email = models.EmailField()
""",
        encoding="utf-8",
    )
    (app / "svc.py").write_text(
        """from environs import Env
from pydantic import Field
from pydantic_settings import BaseSettings
from loguru import logger as loguru_logger
from hidden_cfg.models import User

env = Env()
DIRECT = env("DIRECT_ENV_VAR")

class SvcSettings(BaseSettings):
    tags: list[str] = Field(default_factory=list)

def run_log(user: User) -> None:
    loguru_logger.bind(user_id=user.id).info("bound loguru")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    by_var = {c["variable"]: c for c in data["config_reads"]}
    assert by_var["DIRECT_ENV_VAR"]["name"] == "DIRECT"
    assert by_var["TAGS"]["required"] is False
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [
        {"name": "user_id", "from": "public.hidden_cfg_user.id"}
    ]
