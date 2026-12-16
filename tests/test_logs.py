"""Tests for log_writes and log_formats extraction."""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.cli import main


def test_extra_kwargs_json_and_exception_extra(tmp_path: Path) -> None:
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
    all_fields = {f["name"]: f["from"] for lw in data["log_writes"] for f in lw["fields"]}
    assert "msg" not in all_fields
    assert "req_id" in all_fields and "code" in all_fields
    assert all_fields.get("order_status") == "public.logs_order.status"
    assert "bytes_limit" in all_fields
    assert "event" in all_fields


def test_structlog_bound_logger_lineage(tmp_path: Path) -> None:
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


def test_loguru_inline_bind_lineage(tmp_path: Path) -> None:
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
        """from loguru import logger as loguru_logger
from hidden_cfg.models import User

def run_log(user: User) -> None:
    loguru_logger.bind(user_id=user.id).info("bound loguru")
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [
        {"name": "user_id", "from": "public.hidden_cfg_user.id"}
    ]


def test_yaml_and_dict_log_formats(tmp_path: Path) -> None:
    (tmp_path / "logging.yaml").write_text(
        "version: 1\nformatters:\n  simple:\n    format: '%(levelname)s %(message)s'\n",
        encoding="utf-8",
    )
    (tmp_path / "nested_logging.yaml").write_text(
        "logging:\n  formatters:\n    json:\n      format: '%(levelname)s %(name)s %(message)s'\n",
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
    assert "%(levelname)s %(name)s %(message)s" in fmts
    assert "%(asctime)s %(message)s" in fmts


def test_dynamic_extra_and_json_dumps_unresolved_and_plain_ignored(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        """import json
import logging

logger = logging.getLogger(__name__)

def emit(dynamic_var: dict, payload: dict) -> None:
    logger.info("plain")
    logger.info("empty", extra={})
    logger.info("none", extra=None)
    logger.info("dyn_extra", extra=dynamic_var)
    logger.info(json.dumps(payload))
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["log_writes"] == []
    assert [u["kind"] for u in data["unresolved"]] == ["log_write", "log_write"]
    assert [u["line"] for u in data["unresolved"]] == [10, 11]


def test_non_logger_substrings_like_catalog_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        """import logging

task_logger = logging.getLogger(__name__)

def run(catalog, dialog) -> None:
    catalog.info("item", item_id=1)
    dialog.warning("prompt", extra={"step": 2})
    task_logger.info("done", extra={"ok": True})
""",
        encoding="utf-8",
    )
    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    lws = json.loads(out.read_text(encoding="utf-8"))["log_writes"]
    assert len(lws) == 1
    assert [f["name"] for f in lws[0]["fields"]] == ["ok"]
