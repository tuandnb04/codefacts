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


def test_formatter_and_logger_false_positives_plus_xml_formats(tmp_path: Path) -> None:
    (tmp_path / "non_logs.py").write_text(
        "class PriceFormatter:\n"
        "    def __init__(self, fmt: str) -> None:\n"
        "        self.fmt = fmt\n"
        "\n"
        "def render():\n"
        "    return PriceFormatter('%(amount)s %(currency)s')\n"
        "\n"
        "def noisy(my_log, catalog):\n"
        "    my_log.info('not a logger')\n"
        "    catalog.info('not a logger either')\n",
        encoding="utf-8",
    )
    (tmp_path / "param_logger.py").write_text(
        "def log_discount(logger, code: str) -> None:\n"
        "    logger.warning('Unknown discount', extra={'code': code})\n",
        encoding="utf-8",
    )
    (tmp_path / "real_fmt.py").write_text(
        "import logging\n"
        "\n"
        "fmt = logging.Formatter('%(levelname)s [trace=%(trace_id)s] %(message)s')\n",
        encoding="utf-8",
    )
    (tmp_path / "logback.xml").write_text(
        "<configuration>\n"
        "  <!-- <pattern>%d{ISO8601} %X{ignored_comment} %m%n</pattern> -->\n"
        "  <appender name=\"STDOUT\" class=\"ch.qos.logback.core.ConsoleAppender\">\n"
        "    <encoder>\n"
        "      <pattern>%d{ISO8601} %-5level trace=%X{traceId} - %msg%n</pattern>\n"
        "    </encoder>\n"
        "  </appender>\n"
        "</configuration>\n",
        encoding="utf-8",
    )
    (tmp_path / "log4j2.xml").write_text(
        "<Configuration status=\"WARN\">\n"
        "  <Appenders>\n"
        "    <Console name=\"Console\">\n"
        "      <PatternLayout pattern=\"%d{HH:mm:ss} %-5level req=%X{requestId} - %msg%n\"/>\n"
        "    </Console>\n"
        "    <RollingFile name=\"JsonLog\">\n"
        "      <JsonLayout complete=\"false\" compact=\"true\">\n"
        "        <KeyValuePair key=\"service\" value=\"orders\"/>\n"
        "        <KeyValuePair key=\"span_id\" value=\"$${ctx:spanId}\"/>\n"
        "      </JsonLayout>\n"
        "    </RollingFile>\n"
        "  </Appenders>\n"
        "</Configuration>\n",
        encoding="utf-8",
    )

    out = tmp_path / "facts.json"
    assert main(["extract", str(tmp_path), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    lws = report["log_writes"]
    fmts = report["log_formats"]

    assert not any(w["file"] == "non_logs.py" for w in lws)
    assert not any(f["file"] == "non_logs.py" for f in fmts)

    param_w = [w for w in lws if w["file"] == "param_logger.py"]
    assert len(param_w) == 1
    assert param_w[0]["function"] == "log_discount"
    assert [f["name"] for f in param_w[0]["fields"]] == ["code"]

    py_fmt = [f for f in fmts if f["file"] == "real_fmt.py"]
    assert len(py_fmt) == 1
    assert "%(trace_id)s" in py_fmt[0]["format"]

    lb_fmt = [f for f in fmts if f["file"] == "logback.xml"]
    assert len(lb_fmt) == 1
    assert "%X{traceId}" in lb_fmt[0]["format"]
    assert not any("ignored_comment" in f["format"] for f in fmts)

    l4_fmts = [f for f in fmts if f["file"] == "log4j2.xml"]
    l4_text = "\n".join(f["format"] for f in l4_fmts)
    assert "%X{requestId}" in l4_text
    assert "service" in l4_text
    assert "span_id" in l4_text
