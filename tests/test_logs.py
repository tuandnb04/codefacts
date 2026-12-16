"""Tests for log_writes and log_formats extraction."""

from __future__ import annotations

import pytest

from tests.conftest import ExtractFn

_ORDER_MODEL = """from django.db import models
class Order(models.Model):
    status = models.CharField(max_length=20)
"""


def test_extra_splat_and_helper_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "logs/models.py": _ORDER_MODEL,
            "logs/svc.py": """import logging
import structlog
from logs.models import Order

logger = logging.getLogger(__name__)
slog = structlog.get_logger()

def _extra_data(order: Order) -> dict:
    data = {"order_status": order.status}
    return data

def handle(order: Order) -> None:
    base = {"req_id": "1"}
    logger.warning(msg="warn", extra={**base, "code": 400})
    logger.info("helper", extra=_extra_data(order))
    slog.info("evt", order_status=order.status)
""",
        }
    )
    all_fields = {f["name"]: f["from"] for lw in data["log_writes"] for f in lw["fields"]}
    assert "msg" not in all_fields
    assert "req_id" in all_fields and "code" in all_fields
    assert all_fields.get("order_status") == "public.logs_order.status"


def test_exception_extra_and_json_dumps(extract: ExtractFn) -> None:
    data = extract(
        {
            "logs/models.py": _ORDER_MODEL,
            "logs/svc.py": """import json
import logging
from logs.models import Order

logger = logging.getLogger(__name__)

class TruncationError(Exception):
    def __init__(self, limit: int) -> None:
        self.extra = {"bytes_limit": limit}

def handle(order: Order) -> None:
    try:
        pass
    except TruncationError as err:
        logger.warning("dropped", extra=err.extra)
    logger.info(json.dumps({"event": "paid", "order_status": order.status}))
""",
        }
    )
    all_fields = {f["name"]: f["from"] for lw in data["log_writes"] for f in lw["fields"]}
    assert "bytes_limit" in all_fields
    assert "event" in all_fields
    assert all_fields.get("order_status") == "public.logs_order.status"


def test_structlog_bound_logger_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": (
                "from django.db import models\n"
                "class Invoice(models.Model):\n"
                "    status = models.CharField(max_length=20)\n"
            ),
            "app/svc.py": (
                "import structlog\n"
                "from app.models import Invoice\n\n"
                "slog = structlog.get_logger()\n\n"
                "def do_log(inv: Invoice) -> None:\n"
                "    b = slog.bind(invoice_id=inv.id)\n"
                '    b.info("created", status=inv.status)\n'
            ),
        }
    )
    lws = data["log_writes"]
    assert len(lws) == 1
    fmap = {f["name"]: f["from"] for f in lws[0]["fields"]}
    assert fmap["invoice_id"] == "public.app_invoice.id"
    assert fmap["status"] == "public.app_invoice.status"


def test_loguru_inline_bind_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "hidden_cfg/models.py": (
                "from django.db import models\n"
                "class User(models.Model):\n"
                "    email = models.EmailField()\n"
            ),
            "hidden_cfg/svc.py": (
                "from loguru import logger as loguru_logger\n"
                "from hidden_cfg.models import User\n\n"
                "def run_log(user: User) -> None:\n"
                '    loguru_logger.bind(user_id=user.id).info("bound loguru")\n'
            ),
        }
    )
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [
        {"name": "user_id", "from": "public.hidden_cfg_user.id"}
    ]


def test_yaml_and_dict_log_formats(extract: ExtractFn) -> None:
    data = extract(
        {
            "logging.yaml": (
                "version: 1\nformatters:\n  simple:\n    format: '%(levelname)s %(message)s'\n"
            ),
            "nested_logging.yaml": (
                "logging:\n  formatters:\n    json:\n"
                "      format: '%(levelname)s %(name)s %(message)s'\n"
            ),
            "settings.py": (
                'LOGGING = {"formatters": {"json": {"format": "%(asctime)s %(message)s"}}}\n'
            ),
        }
    )
    fmts = {f["format"] for f in data["log_formats"]}
    assert "%(levelname)s %(message)s" in fmts
    assert "%(levelname)s %(name)s %(message)s" in fmts
    assert "%(asctime)s %(message)s" in fmts


def test_plain_and_empty_log_calls_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import logging
logger = logging.getLogger(__name__)
def emit() -> None:
    logger.info("plain")
    logger.info("empty", extra={})
    logger.info("none", extra=None)
"""
        }
    )
    assert data["log_writes"] == []
    assert data["unresolved"] == []


def test_dynamic_extra_and_json_unresolved(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import json
import logging

logger = logging.getLogger(__name__)

def emit(dynamic_var: dict, payload: dict) -> None:
    logger.info("dyn_extra", extra=dynamic_var)
    logger.info(json.dumps(payload))
"""
        }
    )
    assert data["log_writes"] == []
    assert [u["kind"] for u in data["unresolved"]] == ["log_write", "log_write"]
    assert [u["line"] for u in data["unresolved"]] == [7, 8]


@pytest.mark.parametrize("var_name", ["catalog", "dialog"])
def test_log_substring_false_positives(extract: ExtractFn, var_name: str) -> None:
    data = extract(
        {
            "svc.py": f"""import logging

task_logger = logging.getLogger(__name__)

def run({var_name}) -> None:
    {var_name}.info("item", extra={{"step": 2}})
    task_logger.info("done", extra={{"ok": True}})
"""
        }
    )
    lws = data["log_writes"]
    assert len(lws) == 1
    assert [f["name"] for f in lws[0]["fields"]] == ["ok"]


def test_non_logger_formatters_and_objects_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "non_logs.py": (
                "class PriceFormatter:\n"
                "    def __init__(self, fmt: str) -> None:\n"
                "        self.fmt = fmt\n\n"
                "def render():\n"
                "    return PriceFormatter('%(amount)s %(currency)s')\n\n"
                "def noisy(my_log, catalog):\n"
                "    my_log.info('not a logger')\n"
                "    catalog.info('not a logger either')\n"
            )
        }
    )
    assert data["log_writes"] == []
    assert data["log_formats"] == []


def test_untyped_logger_param_captured(extract: ExtractFn) -> None:
    data = extract(
        {
            "param_logger.py": (
                "def log_discount(logger, code: str) -> None:\n"
                "    logger.warning('Unknown discount', extra={'code': code})\n"
            )
        }
    )
    lws = data["log_writes"]
    assert len(lws) == 1
    assert lws[0]["function"] == "log_discount"
    assert [f["name"] for f in lws[0]["fields"]] == ["code"]


def test_stdlib_logging_formatter(extract: ExtractFn) -> None:
    data = extract(
        {
            "real_fmt.py": (
                "import logging\n\n"
                "fmt = logging.Formatter('%(levelname)s [trace=%(trace_id)s] %(message)s')\n"
            )
        }
    )
    assert len(data["log_formats"]) == 1
    assert "%(trace_id)s" in data["log_formats"][0]["format"]


@pytest.mark.parametrize(
    ("filename", "content", "expected_substrings"),
    [
        (
            "logback.xml",
            "<configuration>\n"
            "  <!-- <pattern>%d{ISO8601} %X{ignored_comment} %m%n</pattern> -->\n"
            '  <appender name="STDOUT" class="ch.qos.logback.core.ConsoleAppender">\n'
            "    <encoder>\n"
            "      <pattern>%d{ISO8601} %-5level trace=%X{traceId} - %msg%n</pattern>\n"
            "    </encoder>\n"
            "  </appender>\n"
            "</configuration>\n",
            ["%X{traceId}"],
        ),
        (
            "log4j2.xml",
            '<Configuration status="WARN">\n'
            "  <Appenders>\n"
            '    <Console name="Console">\n'
            '      <PatternLayout pattern="%d{HH:mm:ss} %-5level req=%X{requestId} - %msg%n"/>\n'
            "    </Console>\n"
            '    <RollingFile name="JsonLog">\n'
            '      <JsonLayout complete="false" compact="true">\n'
            '        <KeyValuePair key="service" value="orders"/>\n'
            '        <KeyValuePair key="span_id" value="$${ctx:spanId}"/>\n'
            "      </JsonLayout>\n"
            "    </RollingFile>\n"
            "  </Appenders>\n"
            "</Configuration>\n",
            ["%X{requestId}", "service", "span_id"],
        ),
    ],
)
def test_xml_log_formats(
    extract: ExtractFn,
    filename: str,
    content: str,
    expected_substrings: list[str],
) -> None:
    data = extract({filename: content})
    text = "\n".join(f["format"] for f in data["log_formats"])
    assert "ignored_comment" not in text
    for sub in expected_substrings:
        assert sub in text
