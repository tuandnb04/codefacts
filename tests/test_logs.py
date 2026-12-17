"""Tests for log_writes and log_formats extraction."""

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

class PayloadTooLargeError(Exception):
    def __init__(self, limit: int) -> None:
        self.extra = {"bytes_limit": limit}

def handle(order: Order) -> None:
    try:
        pass
    except PayloadTooLargeError as err:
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
            "app/models.py": """from django.db import models
class Invoice(models.Model):
    status = models.CharField(max_length=20)
""",
            "app/svc.py": """import structlog
from app.models import Invoice

slog = structlog.get_logger()

def do_log(inv: Invoice) -> None:
    b = slog.bind(invoice_id=inv.id)
    b.info("created", status=inv.status)
""",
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
            "accounts/models.py": """from django.db import models
class User(models.Model):
    email = models.EmailField()
""",
            "accounts/svc.py": """from loguru import logger as loguru_logger
from accounts.models import User

def run_log(user: User) -> None:
    loguru_logger.bind(user_id=user.id).info("bound loguru")
""",
        }
    )
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [
        {"name": "user_id", "from": "public.accounts_user.id"}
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
            "non_logs.py": """class PriceFormatter:
    def __init__(self, fmt: str) -> None:
        self.fmt = fmt

def render():
    return PriceFormatter('%(amount)s %(currency)s')

def noisy(my_log, catalog):
    my_log.info('not a logger')
    catalog.info('not a logger either')
"""
        }
    )
    assert data["log_writes"] == []
    assert data["log_formats"] == []


def test_untyped_logger_param_captured(extract: ExtractFn) -> None:
    data = extract(
        {
            "param_logger.py": """def log_discount(logger, code: str) -> None:
    logger.warning('Unknown discount', extra={'code': code})
"""
        }
    )
    lws = data["log_writes"]
    assert len(lws) == 1
    assert lws[0]["function"] == "log_discount"
    assert [f["name"] for f in lws[0]["fields"]] == ["code"]


def test_stdlib_logging_formatter(extract: ExtractFn) -> None:
    data = extract(
        {
            "real_fmt.py": """import logging

fmt = logging.Formatter('%(levelname)s [trace=%(trace_id)s] %(message)s')
"""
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


def test_nested_extra_subscript_isolated(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import logging
logger = logging.getLogger(__name__)

def outer() -> None:
    extra = {"outer_key": 1}
    def inner() -> None:
        extra["leaked_key"] = 2
    logger.info("msg", extra=extra)
"""
        }
    )
    names = {f["name"] for lw in data["log_writes"] for f in lw["fields"]}
    assert "outer_key" in names
    assert "leaked_key" not in names


def test_extra_subscript_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "logs/models.py": _ORDER_MODEL,
            "logs/svc.py": """import logging
from logs.models import Order

logger = logging.getLogger(__name__)

def handle(order: Order) -> None:
    extra = {}
    extra["order_status"] = order.status
    logger.info("subscript", extra=extra)
""",
        }
    )
    lws = data["log_writes"]
    assert len(lws) == 1
    assert lws[0]["fields"] == [{"name": "order_status", "from": "public.logs_order.status"}]


def test_bound_logger_json_dumps_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "logs/models.py": _ORDER_MODEL,
            "logs/svc.py": """import json
import structlog
from logs.models import Order

slog = structlog.get_logger()

def handle(order: Order) -> None:
    b = slog.bind(req_id="1")
    b.info(json.dumps({"order_status": order.status}))
""",
        }
    )
    lws = data["log_writes"]
    assert len(lws) == 1
    fmap = {f["name"]: f["from"] for f in lws[0]["fields"]}
    assert fmap == {"req_id": "", "order_status": "public.logs_order.status"}


def test_exception_property_extra_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "logs/svc.py": """import logging

logger = logging.getLogger(__name__)

class QuotaError(Exception):
    @property
    def extra(self) -> dict:
        return {"quota": 100}

def handle() -> None:
    try:
        pass
    except QuotaError as err:
        logger.warning("exceeded", extra=err.extra)
"""
        }
    )
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [{"name": "quota", "from": ""}]


def test_django_backing_field_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": """from django.db import models

class Order(models.Model):
    subtotal_amount = models.DecimalField(max_digits=10, decimal_places=2)
    total = models.Field(amount_field="subtotal_amount")
""",
            "app/views.py": """import logging
from app.models import Order

logger = logging.getLogger(__name__)

def run(order: Order) -> None:
    logger.info("total", extra={"amt": order.subtotal_amount})
""",
        }
    )
    assert data["log_writes"][0]["fields"] == [
        {"name": "amt", "from": "public.app_order.subtotal_amount"}
    ]


def test_non_logging_dict_formatters_ignored(extract: ExtractFn) -> None:
    data = extract(
        {
            "ui_cfg.py": """from logging.config import dictConfig

UI_CONFIG = {"formatters": {"currency": {"format": "$0.00"}}}
LOGGING = {"formatters": {"simple": {"format": "%(levelname)s %(message)s"}}}
dictConfig({"version": 1, "formatters": {"json": {"format": "%(asctime)s %(message)s"}}})
"""
        }
    )
    fmts = {f["format"] for f in data["log_formats"]}
    assert "$0.00" not in fmts
    assert "%(levelname)s %(message)s" in fmts
    assert "%(asctime)s %(message)s" in fmts


def test_aliased_logging_module_and_formatter(extract: ExtractFn) -> None:
    data = extract(
        {
            "svc.py": """import logging as lg

fmt = lg.Formatter("%(levelname)s %(message)s")

def run(order_id: int) -> None:
    lg.info("ok", extra={"order_id": order_id})
"""
        }
    )
    assert len(data["log_formats"]) == 1
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [{"name": "order_id", "from": ""}]


def test_multidoc_yaml_log_format(extract: ExtractFn) -> None:
    data = extract(
        {
            "application.yml": (
                "server:\n  port: 8080\n---\n"
                "logging:\n  formatters:\n    simple:\n"
                "      format: '%(levelname)s %(message)s'\n"
            ),
        }
    )
    assert "%(levelname)s %(message)s" in {f["format"] for f in data["log_formats"]}


def test_xml_doctype_sanitized(extract: ExtractFn) -> None:
    data = extract(
        {
            "logback.xml": (
                '<!DOCTYPE configuration [ <!ENTITY x "y"> ]>\n'
                "<configuration><encoder><pattern>%d %msg%n</pattern></encoder></configuration>\n"
            ),
        }
    )
    assert "%d %msg%n" in {f["format"] for f in data["log_formats"]}


def test_structlog_bind_and_call_dedup_prefers_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": _ORDER_MODEL,
            "svc.py": """import structlog as sl
from app.models import Order

slog = sl.get_logger()

def f(order: Order) -> None:
    b = slog.bind(order_id=1)
    b.info("evt", order_id=order.status)
""",
        }
    )
    assert len(data["log_writes"]) == 1
    assert data["log_writes"][0]["fields"] == [
        {"name": "order_id", "from": "public.app_order.status"}
    ]


def test_logger_log_json_and_logger_adapter_extra(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": _ORDER_MODEL,
            "svc.py": """import json
import logging
from app.models import Order

logger = logging.getLogger(__name__)

def handle(order: Order) -> None:
    logger.log(logging.INFO, json.dumps({"event": "paid", "status": order.status}))
    adapter = logging.LoggerAdapter(logger, {"tenant": order.status})
    adapter.info("hello")
""",
        }
    )
    by_line = {lw["line"]: lw["fields"] for lw in data["log_writes"]}
    assert by_line[8] == [
        {"name": "event", "from": ""},
        {"name": "status", "from": "public.app_order.status"},
    ]
    assert by_line[10] == [{"name": "tenant", "from": "public.app_order.status"}]


def test_dict_call_extra_lineage(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": _ORDER_MODEL,
            "svc.py": """import logging
from app.models import Order

logger = logging.getLogger(__name__)

def handle(order: Order) -> None:
    logger.info("hi", extra=dict(order_status=order.status, tag="v1"))
""",
        }
    )
    assert data["log_writes"][0]["fields"] == [
        {"name": "order_status", "from": "public.app_order.status"},
        {"name": "tag", "from": ""},
    ]
    assert data["unresolved"] == []


def test_xml_entity_line_number_and_spring_yaml_pattern(extract: ExtractFn) -> None:
    data = extract(
        {
            "logback.xml": (
                "<configuration>\n"
                '  <appender name="A">\n'
                "    <encoder><pattern>&lt;%d&gt; %msg%n</pattern></encoder>\n"
                "  </appender>\n"
                "</configuration>\n"
            ),
            "application.yml": "logging:\n  pattern:\n    console: '%d{ISO8601} %msg%n'\n",
        }
    )
    fmts = {(f["file"], f["line"], f["format"]) for f in data["log_formats"]}
    assert ("logback.xml", 3, "<%d> %msg%n") in fmts
    assert ("application.yml", 3, "%d{ISO8601} %msg%n") in fmts


def test_dict_merge_pipe_in_log_extra(extract: ExtractFn) -> None:
    data = extract(
        {
            "app/models.py": _ORDER_MODEL,
            "service.py": """import logging
from app.models import Order

logger = logging.getLogger(__name__)

def f(order: Order) -> None:
    base = {"service": "pay"}
    logger.info("evt", extra=base | {"status": order.status})
    merged = base | {"tag": "v1"}
    logger.info("evt2", extra=merged)
""",
        }
    )
    by_line = {lw["line"]: lw["fields"] for lw in data["log_writes"]}
    assert by_line[8] == [
        {"name": "service", "from": ""},
        {"name": "status", "from": "public.app_order.status"},
    ]
    assert by_line[10] == [
        {"name": "service", "from": ""},
        {"name": "tag", "from": ""},
    ]


def test_loguru_bind_opt_chain(extract: ExtractFn) -> None:
    data = extract(
        {
            "service.py": """from loguru import logger

def f() -> None:
    logger.bind(user_id=1).opt(exception=True).info("err", extra_k=2)
""",
        }
    )
    assert data["log_writes"][0]["fields"] == [
        {"name": "user_id", "from": ""},
        {"name": "extra_k", "from": ""},
    ]
