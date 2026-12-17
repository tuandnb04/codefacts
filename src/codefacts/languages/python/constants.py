"""Shared Python extractor constants."""

import re

SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|MERGE)\b", re.IGNORECASE)
REDIS_PACKAGES = ("redis",)
KAFKA_PACKAGES = ("kafka", "confluent_kafka", "aiokafka")
AMQP_PACKAGES = ("pika", "aio_pika")

MOUNTED_CONFIG_PREFIXES = (
    "/etc/",
    "/run/secrets/",
    "/var/run/secrets/",
    "/secrets/",
    "/var/secrets/",
    "/config/",
)
LOGGER_FACTORY_NAMES = frozenset({"getLogger", "get_logger", "get_task_logger"})
LOGGER_IMPORT_MODULES = ("logging", "structlog", "loguru")
HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "request"})
HTTP_WRAPPER_LIBS = frozenset({"requests", "httpx", "aiohttp"})
HTTP_LIBS = HTTP_WRAPPER_LIBS | {"urllib3"}
CONFIG_LIB_MODULES = frozenset({"starlette.config", "decouple"})
DJANGO_URL_CONFIG_FUNCS = frozenset({"dj_database_url.config", "django_cache_url.config"})
