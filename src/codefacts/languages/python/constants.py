"""Shared Python extractor constants."""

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
