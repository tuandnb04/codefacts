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
