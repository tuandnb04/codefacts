"""Shared Python package, HTTP, logging, and config library constants."""

REDIS_PACKAGES = ("redis",)
KAFKA_PACKAGES = ("kafka", "confluent_kafka", "aiokafka")
AMQP_PACKAGES = ("pika", "aio_pika")

LOGGER_FACTORY_NAMES = frozenset({"getLogger", "get_logger", "get_task_logger", "LoggerAdapter"})
LOGGER_IMPORT_MODULES = ("logging", "structlog", "loguru")
HTTP_WRAPPER_LIBS = frozenset({"requests", "httpx", "aiohttp"})
HTTP_LIBS = HTTP_WRAPPER_LIBS | {"urllib3"}
HTTP_POSITIONAL_BASE_CTORS = frozenset(
    {"ClientSession", "HTTPConnectionPool", "HTTPSConnectionPool"}
)
URL_SCHEME_PREFIXES = ("http://", "https://", "ws://", "wss://")
CONFIG_LIB_MODULES = frozenset({"starlette.config", "decouple"})
DJANGO_URL_CONFIG_FUNCS = frozenset({"dj_database_url.config", "django_cache_url.config"})
ENVIRONS_METHODS = frozenset(
    {
        "str",
        "int",
        "bool",
        "float",
        "list",
        "dict",
        "tuple",
        "bytes",
        "json",
        "url",
        "path",
        "uuid",
        "decimal",
        "datetime",
        "date",
        "time",
        "timedelta",
        "enum",
        "log_level",
        "raw",
        "get_value",
    }
)
DJANGO_ENVIRON_URL_METHODS: dict[str, str] = {
    "db": "DATABASE_URL",
    "db_url": "DATABASE_URL",
    "cache": "CACHE_URL",
    "cache_url": "CACHE_URL",
    "email": "EMAIL_URL",
    "email_url": "EMAIL_URL",
    "search_url": "SEARCH_URL",
}
