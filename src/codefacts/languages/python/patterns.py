"""Python-specific config, mounted-file, and HTTP client detection patterns."""

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    field_text,
    node_text,
    quoted_text,
)
from codefacts.languages.python.constants import CONFIG_LIB_MODULES
from codefacts.ts_utils import MOUNTED_CONFIG_PREFIXES

HTTP_REQUEST_METHODS = frozenset({"request", "send_request"})

_IMPLICIT_HTTP_CLIENT_FRAMEWORKS = frozenset({"locust"})

_DIRECT_HTTP_CLIENT_CTORS = frozenset(
    {
        "requests.Session",
        "requests_hardened.Manager",
        "httpx.Client",
        "httpx.AsyncClient",
        "aiohttp.ClientSession",
        "urllib3.PoolManager",
        "urllib3.HTTPConnectionPool",
        "urllib3.HTTPSConnectionPool",
    }
)


def is_http_client_ctor(callee_name: str, imap: ImportMap) -> bool:
    """Return True if callee_name constructs an HTTP client (excluding SQLAlchemy Session)."""
    if callee_name in _DIRECT_HTTP_CLIENT_CTORS:
        return True
    # Bare Session() collides with sqlalchemy.orm.Session
    if callee_name == "Session":
        return imap.has_package("requests") and not imap.symbols.get("Session", ("", ""))[
            0
        ].startswith("sqlalchemy")
    # Bare `Client()` / `AsyncClient()` may belong to other SDKs unless imported from httpx
    if callee_name in ("Client", "AsyncClient"):
        return imap.has_package("httpx") and imap.symbols.get(callee_name, ("", ""))[0] in (
            "",
            "httpx",
        )
    if callee_name == "ClientSession":
        return imap.has_package("aiohttp")
    if callee_name == "PoolManager":
        return imap.has_package("urllib3")
    return False


def is_framework_http_client(root_text: str, imap: ImportMap) -> bool:
    """Return True for implicit HTTP client attributes on load-testing frameworks."""
    return any(imap.has_package(fw) for fw in _IMPLICIT_HTTP_CLIENT_FRAMEWORKS) and (
        root_text == "self.client" or root_text.endswith(".client")
    )


def is_os_environ(text: str, imap: ImportMap) -> bool:
    """Return True if text refers to os.environ."""
    return text == "os.environ" or imap.symbols.get(text) == ("os", "environ")


def is_starlette_or_decouple_ctor(
    fn_text: str, imap: ImportMap, *, include_callable: bool = False
) -> bool:
    """Return True if fn_text constructs or calls starlette.config / decouple."""
    names = ("Config", "config") if include_callable else ("Config",)
    if any(fn_text == f"{mod}.{name}" for mod in CONFIG_LIB_MODULES for name in names):
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig in names:
        return mod in CONFIG_LIB_MODULES
    if fn_text in names:
        return any(imap.has_package(m) for m in CONFIG_LIB_MODULES)
    return False


def is_environs_ctor(fn_text: str, imap: ImportMap) -> bool:
    """Return True if fn_text constructs environs.Env or django-environ's environ.Env."""
    if fn_text == "environs.Env":
        return True
    if fn_text == "environ.Env" and "environ" in imap.all_modules:
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig == "Env":
        return mod == "environs" or mod == "environ"
    if fn_text == "Env":
        return imap.has_package("environs") or "environ" in imap.all_modules
    return False


def is_os_env_call(
    func_node: Node | None,
    func_text: str,
    imap: ImportMap,
    src: bytes,
    *,
    include_setdefault: bool = True,
) -> bool:
    """Return True if func_node/func_text calls os.getenv or os.environ.get/setdefault."""
    attrs = ("get", "setdefault", "pop") if include_setdefault else ("get",)
    if func_text in ("os.getenv", *(f"os.environ.{a}" for a in attrs)):
        return True
    if imap.symbols.get(func_text) == ("os", "getenv"):
        return True
    return (
        func_node is not None
        and func_node.type == "attribute"
        and is_os_environ(field_text(func_node, "object", src), imap)
        and field_text(func_node, "attribute", src) in attrs
    )


def is_mounted_config_open(
    call_node: Node, func_text: str, imap: ImportMap, src: bytes
) -> str | None:
    """Return mounted config file path if call_node opens a mounted config/secret path."""
    is_file_open = func_text in ("open", "Path", "pathlib.Path") or imap.symbols.get(func_text) == (
        "pathlib",
        "Path",
    )
    if not is_file_open:
        return None
    pos_args, _ = call_args(call_node)
    if pos_args and pos_args[0].type == "string":
        file_path = quoted_text(pos_args[0], src)
        if file_path.startswith(MOUNTED_CONFIG_PREFIXES):
            return file_path
    return None


def extract_http_method_and_url(
    method_attr: str,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    src: bytes,
    *,
    request_attrs: tuple[str, ...] = ("request",),
    params: list[str] | None = None,
) -> tuple[Node | None, str, int | None]:
    """Extract (url_node, http_method, method_param_idx) from an HTTP client call."""
    method_str = method_attr.upper()
    method_param_idx: int | None = None
    if method_attr in request_attrs:
        method_node = pos_args[0] if pos_args else kw_args.get("method")
        if method_node is not None:
            if (
                params is not None
                and method_node.type == "identifier"
                and node_text(method_node, src) in params
            ):
                method_param_idx = params.index(node_text(method_node, src))
            elif method_node.type == "string":
                method_str = quoted_text(method_node, src).upper() or "GET"
        url_node = pos_args[1] if len(pos_args) >= 2 else kw_args.get("url")
    else:
        url_node = pos_args[0] if pos_args else kw_args.get("url")
    return url_node, method_str, method_param_idx
