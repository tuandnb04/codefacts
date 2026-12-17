"""Python-specific config, mounted-file, and HTTP client detection patterns."""

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    callee_text,
    field_text,
    named_assignment,
    node_text,
    quoted_text,
    walk,
)
from codefacts.languages.python.constants import CONFIG_LIB_MODULES
from codefacts.ts_utils import MOUNTED_CONFIG_PREFIXES

HTTP_REQUEST_METHODS: tuple[str, ...] = ("request", "send_request")

# Standard and hardened HTTP session/manager constructors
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
_FRAMEWORK_HTTP_CLIENT_ATTRS: tuple[tuple[str, tuple[str, ...]], ...] = (("locust", ("client",)),)
GRPC_CHANNEL_CTORS = frozenset(
    {
        "grpc.insecure_channel",
        "grpc.secure_channel",
        "grpc.aio.insecure_channel",
        "grpc.aio.secure_channel",
    }
)


def is_grpc_channel_ctor(callee_name: str, imap: ImportMap) -> bool:
    if callee_name in GRPC_CHANNEL_CTORS:
        return True
    if callee_name in ("insecure_channel", "secure_channel"):
        mod, _ = imap.symbols.get(callee_name, ("", ""))
        return mod in ("grpc", "grpc.aio")
    return False


def is_http_client_ctor(callee_name: str, imap: ImportMap) -> bool:
    if callee_name in _DIRECT_HTTP_CLIENT_CTORS:
        return True
    # Bare Session() collides with sqlalchemy.orm.Session
    if callee_name == "Session":
        return imap.has_package("requests") and not imap.symbols.get("Session", ("", ""))[
            0
        ].startswith("sqlalchemy")
    # Bare Client() / AsyncClient() may belong to other SDKs unless imported from httpx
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
    for pkg, attrs in _FRAMEWORK_HTTP_CLIENT_ATTRS:
        if imap.has_package(pkg) and any(
            root_text == f"self.{a}" or root_text.endswith(f".{a}") for a in attrs
        ):
            return True
    return False


def is_os_environ(text: str, imap: ImportMap) -> bool:
    return text == "os.environ" or imap.symbols.get(text) == ("os", "environ")


def is_starlette_or_decouple_ctor(
    fn_text: str, imap: ImportMap, *, include_callable: bool = False
) -> bool:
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


def collect_config_clients(tree: Tree, src: bytes, imap: ImportMap) -> tuple[set[str], set[str]]:
    starlette_vars: set[str] = set()
    environs_vars: set[str] = set()
    for node in walk(tree.root_node):
        if node.type != "assignment":
            continue
        pair = named_assignment(node, src)
        if pair is None or pair[1].type != "call":
            continue
        lname, right = pair
        fn_text = callee_text(right, src)
        if is_starlette_or_decouple_ctor(fn_text, imap):
            starlette_vars.add(lname)
        elif is_environs_ctor(fn_text, imap):
            environs_vars.add(lname)
    for local_name, (mod, orig) in imap.symbols.items():
        if mod in CONFIG_LIB_MODULES and orig == "config":
            starlette_vars.add(local_name)
    return starlette_vars, environs_vars


def is_os_env_call(
    func_node: Node | None,
    func_text: str,
    imap: ImportMap,
    src: bytes,
    *,
    include_setdefault: bool = True,
) -> bool:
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
