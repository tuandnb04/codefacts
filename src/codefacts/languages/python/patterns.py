"""Python-specific config, mounted-file, and HTTP client detection patterns."""

from collections.abc import Callable, Collection, Container, Mapping

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    attr_parts,
    call_args,
    callee_text,
    eval_string_expr,
    is_fstring,
    iter_assignments,
    iter_dict_literal_entries,
    named_assignment,
    quoted_text,
    unwrap_assignment,
    unwrap_parens,
)
from codefacts.languages.python.constants import (
    CONFIG_LIB_MODULES,
    DJANGO_URL_CONFIG_FUNCS,
    HTTP_LIBS,
    HTTP_POSITIONAL_BASE_CTORS,
    URL_SCHEME_PREFIXES,
)
from codefacts.ts_utils import (
    HTTP_METHODS,
    MOUNTED_CONFIG_PREFIXES,
    field_text,
    node_text,
    split_url_base_path,
    walk,
)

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
_FRAMEWORK_HTTP_CLIENT_ATTRS: dict[str, tuple[str, ...]] = {"locust": ("client",)}
GRPC_CHANNEL_CTORS = frozenset(
    {
        "grpc.insecure_channel",
        "grpc.secure_channel",
        "grpc.aio.insecure_channel",
        "grpc.aio.secure_channel",
    }
)


def resolve_imported_module(name: str, imap: ImportMap) -> str:
    """Resolve a local module alias or imported submodule name to its canonical module path."""
    if not name:
        return ""
    if name in imap.module_aliases:
        return imap.module_aliases[name]
    if name in imap.symbols:
        mod, orig = imap.symbols[name]
        return f"{mod}.{orig}" if mod else orig
    if "." in name:
        head, tail = name.split(".", 1)
        resolved_head = resolve_imported_module(head, imap)
        if resolved_head:
            return f"{resolved_head}.{tail}"
    return name


def has_grpc_context(imap: ImportMap) -> bool:
    """Return True if the file imports grpc or generated *_pb2_grpc stubs."""
    if imap.has_package("grpc"):
        return True
    if any(m.endswith("_pb2_grpc") for m in imap.all_modules):
        return True
    return any(orig.endswith("_pb2_grpc") for _, orig in imap.symbols.values())


def is_http_lib_module(name: str, imap: ImportMap, *, libs: Collection[str] = HTTP_LIBS) -> bool:
    return name in libs or resolve_imported_module(name, imap) in libs


def direct_http_func_method(func_text: str, imap: ImportMap) -> str | None:
    """Return HTTP method name if func_text is a directly imported HTTP lib function."""
    if "." in func_text:
        return None
    mod, orig = imap.symbols.get(func_text, ("", ""))
    if mod in HTTP_LIBS and orig in HTTP_METHODS:
        return orig
    return None


def is_grpc_channel_ctor(callee_name: str, imap: ImportMap) -> bool:
    if callee_name in GRPC_CHANNEL_CTORS:
        return True
    if callee_name in imap.symbols:
        mod, orig = imap.symbols[callee_name]
        if f"{mod}.{orig}" in GRPC_CHANNEL_CTORS:
            return True
    if "." in callee_name:
        obj, attr = callee_name.rsplit(".", 1)
        if f"{resolve_imported_module(obj, imap)}.{attr}" in GRPC_CHANNEL_CTORS:
            return True
    if callee_name in ("insecure_channel", "secure_channel"):
        mod, _ = imap.symbols.get(callee_name, ("", ""))
        return mod in ("grpc", "grpc.aio")
    return False


def is_http_client_ctor(callee_name: str, imap: ImportMap) -> bool:
    if callee_name in _DIRECT_HTTP_CLIENT_CTORS:
        return True
    if callee_name in imap.symbols:
        mod, orig = imap.symbols[callee_name]
        if f"{mod}.{orig}" in _DIRECT_HTTP_CLIENT_CTORS:
            return True
    if "." in callee_name:
        obj, attr = callee_name.rsplit(".", 1)
        if f"{resolve_imported_module(obj, imap)}.{attr}" in _DIRECT_HTTP_CLIENT_CTORS:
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
    if callee_name == "Manager":
        return imap.has_package("requests_hardened")
    return False


def is_framework_http_client(root_text: str, imap: ImportMap) -> bool:
    for pkg, attrs in _FRAMEWORK_HTTP_CLIENT_ATTRS.items():
        if imap.has_package(pkg) and any(
            root_text == f"self.{a}" or root_text.endswith(f".{a}") for a in attrs
        ):
            return True
    return False


def is_os_environ(text: str, imap: ImportMap) -> bool:
    if text == "os.environ" or imap.symbols.get(text) == ("os", "environ"):
        return True
    if "." in text:
        obj, attr = text.rsplit(".", 1)
        return attr == "environ" and resolve_imported_module(obj, imap) == "os"
    return False


def is_starlette_or_decouple_ctor(
    fn_text: str, imap: ImportMap, *, include_callable: bool = False
) -> bool:
    names = ("Config", "AutoConfig", "config") if include_callable else ("Config", "AutoConfig")
    resolved = resolve_imported_module(fn_text, imap)
    if any(
        cand == f"{mod}.{name}"
        for cand in (fn_text, resolved)
        for mod in CONFIG_LIB_MODULES
        for name in names
    ):
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig in names:
        return mod in CONFIG_LIB_MODULES
    if fn_text in names:
        return any(imap.has_package(m) for m in CONFIG_LIB_MODULES)
    return False


def is_environs_ctor(fn_text: str, imap: ImportMap) -> bool:
    resolved = resolve_imported_module(fn_text, imap)
    if "environs.Env" in (fn_text, resolved):
        return True
    if "environ.Env" in (fn_text, resolved) and "environ" in imap.all_modules:
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig == "Env":
        return mod == "environs" or mod == "environ"
    if fn_text == "Env":
        return imap.has_package("environs") or "environ" in imap.all_modules
    return False


def django_url_config_var(func_text: str, imap: ImportMap) -> str | None:
    resolved = resolve_imported_module(func_text, imap)
    for cand in (func_text, resolved):
        if cand in DJANGO_URL_CONFIG_FUNCS:
            return "DATABASE_URL" if "database" in cand else "CACHE_URL"
    return None


def is_pydantic_base_settings(
    bases: Collection[str], superclasses_text: str, imap: ImportMap
) -> bool:
    if "BaseSettings" in bases or "BaseSettings" in superclasses_text:
        return True
    for base in bases:
        mod, orig = imap.symbols.get(base, ("", ""))
        if orig == "BaseSettings" or resolve_imported_module(base, imap).endswith(".BaseSettings"):
            return True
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
    if func_node is not None and func_node.type == "attribute":
        obj_text = field_text(func_node, "object", src)
        attr_text = field_text(func_node, "attribute", src)
        if attr_text == "getenv" and resolve_imported_module(obj_text, imap) == "os":
            return True
        return is_os_environ(obj_text, imap) and attr_text in attrs
    return False


def _is_path_ctor(func_text: str, imap: ImportMap) -> bool:
    if func_text in ("Path", "pathlib.Path"):
        return True
    if imap.symbols.get(func_text) == ("pathlib", "Path"):
        return True
    if "." in func_text:
        obj, attr = func_text.rsplit(".", 1)
        return attr == "Path" and resolve_imported_module(obj, imap) == "pathlib"
    return False


def _is_file_open_call(func_text: str, imap: ImportMap) -> bool:
    return func_text == "open" or _is_path_ctor(func_text, imap)


_MOUNTED_CONFIG_ROOTS = tuple(p.rstrip("/") for p in MOUNTED_CONFIG_PREFIXES)


def _is_mounted_root_or_prefix(path: str) -> bool:
    return path.startswith(MOUNTED_CONFIG_PREFIXES) or path in _MOUNTED_CONFIG_ROOTS


def resolve_mounted_path_chain(
    call_node: Node,
    base_path: str,
    src: bytes,
    consts: Mapping[str, str] | None = None,
) -> tuple[str | None, Node]:
    """Resolve `Path('/run/secrets') / 'db_password'` or `.joinpath(...)` chains."""
    full_path = base_path
    cur = call_node
    while True:
        parent = cur.parent
        while parent is not None and parent.type == "parenthesized_expression":
            cur = parent
            parent = cur.parent
        if parent is None:
            break
        if parent.type == "binary_operator":
            op = parent.child_by_field_name("operator")
            if op is None or node_text(op, src) != "/" or parent.child_by_field_name("left") != cur:
                break
            seg = eval_string_expr(parent.child_by_field_name("right"), src, consts)
            if seg is None:
                return None, parent
            full_path = full_path.rstrip("/") + "/" + seg.lstrip("/")
            cur = parent
            continue
        if (
            parent.type == "attribute"
            and parent.child_by_field_name("object") == cur
            and field_text(parent, "attribute", src) == "joinpath"
            and parent.parent is not None
            and parent.parent.type == "call"
            and parent.parent.child_by_field_name("function") == parent
        ):
            jp_call = parent.parent
            jp_pos, _ = call_args(jp_call)
            for seg_node in jp_pos:
                seg = eval_string_expr(seg_node, src, consts)
                if seg is None:
                    return None, jp_call
                full_path = full_path.rstrip("/") + "/" + seg.lstrip("/")
            cur = jp_call
            continue
        break
    return full_path, cur


def resolve_mounted_config_open(
    call_node: Node,
    func_text: str,
    imap: ImportMap,
    src: bytes,
    *,
    consts: Mapping[str, str] | None = None,
) -> tuple[str | None, Node | None]:
    """Return (resolved_path, outer_node) or (None, dynamic_node) for mounted config reads."""
    if not _is_file_open_call(func_text, imap):
        return None, None
    pos_args, kw_args = call_args(call_node)
    arg0 = unwrap_parens(pos_args[0] if pos_args else kw_args.get("file"))
    if arg0 is None:
        return None, None
    base_path = eval_string_expr(arg0, src, consts)
    if base_path and _is_mounted_root_or_prefix(base_path):
        is_path = _is_path_ctor(func_text, imap)
        if is_path and len(pos_args) > 1:
            for seg_node in pos_args[1:]:
                seg = eval_string_expr(seg_node, src, consts)
                if seg is None:
                    return None, seg_node
                base_path = base_path.rstrip("/") + "/" + seg.lstrip("/")
        if is_path:
            full_path, outer_node = resolve_mounted_path_chain(call_node, base_path, src, consts)
            if full_path is None:
                return None, outer_node
            base_path = full_path
            target_node: Node = outer_node
        else:
            target_node = call_node
        if base_path.startswith(MOUNTED_CONFIG_PREFIXES) and (
            base_path.rstrip("/") not in _MOUNTED_CONFIG_ROOTS
        ):
            return base_path, target_node
        return None, None
    if arg0.type == "string" and is_fstring(arg0):
        for ch in arg0.children:
            if ch.type == "string_content":
                if node_text(ch, src).startswith(MOUNTED_CONFIG_PREFIXES):
                    return None, arg0
                return None, None
            if ch.type == "interpolation":
                return None, None
    if arg0.type == "binary_operator":
        op = arg0.child_by_field_name("operator")
        if op is not None and node_text(op, src) == "+":
            left_val = eval_string_expr(arg0.child_by_field_name("left"), src, consts)
            if left_val and _is_mounted_root_or_prefix(left_val):
                return None, arg0
    return None, None


def is_urllib_request_ctor(fn_text: str, imap: ImportMap) -> bool:
    return (
        (fn_text in ("Request", "urllib.request.Request") and imap.has_package("urllib"))
        or imap.symbols.get(fn_text) == ("urllib.request", "Request")
        or ("." in fn_text and resolve_imported_module(fn_text, imap) == "urllib.request.Request")
    )


def is_urllib_urlopen_call(fn_text: str, imap: ImportMap) -> bool:
    return (
        (fn_text in ("urlopen", "urllib.request.urlopen") and imap.has_package("urllib"))
        or imap.symbols.get(fn_text) == ("urllib.request", "urlopen")
        or ("." in fn_text and resolve_imported_module(fn_text, imap) == "urllib.request.urlopen")
    )


def extract_grpc_stub_base(
    stub_call: Node,
    src: bytes,
    imap: ImportMap,
    grpc_channels: Mapping[str, str],
    config_names: Container[str],
    resolve_channel_call: Callable[[Node], str],
) -> str:
    stub_pos, _ = call_args(stub_call)
    if not stub_pos:
        return ""
    ch_arg = stub_pos[0]
    if ch_arg.type == "call" and is_grpc_channel_ctor(callee_text(ch_arg, src), imap):
        return resolve_channel_call(ch_arg)
    if ch_arg.type in ("identifier", "attribute"):
        ch_ref = node_text(ch_arg, src)
        return grpc_channels.get(ch_ref, ch_ref if ch_ref in config_names else "")
    return ""


_MAX_BASE_EXPR_DEPTH = 16


def extract_http_client_base_node(
    callee_short: str, pos_args: list[Node], kw_args: dict[str, Node]
) -> Node | None:
    base_node = kw_args.get("base_url")
    if base_node is None and pos_args and callee_short in HTTP_POSITIONAL_BASE_CTORS:
        return pos_args[0]
    return base_node


def extract_grpc_stub_service(callee_name: str, imap: ImportMap) -> str | None:
    """Return gRPC service name if callee_name is a *Stub constructor in a gRPC file."""
    if not has_grpc_context(imap):
        return None
    short = callee_name.split(".")[-1]
    if short.endswith("Stub") and len(short) > 4:
        return short[:-4]
    return None


def _extract_fstring_base_expr(
    cur: Node,
    src: bytes,
    consts: Mapping[str, str],
    cfg_names: Container[str],
    cfg_objects: Mapping[str, set[str]],
    depth: int,
) -> tuple[str, str]:
    leading_text = ""
    found_base = ""
    prefix_parts: list[str] = []
    for ch in cur.children:
        if ch.type == "string_content":
            txt = node_text(ch, src)
            if found_base:
                prefix_parts.append(txt)
            else:
                leading_text += txt
        elif ch.type == "interpolation":
            if found_base:
                break
            if leading_text and leading_text not in URL_SCHEME_PREFIXES:
                return "", ""
            expr = unwrap_parens(ch.child_by_field_name("expression"))
            if expr is None:
                return "", ""
            base_cfg, sub_pfx = extract_client_base_expr(
                expr, src, consts, cfg_names, cfg_objects, _depth=depth + 1
            )
            if base_cfg:
                found_base = base_cfg
            elif sub_pfx:
                leading_text += sub_pfx
            else:
                return "", ""
    if found_base:
        return found_base, "".join(prefix_parts)
    if leading_text.startswith(URL_SCHEME_PREFIXES):
        return split_url_base_path(leading_text, cfg_names)
    return "", ""


def _extract_plus_base_expr(
    cur: Node,
    src: bytes,
    consts: Mapping[str, str],
    cfg_names: Container[str],
    cfg_objects: Mapping[str, set[str]],
    depth: int,
) -> tuple[str, str]:
    right_nodes: list[Node | None] = []
    head: Node | None = cur
    while head is not None and head.type == "binary_operator":
        cur_op = head.child_by_field_name("operator")
        if cur_op is None or node_text(cur_op, src) != "+":
            break
        right_nodes.append(head.child_by_field_name("right"))
        head = unwrap_parens(head.child_by_field_name("left"))
    l_base, l_pfx = extract_client_base_expr(
        head, src, consts, cfg_names, cfg_objects, _depth=depth + 1
    )
    if not l_base and not l_pfx:
        return "", ""
    suffix_parts = [
        r_str for rn in reversed(right_nodes) if (r_str := eval_string_expr(rn, src, consts))
    ]
    combined_pfx = l_pfx + "".join(suffix_parts)
    if l_base:
        return l_base, combined_pfx
    return split_url_base_path(combined_pfx, cfg_names)


def extract_client_base_expr(
    node: Node | None,
    src: bytes,
    consts: Mapping[str, str],
    cfg_names: Container[str],
    cfg_objects: Mapping[str, set[str]],
    *,
    _depth: int = 0,
) -> tuple[str, str]:
    """Resolve a client base_url/target expression into (config_name, static_prefix)."""
    if _depth > _MAX_BASE_EXPR_DEPTH:
        return "", ""
    cur = unwrap_parens(node)
    if cur is None:
        return "", ""
    if cur.type == "identifier":
        ident = node_text(cur, src)
        if ident in cfg_names:
            return ident, ""
        if ident in consts:
            return split_url_base_path(consts[ident], cfg_names)
        return "", ""
    if cur.type == "attribute":
        obj_text, attr_text = attr_parts(cur, src)
        if attr_text in cfg_objects.get(obj_text, ()):
            return attr_text, ""
        return "", ""
    if cur.type == "concatenated_string":
        val = eval_string_expr(cur, src, consts)
        return split_url_base_path(val, cfg_names) if val else ("", "")
    if cur.type == "string":
        if not is_fstring(cur):
            return split_url_base_path(quoted_text(cur, src), cfg_names)
        return _extract_fstring_base_expr(cur, src, consts, cfg_names, cfg_objects, _depth)
    if cur.type == "binary_operator":
        op = cur.child_by_field_name("operator")
        if op is not None and node_text(op, src) == "+":
            return _extract_plus_base_expr(cur, src, consts, cfg_names, cfg_objects, _depth)
        return "", ""
    if cur.type == "call":
        fn_node = cur.child_by_field_name("function")
        pos_args, _ = call_args(cur)
        if node_text(fn_node, src) == "str" and len(pos_args) == 1:
            return extract_client_base_expr(
                pos_args[0], src, consts, cfg_names, cfg_objects, _depth=_depth + 1
            )
        if fn_node is not None and fn_node.type == "attribute":
            if field_text(fn_node, "attribute", src) in ("rstrip", "lstrip", "strip"):
                return extract_client_base_expr(
                    fn_node.child_by_field_name("object"),
                    src,
                    consts,
                    cfg_names,
                    cfg_objects,
                    _depth=_depth + 1,
                )
    return "", ""


def _extract_model_config_env_prefix(
    rhs: Node | None, src: bytes, consts: Mapping[str, str]
) -> str | None:
    if rhs is None:
        return None
    if rhs.type == "call":
        _, mc_kwargs = call_args(rhs)
        if "env_prefix" in mc_kwargs:
            return eval_string_expr(mc_kwargs["env_prefix"], src, consts)
    elif rhs.type == "dictionary":
        for k, v in iter_dict_literal_entries(rhs, src):
            if k == "env_prefix":
                return eval_string_expr(v, src, consts)
    return None


def extract_pydantic_env_prefix(body: Node, src: bytes, consts: Mapping[str, str]) -> str:
    """Extract env_prefix from Pydantic BaseSettings inner Config or model_config."""
    for stmt in body.named_children:
        if stmt.type == "class_definition" and field_text(stmt, "name", src) == "Config":
            config_body = stmt.child_by_field_name("body")
            if config_body is None:
                continue
            for config_expr in iter_assignments(config_body):
                if field_text(config_expr, "left", src) == "env_prefix":
                    val = eval_string_expr(config_expr.child_by_field_name("right"), src, consts)
                    return val if val is not None else ""
        else:
            expr = unwrap_assignment(stmt)
            if expr is not None and field_text(expr, "left", src) == "model_config":
                val = _extract_model_config_env_prefix(
                    expr.child_by_field_name("right"), src, consts
                )
                if val is not None:
                    return val
    return ""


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
