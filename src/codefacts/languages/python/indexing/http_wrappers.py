"""Class-level and module-level HTTP wrapper indexing with multi-hop closure."""

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    contains_identifier,
    node_text,
    param_names,
    parse_imports,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing.models import (
    HttpWrapperSpec,
    RepoIndex,
)

_HTTP_WRAPPER_LIBS = frozenset({"requests", "httpx", "aiohttp"})
_HTTP_WRAPPER_METHODS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request"}
)


def _extract_http_call_spec(
    call_node: Node,
    attr_name: str,
    param_list: list[str],
    src: bytes,
) -> tuple[Node, str, int | None] | None:
    """Parse HTTP method, method_param_idx, and url_node from a direct HTTP client call."""
    call_pos_args, call_kwargs = call_args(call_node)
    url_node = call_pos_args[0] if call_pos_args else call_kwargs.get("url")
    method_str = attr_name.upper()
    method_param_idx: int | None = None
    if attr_name == "request":
        method_node = call_pos_args[0] if call_pos_args else call_kwargs.get("method")
        if method_node is not None:
            if method_node.type == "identifier" and node_text(method_node, src) in param_list:
                method_param_idx = param_list.index(node_text(method_node, src))
            elif method_node.type == "string":
                method_str = strip_quotes(node_text(method_node, src)).upper() or "GET"
        if len(call_pos_args) >= 2:
            url_node = call_pos_args[1]
        elif "url" in call_kwargs:
            url_node = call_kwargs["url"]
    if url_node is None:
        return None
    return url_node, method_str, method_param_idx


def _find_wrapper_base_config(
    url_node: Node,
    src: bytes,
    rel_path: str,
    imap: ImportMap,
    index: RepoIndex,
    class_name: str = "",
    initial_base: str = "",
) -> str:
    if initial_base:
        return initial_base
    cfg_names, _ = index.resolve_config_scope(rel_path, imap, set())
    for sub in walk(url_node):
        if sub.type == "identifier":
            ident = node_text(sub, src)
            if ident in cfg_names:
                return ident
        elif (
            class_name
            and sub.type == "attribute"
            and node_text(sub.child_by_field_name("object"), src) == "self"
        ):
            attr_name = node_text(sub.child_by_field_name("attribute"), src)
            candidate = index.resolve_class_member(
                rel_path, class_name, attr_name, index.class_string_attrs_by_file
            )
            if candidate and candidate in cfg_names:
                return candidate
    return ""


def _find_url_param_idx(
    url_node: Node, params: list[str], src: bytes, *, skip_self: bool = False
) -> int | None:
    for param_idx, param_name in enumerate(params):
        if skip_self and param_name in ("self", "cls"):
            continue
        if contains_identifier(url_node, param_name, src):
            return param_idx
    return None


def _extract_forwarded_url_arg(call_node: Node, spec: HttpWrapperSpec) -> Node | None:
    call_pos_args, call_kwargs = call_args(call_node)
    if spec.url_param_idx < len(call_pos_args):
        return call_pos_args[spec.url_param_idx]
    return call_kwargs.get("url")


def _resolve_forwarded_method(
    callee_spec: HttpWrapperSpec,
    pos_args: list[Node],
    param_list: list[str],
    src: bytes,
) -> tuple[str, int | None]:
    method_str = callee_spec.method
    method_param_idx: int | None = None
    if callee_spec.method_param_idx is not None and callee_spec.method_param_idx < len(pos_args):
        method_arg = pos_args[callee_spec.method_param_idx]
        if method_arg.type == "identifier" and node_text(method_arg, src) in param_list:
            method_param_idx = param_list.index(node_text(method_arg, src))
        else:
            method_str = strip_quotes(node_text(method_arg, src)).upper() or method_str
    return method_str, method_param_idx


def _build_forwarded_wrapper_spec(
    call_node: Node,
    callee_spec: HttpWrapperSpec,
    wrapper_name: str,
    call_params: list[str],
    src: bytes,
) -> HttpWrapperSpec | None:
    url_arg = _extract_forwarded_url_arg(call_node, callee_spec)
    if url_arg is None:
        return None
    param_idx = _find_url_param_idx(url_arg, call_params, src)
    if param_idx is None:
        return None
    call_pos_args, _ = call_args(call_node)
    method_str, method_param_idx = _resolve_forwarded_method(
        callee_spec, call_pos_args, call_params, src
    )
    return HttpWrapperSpec(
        name=wrapper_name,
        method=method_str,
        method_param_idx=method_param_idx,
        url_param_idx=param_idx,
        base_config=callee_spec.base_config,
    )


def _extract_direct_method_wrapper(
    stmt: Node,
    rel_path: str,
    class_name: str,
    imap: ImportMap,
    src: bytes,
    index: RepoIndex,
) -> None:
    method_name = node_text(stmt.child_by_field_name("name"), src)
    raw_params = param_names(stmt, src)
    method_body = stmt.child_by_field_name("body")
    if method_body is None or not raw_params or raw_params[0] not in ("self", "cls"):
        return
    call_params = raw_params[1:]
    if not call_params:
        return
    for call_node in walk(method_body):
        if call_node.type != "call":
            continue
        callee_node = call_node.child_by_field_name("function")
        if callee_node is None or callee_node.type != "attribute":
            continue
        obj_text = node_text(callee_node.child_by_field_name("object"), src)
        attr_name = node_text(callee_node.child_by_field_name("attribute"), src)
        self_attr = obj_text.split(".", 1)[1] if obj_text.startswith("self.") else ""
        client_pair = (
            index.resolve_class_member(
                rel_path, class_name, self_attr, index.class_http_clients_by_file
            )
            if self_attr
            else None
        )
        if not (
            (obj_text in _HTTP_WRAPPER_LIBS or client_pair is not None)
            and attr_name in _HTTP_WRAPPER_METHODS
        ):
            continue
        parsed = _extract_http_call_spec(call_node, attr_name, call_params, src)
        if parsed is None:
            continue
        url_node, method_str, method_param_idx = parsed
        param_idx = _find_url_param_idx(url_node, call_params, src)
        if param_idx is not None:
            client_base = client_pair[0] if client_pair is not None else ""
            base_cfg = _find_wrapper_base_config(
                url_node, src, rel_path, imap, index, class_name, client_base
            )
            index.class_http_wrappers_by_file[(rel_path, class_name, method_name)] = (
                HttpWrapperSpec(
                    name=method_name,
                    method=method_str,
                    method_param_idx=method_param_idx,
                    url_param_idx=param_idx,
                    base_config=base_cfg,
                )
            )


def _index_direct_class_wrappers(
    raw_classes: list[tuple[str, Node, bytes, list[str]]], index: RepoIndex
) -> None:
    for rel_path, cls_node, src, _bases in raw_classes:
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        class_name = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type == "function_definition":
                _extract_direct_method_wrapper(stmt, rel_path, class_name, imap, src, index)


def _try_forward_class_wrapper(
    stmt: Node,
    rel_path: str,
    class_name: str,
    src: bytes,
    index: RepoIndex,
) -> bool:
    if stmt.type != "function_definition":
        return False
    method_name = node_text(stmt.child_by_field_name("name"), src)
    if (rel_path, class_name, method_name) in index.class_http_wrappers_by_file:
        return False
    raw_params = param_names(stmt, src)
    method_body = stmt.child_by_field_name("body")
    if method_body is None or not raw_params or raw_params[0] not in ("self", "cls"):
        return False
    call_params = raw_params[1:]
    for call_node in walk(method_body):
        if call_node.type != "call":
            continue
        callee_node = call_node.child_by_field_name("function")
        if callee_node is None or callee_node.type != "attribute":
            continue
        if node_text(callee_node.child_by_field_name("object"), src) != "self":
            continue
        callee_name = node_text(callee_node.child_by_field_name("attribute"), src)
        wrapper_spec = index.resolve_class_member(
            rel_path, class_name, callee_name, index.class_http_wrappers_by_file
        )
        if wrapper_spec is None:
            continue
        forwarded = _build_forwarded_wrapper_spec(
            call_node, wrapper_spec, method_name, call_params, src
        )
        if forwarded is not None:
            index.class_http_wrappers_by_file[(rel_path, class_name, method_name)] = forwarded
            return True
    return False


def index_class_http_wrappers(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    index: RepoIndex,
) -> None:
    """Index class-level HTTP wrapper methods (e.g. self._request) via fixed-point closure."""
    _index_direct_class_wrappers(raw_classes, index)
    if not index.class_http_wrappers_by_file:
        return
    # Each pass only adds unseen methods, so this loop always terminates
    while True:
        added = False
        for rel_path, cls_node, src, _bases in raw_classes:
            class_name = node_text(cls_node.child_by_field_name("name"), src)
            body = cls_node.child_by_field_name("body")
            if body is None:
                continue
            for stmt in body.named_children:
                if _try_forward_class_wrapper(stmt, rel_path, class_name, src, index):
                    added = True
        if not added:
            break


def _index_direct_module_wrappers(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        if not any(imap.has_package(lib) for lib in _HTTP_WRAPPER_LIBS):
            continue
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = node_text(node.child_by_field_name("name"), src)
            raw_params = param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None or not raw_params or raw_params[0] in ("self", "cls"):
                continue
            for call_node in walk(body):
                if call_node.type != "call":
                    continue
                callee_node = call_node.child_by_field_name("function")
                if callee_node is None or callee_node.type != "attribute":
                    continue
                obj_text = node_text(callee_node.child_by_field_name("object"), src)
                attr_name = node_text(callee_node.child_by_field_name("attribute"), src)
                if obj_text in _HTTP_WRAPPER_LIBS and attr_name in _HTTP_WRAPPER_METHODS:
                    parsed = _extract_http_call_spec(call_node, attr_name, raw_params, src)
                    if parsed is None:
                        continue
                    url_node, method_str, method_param_idx = parsed
                    param_idx = _find_url_param_idx(url_node, raw_params, src, skip_self=True)
                    if param_idx is not None:
                        base_cfg = _find_wrapper_base_config(url_node, src, rel_path, imap, index)
                        index.http_wrappers_by_file[(rel_path, fn_name)] = HttpWrapperSpec(
                            name=fn_name,
                            method=method_str,
                            method_param_idx=method_param_idx,
                            url_param_idx=param_idx,
                            base_config=base_cfg,
                        )


def index_module_http_wrappers(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    """Index module-level HTTP wrapper functions via fixed-point closure."""
    _index_direct_module_wrappers(trees, index)
    if not index.http_wrappers_by_file:
        return
    while True:
        added = False
        for rel_path, (src, tree) in trees.items():
            imap = index.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
            for node in walk(tree.root_node):
                if node.type != "function_definition":
                    continue
                fn_name = node_text(node.child_by_field_name("name"), src)
                if (rel_path, fn_name) in index.http_wrappers_by_file:
                    continue
                raw_params = param_names(node, src)
                body = node.child_by_field_name("body")
                if body is None or not raw_params or raw_params[0] in ("self", "cls"):
                    continue
                for call_node in walk(body):
                    if call_node.type != "call":
                        continue
                    callee_ref = node_text(call_node.child_by_field_name("function"), src)
                    hit = index.resolve_from_map(
                        rel_path, callee_ref, index.http_wrappers_by_file, imap
                    )
                    if hit is None:
                        continue
                    wrapper_spec = hit[1]
                    forwarded = _build_forwarded_wrapper_spec(
                        call_node, wrapper_spec, fn_name, raw_params, src
                    )
                    if forwarded is None:
                        continue
                    index.http_wrappers_by_file[(rel_path, fn_name)] = forwarded
                    added = True
                    break
        if not added:
            break
