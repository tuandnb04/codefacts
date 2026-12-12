"""Class-level and module-level HTTP wrapper indexing with multi-hop closure."""

from __future__ import annotations

import re

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    call_args,
    node_text,
    parse_imports,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing.models import (
    HttpWrapperSpec,
    RepoIndex,
    param_names,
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
    url_text: str,
    idx: RepoIndex,
    class_name: str = "",
    initial_base: str = "",
) -> str:
    if initial_base:
        return initial_base
    for config_name in idx.config_names:
        if re.search(rf"\b{re.escape(config_name)}\b", url_text):
            return config_name
    if class_name:
        for attr_match in re.finditer(r"self\.([A-Za-z_][A-Za-z0-9_]*)", url_text):
            candidate = idx.class_string_attrs.get((class_name, attr_match.group(1)), "")
            if candidate in idx.config_names:
                return candidate
    return ""


def _resolve_forwarded_method(
    callee_spec: HttpWrapperSpec,
    call_pos_args: list[Node],
    param_list: list[str],
    src: bytes,
) -> tuple[str, int | None]:
    method_str = callee_spec.method
    method_param_idx: int | None = None
    if (
        callee_spec.method_param_idx is not None
        and callee_spec.method_param_idx < len(call_pos_args)
    ):
        method_arg = call_pos_args[callee_spec.method_param_idx]
        if method_arg.type == "identifier" and node_text(method_arg, src) in param_list:
            method_param_idx = param_list.index(node_text(method_arg, src))
        else:
            method_str = strip_quotes(node_text(method_arg, src)).upper() or method_str
    return method_str, method_param_idx


def index_class_http_wrappers(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    idx: RepoIndex,
) -> None:
    """Index class-level HTTP wrapper methods (e.g. self._request) with 3-hop closure."""
    for _rel_path, cls_node, src, _bases in raw_classes:
        class_name = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type != "function_definition":
                continue
            method_name = node_text(stmt.child_by_field_name("name"), src)
            raw_params = param_names(stmt, src)
            method_body = stmt.child_by_field_name("body")
            if method_body is None or not raw_params or raw_params[0] not in ("self", "cls"):
                continue
            call_params = raw_params[1:]
            if not call_params:
                continue
            for call_node in walk(method_body):
                if call_node.type != "call":
                    continue
                callee_node = call_node.child_by_field_name("function")
                if callee_node is None or callee_node.type != "attribute":
                    continue
                obj_text = node_text(callee_node.child_by_field_name("object"), src)
                attr_name = node_text(callee_node.child_by_field_name("attribute"), src)
                is_self_client = (
                    obj_text.startswith("self.")
                    and (class_name, obj_text.split(".", 1)[1]) in idx.class_http_clients
                )
                if not (
                    (obj_text in _HTTP_WRAPPER_LIBS or is_self_client)
                    and attr_name in _HTTP_WRAPPER_METHODS
                ):
                    continue
                parsed = _extract_http_call_spec(call_node, attr_name, call_params, src)
                if parsed is None:
                    continue
                url_node, method_str, method_param_idx = parsed
                url_text = node_text(url_node, src)
                for param_idx, param_name in enumerate(call_params):
                    if not re.search(rf"\b{re.escape(param_name)}\b", url_text):
                        continue
                    client_base = (
                        idx.class_http_clients[(class_name, obj_text.split(".", 1)[1])][0]
                        if is_self_client
                        else ""
                    )
                    base_cfg = _find_wrapper_base_config(url_text, idx, class_name, client_base)
                    idx.class_http_wrappers[(class_name, method_name)] = HttpWrapperSpec(
                        name=method_name,
                        method=method_str,
                        method_param_idx=method_param_idx,
                        url_param_idx=param_idx,
                        base_config=base_cfg,
                    )
                    break

    if not idx.class_http_wrappers:
        return
    # Bounded 3-hop closure covers multi-layer client wrappers without risking cycles.
    for _ in range(3):
        added = False
        for _rel_path, cls_node, src, _bases in raw_classes:
            class_name = node_text(cls_node.child_by_field_name("name"), src)
            body = cls_node.child_by_field_name("body")
            if body is None:
                continue
            for stmt in body.named_children:
                if stmt.type != "function_definition":
                    continue
                method_name = node_text(stmt.child_by_field_name("name"), src)
                if (class_name, method_name) in idx.class_http_wrappers:
                    continue
                raw_params = param_names(stmt, src)
                method_body = stmt.child_by_field_name("body")
                if method_body is None or not raw_params or raw_params[0] not in ("self", "cls"):
                    continue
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
                    if (class_name, callee_name) not in idx.class_http_wrappers:
                        continue
                    wrapper_spec = idx.class_http_wrappers[(class_name, callee_name)]
                    call_pos_args, call_kwargs = call_args(call_node)
                    url_arg = (
                        call_pos_args[wrapper_spec.url_param_idx]
                        if wrapper_spec.url_param_idx < len(call_pos_args)
                        else call_kwargs.get("url")
                    )
                    if url_arg is None:
                        continue
                    url_text = node_text(url_arg, src)
                    for param_idx, param_name in enumerate(call_params):
                        if not re.search(rf"\b{re.escape(param_name)}\b", url_text):
                            continue
                        method_str, method_param_idx = _resolve_forwarded_method(
                            wrapper_spec, call_pos_args, call_params, src
                        )
                        idx.class_http_wrappers[(class_name, method_name)] = HttpWrapperSpec(
                            name=method_name,
                            method=method_str,
                            method_param_idx=method_param_idx,
                            url_param_idx=param_idx,
                            base_config=wrapper_spec.base_config,
                        )
                        added = True
                        break
        if not added:
            break


def index_module_http_wrappers(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Index module-level HTTP wrapper functions (single-hop and 4-hop closure)."""
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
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
                    url_text = node_text(url_node, src)
                    for param_idx, param_name in enumerate(raw_params):
                        if param_name in ("self", "cls"):
                            continue
                        if re.search(rf"\b{re.escape(param_name)}\b", url_text):
                            base_cfg = _find_wrapper_base_config(url_text, idx)
                            idx.http_wrappers[fn_name] = HttpWrapperSpec(
                                name=fn_name,
                                method=method_str,
                                method_param_idx=method_param_idx,
                                url_param_idx=param_idx,
                                base_config=base_cfg,
                            )
                            break

    if not idx.http_wrappers:
        return
    for _ in range(4):
        added = False
        for _rel_path, (src, tree) in trees.items():
            for node in walk(tree.root_node):
                if node.type != "function_definition":
                    continue
                fn_name = node_text(node.child_by_field_name("name"), src)
                if fn_name in idx.http_wrappers:
                    continue
                raw_params = param_names(node, src)
                body = node.child_by_field_name("body")
                if body is None or not raw_params or raw_params[0] in ("self", "cls"):
                    continue
                for call_node in walk(body):
                    if call_node.type != "call":
                        continue
                    callee = node_text(call_node.child_by_field_name("function"), src).split(".")[
                        -1
                    ]
                    if callee not in idx.http_wrappers:
                        continue
                    wrapper_spec = idx.http_wrappers[callee]
                    call_pos_args, call_kwargs = call_args(call_node)
                    url_arg = (
                        call_pos_args[wrapper_spec.url_param_idx]
                        if wrapper_spec.url_param_idx < len(call_pos_args)
                        else call_kwargs.get("url")
                    )
                    if url_arg is None:
                        continue
                    url_text = node_text(url_arg, src)
                    for param_idx, param_name in enumerate(raw_params):
                        if not re.search(rf"\b{re.escape(param_name)}\b", url_text):
                            continue
                        method_str, method_param_idx = _resolve_forwarded_method(
                            wrapper_spec, call_pos_args, raw_params, src
                        )
                        idx.http_wrappers[fn_name] = HttpWrapperSpec(
                            name=fn_name,
                            method=method_str,
                            method_param_idx=method_param_idx,
                            url_param_idx=param_idx,
                            base_config=wrapper_spec.base_config,
                        )
                        added = True
                        break
        if not added:
            break
