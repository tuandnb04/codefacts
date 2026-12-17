"""Transitive indexing of Python HTTP wrapper functions and methods."""

from collections.abc import Callable
from dataclasses import dataclass

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    ScopeCache,
    attr_parts,
    call_args,
    callee_text,
    contains_identifier,
    enclosing_class_name,
    enclosing_function,
    field_text,
    is_outermost_chain_call,
    node_text,
    param_names,
    parse_imports,
    quoted_text,
    unwind_call_chain,
    unwrap_await,
    unwrap_decorated,
    walk,
    walk_scope,
)
from codefacts.languages.python.constants import HTTP_WRAPPER_LIBS
from codefacts.languages.python.indexing.models import HttpWrapperSpec, RepoIndex
from codefacts.languages.python.patterns import (
    direct_http_func_method,
    extract_http_method_and_url,
    is_http_lib_module,
)
from codefacts.ts_utils import HTTP_METHODS


def resolve_receiver_class(
    root: Node,
    root_text: str,
    rel_path: str,
    cls_name: str,
    scope: FunctionScope,
    imap: ImportMap,
    index: RepoIndex,
    src: bytes,
) -> tuple[str, str] | None:
    """Resolve an instance/class receiver to (defining_file, class_name)."""
    if root_text == "self" and cls_name:
        return (rel_path, cls_name)
    if root.type == "call":
        return index.resolve_class_target(rel_path, callee_text(root, src), imap, dotted=True)
    if root_text.startswith("self.") and cls_name:
        attr_type = index.resolve_class_member(
            rel_path, cls_name, root_text.split(".", 1)[1], index.class_attr_types_by_file
        )
        if attr_type:
            return index.resolve_class_target(rel_path, attr_type, imap, dotted=True)
    param_type = scope.param_types.get(root_text, "")
    if param_type:
        hit = index.resolve_class_target(rel_path, param_type, imap, dotted=True)
        if hit is not None:
            return hit
    for raw_rhs in reversed(scope.var_exprs.get(root_text, ())):
        rhs = unwrap_await(raw_rhs)
        if rhs is not None and rhs.type == "call":
            hit = index.resolve_class_target(rel_path, callee_text(rhs, src), imap, dotted=True)
            if hit is not None:
                return hit
    return index.resolve_class_target(rel_path, root_text, imap, dotted=True)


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
        elif class_name and sub.type == "attribute" and field_text(sub, "object", src) == "self":
            attr_name = field_text(sub, "attribute", src)
            candidate = index.resolve_class_member(
                rel_path, class_name, attr_name, index.class_string_attrs_by_file
            )
            if candidate and candidate in cfg_names:
                return candidate
    return ""


def _find_url_param_idx(url_node: Node, params: list[str], src: bytes) -> int | None:
    for param_idx, param_name in enumerate(params):
        if contains_identifier(url_node, param_name, src):
            return param_idx
    return None


def _build_forwarded_wrapper_spec(
    call_node: Node,
    callee_spec: HttpWrapperSpec,
    call_params: list[str],
    src: bytes,
) -> HttpWrapperSpec | None:
    call_pos_args, call_kwargs = call_args(call_node)
    url_arg = (
        call_pos_args[callee_spec.url_param_idx]
        if callee_spec.url_param_idx < len(call_pos_args)
        else (
            (call_kwargs.get(callee_spec.url_param_name) if callee_spec.url_param_name else None)
            or call_kwargs.get("url")
        )
    )
    if url_arg is None:
        return None
    param_idx = _find_url_param_idx(url_arg, call_params, src)
    if param_idx is None:
        return None

    method_str = callee_spec.method
    method_param_idx: int | None = None
    if callee_spec.method_param_idx is not None:
        method_arg = (
            call_pos_args[callee_spec.method_param_idx]
            if callee_spec.method_param_idx < len(call_pos_args)
            else (
                (
                    call_kwargs.get(callee_spec.method_param_name)
                    if callee_spec.method_param_name
                    else None
                )
                or call_kwargs.get("method")
            )
        )
        if method_arg is not None:
            if method_arg.type == "identifier" and node_text(method_arg, src) in call_params:
                method_param_idx = call_params.index(node_text(method_arg, src))
            else:
                method_str = quoted_text(method_arg, src).upper() or method_str
    return HttpWrapperSpec(
        method=method_str,
        method_param_idx=method_param_idx,
        url_param_idx=param_idx,
        base_config=callee_spec.base_config,
        method_param_name=call_params[method_param_idx] if method_param_idx is not None else "",
        url_param_name=call_params[param_idx],
        base_prefix=callee_spec.base_prefix,
    )


@dataclass(frozen=True, slots=True)
class _WrapperEntry[K]:
    key: K
    params: list[str]
    calls: list[Node]
    rel_path: str
    src: bytes
    imap: ImportMap
    class_name: str = ""
    scan_direct: bool = True


def _index_http_wrappers[K](
    entries: list[_WrapperEntry[K]],
    out: dict[K, HttpWrapperSpec],
    index: RepoIndex,
    *,
    resolve_callee: Callable[[str, ImportMap, str, bytes, Node], HttpWrapperSpec | None],
) -> None:
    for entry in entries:
        if not entry.scan_direct:
            continue
        for call_node in entry.calls:
            callee_node = call_node.child_by_field_name("function")
            if callee_node is None:
                continue
            client_pair: tuple[str, str] | None = None
            if callee_node.type == "identifier":
                attr_name = (
                    direct_http_func_method(node_text(callee_node, entry.src), entry.imap) or ""
                )
                if not attr_name:
                    continue
            elif callee_node.type == "attribute":
                obj_text, attr_name = attr_parts(callee_node, entry.src)
                if attr_name not in HTTP_METHODS:
                    continue
                self_attr = (
                    obj_text.split(".", 1)[1]
                    if entry.class_name and obj_text.startswith("self.")
                    else ""
                )
                client_pair = (
                    index.resolve_class_member(
                        entry.rel_path,
                        entry.class_name,
                        self_attr,
                        index.outbound.class_http_clients_by_file,
                    )
                    if self_attr
                    else None
                )
                if (
                    not is_http_lib_module(obj_text, entry.imap, libs=HTTP_WRAPPER_LIBS)
                    and client_pair is None
                ):
                    continue
            else:
                continue
            pos_args, kw_args = call_args(call_node)
            url_node, method_str, method_param_idx = extract_http_method_and_url(
                attr_name, pos_args, kw_args, entry.src, params=entry.params
            )
            if url_node is None:
                continue
            param_idx = _find_url_param_idx(url_node, entry.params, entry.src)
            if param_idx is None:
                continue
            client_base = client_pair[0] if client_pair is not None else ""
            client_pfx = client_pair[1] if client_pair is not None else ""
            base_cfg = _find_wrapper_base_config(
                url_node,
                entry.src,
                entry.rel_path,
                entry.imap,
                index,
                entry.class_name,
                client_base,
            )
            out[entry.key] = HttpWrapperSpec(
                method=method_str,
                method_param_idx=method_param_idx,
                url_param_idx=param_idx,
                base_config=base_cfg,
                method_param_name=(
                    entry.params[method_param_idx] if method_param_idx is not None else ""
                ),
                url_param_name=entry.params[param_idx],
                base_prefix=client_pfx,
            )

    if not out:
        return
    # Propagate wrapper specs transitively until a pass adds nothing new.
    while True:
        added = False
        for entry in entries:
            if entry.key in out:
                continue
            for call_node in entry.calls:
                callee_spec = resolve_callee(
                    entry.rel_path, entry.imap, entry.class_name, entry.src, call_node
                )
                if callee_spec is None:
                    continue
                forwarded = _build_forwarded_wrapper_spec(
                    call_node, callee_spec, entry.params, entry.src
                )
                if forwarded is not None:
                    out[entry.key] = forwarded
                    added = True
                    break
        if not added:
            break


def _collect_class_wrapper_entries(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    index: RepoIndex,
) -> list[_WrapperEntry[tuple[str, str, str]]]:
    class_entries: list[_WrapperEntry[tuple[str, str, str]]] = []
    for rel_path, cls_node, src, _bases in raw_classes:
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        class_name = field_text(cls_node, "name", src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            target = unwrap_decorated(stmt)
            if target.type != "function_definition":
                continue
            method_name = field_text(target, "name", src)
            raw_params = param_names(target, src)
            method_body = target.child_by_field_name("body")
            if method_body is None or not raw_params or raw_params[0] not in ("self", "cls"):
                continue
            call_params = raw_params[1:]
            if not call_params:
                continue
            calls = [n for n in walk_scope(method_body) if n.type == "call"]
            class_entries.append(
                _WrapperEntry(
                    key=(rel_path, class_name, method_name),
                    params=call_params,
                    calls=calls,
                    rel_path=rel_path,
                    src=src,
                    imap=imap,
                    class_name=class_name,
                )
            )
    return class_entries


def _collect_module_wrapper_entries(
    trees: dict[str, tuple[bytes, Tree]],
    index: RepoIndex,
) -> list[_WrapperEntry[tuple[str, str]]]:
    mod_entries: list[_WrapperEntry[tuple[str, str]]] = []
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        scan_direct = imap.has_any_package(HTTP_WRAPPER_LIBS)
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = field_text(node, "name", src)
            raw_params = param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None or not raw_params or raw_params[0] in ("self", "cls"):
                continue
            calls = [n for n in walk_scope(body) if n.type == "call"]
            mod_entries.append(
                _WrapperEntry(
                    key=(rel_path, fn_name),
                    params=raw_params,
                    calls=calls,
                    rel_path=rel_path,
                    src=src,
                    imap=imap,
                    scan_direct=scan_direct,
                )
            )
    return mod_entries


def _record_called_http_wrappers(
    trees: dict[str, tuple[bytes, Tree]],
    index: RepoIndex,
) -> None:
    # Track wrappers with in-repo callers so their forwarded URL param does not emit
    # redundant unresolved entries inside the wrapper body itself.
    cls_wrapper_methods = {m for (_, _, m) in index.outbound.class_http_wrappers_by_file}
    if not index.outbound.http_wrappers_by_file and not cls_wrapper_methods:
        return
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        scopes: ScopeCache | None = None
        for node in walk(tree.root_node):
            if not is_outermost_chain_call(node):
                continue
            root, steps = unwind_call_chain(node, src)
            if not steps:
                if index.outbound.http_wrappers_by_file:
                    fn_ref = callee_text(node, src)
                    hit = index.resolve_from_map(
                        rel_path, fn_ref, index.outbound.http_wrappers_by_file, imap
                    )
                    if hit is not None:
                        caller_fn = enclosing_function(node, src).split(".")[-1]
                        if hit[0] != (rel_path, caller_fn):
                            index.outbound.called_http_wrappers.add(hit[0])
                continue
            if steps[0][0] not in cls_wrapper_methods:
                continue
            if scopes is None:
                scopes = ScopeCache(tree, src, {})
            cls_name = enclosing_class_name(node, src)
            caller_fn = enclosing_function(node, src).split(".")[-1]
            cls_key = resolve_receiver_class(
                root,
                node_text(root, src),
                rel_path,
                cls_name,
                scopes.get(node),
                imap,
                index,
                src,
            )
            if cls_key is None:
                continue
            for base_rel, base_cls in index.iter_class_mro(cls_key[0], cls_key[1]):
                w_key = (base_rel, base_cls, steps[0][0])
                if w_key in index.outbound.class_http_wrappers_by_file:
                    if w_key != (rel_path, cls_name, caller_fn):
                        index.outbound.called_class_http_wrappers.add(w_key)
                    break


def index_http_wrappers(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    trees: dict[str, tuple[bytes, Tree]],
    index: RepoIndex,
) -> None:
    """Index class-level and module-level HTTP wrapper functions via transitive closure."""
    class_entries = _collect_class_wrapper_entries(raw_classes, index)

    def _resolve_self_callee(
        rel_path: str, _imap: ImportMap, class_name: str, src: bytes, call_node: Node
    ) -> HttpWrapperSpec | None:
        callee_node = call_node.child_by_field_name("function")
        if (
            callee_node is None
            or callee_node.type != "attribute"
            or field_text(callee_node, "object", src) != "self"
        ):
            return None
        callee_name = field_text(callee_node, "attribute", src)
        return index.resolve_class_member(
            rel_path, class_name, callee_name, index.outbound.class_http_wrappers_by_file
        )

    _index_http_wrappers(
        class_entries,
        index.outbound.class_http_wrappers_by_file,
        index,
        resolve_callee=_resolve_self_callee,
    )

    mod_entries = _collect_module_wrapper_entries(trees, index)

    def _resolve_mod_callee(
        rel_path: str, imap: ImportMap, _class_name: str, src: bytes, call_node: Node
    ) -> HttpWrapperSpec | None:
        callee_ref = callee_text(call_node, src)
        hit = index.resolve_from_map(
            rel_path, callee_ref, index.outbound.http_wrappers_by_file, imap
        )
        return hit[1] if hit is not None else None

    _index_http_wrappers(
        mod_entries,
        index.outbound.http_wrappers_by_file,
        index,
        resolve_callee=_resolve_mod_callee,
    )

    _record_called_http_wrappers(trees, index)
