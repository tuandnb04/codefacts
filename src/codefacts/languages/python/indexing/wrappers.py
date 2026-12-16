"""Function/class wrapper, SDK factory, SQL builder, and SDK parameter indexing."""

from __future__ import annotations

import re
from collections import ChainMap

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    collect_scope,
    enclosing_class_name,
    eval_string_expr,
    iter_dict_literal_entries,
    node_text,
    param_names,
    parse_imports,
    strip_quotes,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.client_specs import is_http_client_ctor
from codefacts.languages.python.indexing.models import (
    DispatchWrapperSpec,
    EnvWrapperSpec,
    LogFieldTemplate,
    RepoIndex,
    SdkFactorySpec,
)
from codefacts.registry import SdkSpec, get_sdk_specs

_DJANGO_TERMINAL_OPS = frozenset(
    {
        "create",
        "bulk_create",
        "update",
        "bulk_update",
        "delete",
        "get",
        "get_or_create",
        "update_or_create",
        "first",
        "last",
        "exists",
        "count",
        "aggregate",
        "in_bulk",
        "earliest",
        "latest",
        "values_list",
        "values",
    }
)
_LOGGER_FACTORY_CALLS = frozenset({"getLogger", "get_logger", "get_task_logger"})
_LOGGER_MODS = ("logging", "structlog", "loguru")


def _index_env_wrapper(
    rel_path: str,
    fn_name: str,
    param_list: list[str],
    body: Node,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> None:
    if not param_list:
        return
    valid_params = {p for p in param_list if p not in ("self", "cls")}
    if not valid_params:
        return
    matched_param: str | None = None
    for sub in walk(body):
        if sub.type == "call":
            fn_text = node_text(sub.child_by_field_name("function"), src)
            is_env_call = fn_text in ("os.getenv", "os.environ.get") or (
                imap.symbols.get(fn_text) == ("os", "getenv")
            )
            if is_env_call:
                pos_args, _ = call_args(sub)
                if pos_args and pos_args[0].type == "identifier":
                    cand = node_text(pos_args[0], src)
                    if cand in valid_params:
                        matched_param = cand
                        break
        elif sub.type == "subscript":
            target_text = node_text(sub.child_by_field_name("value"), src)
            key_node = sub.child_by_field_name("subscript")
            if (
                target_text == "os.environ" or imap.symbols.get(target_text) == ("os", "environ")
            ) and key_node is not None and key_node.type == "identifier":
                cand = node_text(key_node, src)
                if cand in valid_params:
                    matched_param = cand
                    break
    if matched_param is None:
        return
    param_idx = param_list.index(matched_param)
    default_idx = (
        param_idx + 1
        if param_idx + 1 < len(param_list) and "default" in param_list[param_idx + 1]
        else None
    )
    idx.env_wrappers_by_file[(rel_path, fn_name)] = EnvWrapperSpec(
        name=fn_name,
        var_param_idx=param_idx,
        var_param_name=matched_param,
        default_param_idx=default_idx,
        default_param_name=param_list[default_idx] if default_idx is not None else None,
    )


def _index_dispatch_wrapper(
    rel_path: str,
    fn_name: str,
    param_list: list[str],
    body: Node,
    active_specs: dict[str, SdkSpec],
    src: bytes,
    idx: RepoIndex,
) -> None:
    dispatch_methods = {
        m for spec in active_specs.values() for m in spec.dispatch_methods
    }
    for call_node in walk(body):
        if call_node.type != "call":
            continue
        callee_node = call_node.child_by_field_name("function")
        if callee_node is not None and callee_node.type == "call":
            inner_fn = node_text(callee_node.child_by_field_name("function"), src)
            if inner_fn == "getattr":
                getattr_pos, _ = call_args(callee_node)
                if len(getattr_pos) >= 2:
                    obj_text = node_text(getattr_pos[0], src)
                    method_text = node_text(getattr_pos[1], src)
                    if obj_text in param_list and method_text in param_list:
                        idx.dispatch_wrappers_by_file[(rel_path, fn_name)] = DispatchWrapperSpec(
                            name=fn_name,
                            obj_param_idx=param_list.index(obj_text),
                            method_param_idx=param_list.index(method_text),
                        )
        elif dispatch_methods and callee_node is not None and callee_node.type == "attribute":
            attr_name = node_text(callee_node.child_by_field_name("attribute"), src)
            obj_name = node_text(callee_node.child_by_field_name("object"), src)
            if attr_name in dispatch_methods and obj_name in param_list:
                call_pos, _ = call_args(call_node)
                if call_pos and call_pos[0].type == "identifier":
                    endpoint_text = node_text(call_pos[0], src)
                    if endpoint_text in param_list:
                        idx.dispatch_wrappers_by_file[(rel_path, fn_name)] = DispatchWrapperSpec(
                            name=fn_name,
                            obj_param_idx=param_list.index(obj_name),
                            method_param_idx=param_list.index(endpoint_text),
                        )


def _index_logger_factory(
    rel_path: str,
    fn_name: str,
    body: Node,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> None:
    if not any(imap.has_package(m) for m in _LOGGER_MODS):
        return
    for sub in walk(body):
        if sub.type != "call":
            continue
        callee_short = node_text(sub.child_by_field_name("function"), src).split(".")[-1]
        if callee_short in _LOGGER_FACTORY_CALLS:
            idx.logger_factories_by_file[(rel_path, fn_name)] = True
            return


def _extract_dict_log_templates(dict_node: Node, src: bytes) -> list[LogFieldTemplate]:
    templates: list[LogFieldTemplate] = []
    for full_k, value_node in iter_dict_literal_entries(dict_node, src):
        if value_node.type == "attribute":
            obj_name = node_text(value_node.child_by_field_name("object"), src).split(".")[-1]
            attr_name = node_text(value_node.child_by_field_name("attribute"), src)
            templates.append(LogFieldTemplate(name=full_k, obj_hint=obj_name, attr_name=attr_name))
        else:
            templates.append(LogFieldTemplate(name=full_k, obj_hint="", attr_name=""))
    return templates


def _resolve_factory_hint(spec: SdkFactorySpec, pos_args: list[Node], src: bytes) -> str:
    if (
        not spec.service_hint
        and spec.service_param_idx is not None
        and spec.service_param_idx < len(pos_args)
        and pos_args[spec.service_param_idx].type == "string"
    ):
        return strip_quotes(node_text(pos_args[spec.service_param_idx], src))
    return spec.service_hint


def resolve_direct_sdk_factory(
    call_node: Node,
    rel_path: str,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> tuple[str, str] | None:
    """Resolve `factory(...)` against scoped Pass 1 `sdk_factories_by_file`."""
    callee_name = node_text(call_node.child_by_field_name("function"), src)
    hit = idx.resolve_from_map(rel_path, callee_name, idx.sdk_factories_by_file, imap)
    if hit is None:
        return None
    factory_spec = hit[1]
    pos_args, _ = call_args(call_node)
    return factory_spec.sdk_name, _resolve_factory_hint(factory_spec, pos_args, src)


def resolve_chained_sdk_factory(
    call_node: Node,
    rel_path: str,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> tuple[str, str] | None:
    """Resolve `factory(...).resource(...)` chains against scoped Pass 1 `sdk_factories_by_file`."""
    root_expr, root_steps = unwind_call_chain(call_node, src)
    if root_expr.type != "call" or not root_steps:
        return None
    root_fn = node_text(root_expr.child_by_field_name("function"), src)
    hit = idx.resolve_from_map(rel_path, root_fn, idx.sdk_factories_by_file, imap)
    if hit is None:
        return None
    factory_spec = hit[1]
    root_pos_args, _ = call_args(root_expr)
    hint = _resolve_factory_hint(factory_spec, root_pos_args, src)
    step_str = ".".join(step[0] for step in root_steps)
    return factory_spec.sdk_name, f"{hint}.{step_str}" if hint else step_str


def _match_sdk_factory(
    rhs_node: Node,
    active_specs: dict[str, SdkSpec],
    src: bytes,
) -> str | None:
    callee_name = node_text(rhs_node.child_by_field_name("function"), src)
    callee_short = callee_name.split(".")[-1]
    for sdk_name, sdk_spec in active_specs.items():
        if (
            callee_short in sdk_spec.client_classes
            or callee_name in sdk_spec.factory_funcs
            or callee_short in sdk_spec.factory_funcs
        ):
            return sdk_name
    return None


def _find_assigned_rhs(body: Node, var_name: str, src: bytes) -> Node | None:
    for body_stmt in body.named_children:
        if body_stmt.type != "expression_statement" or not body_stmt.named_children:
            continue
        expr_stmt = body_stmt.named_children[0]
        if (
            expr_stmt.type == "assignment"
            and node_text(expr_stmt.child_by_field_name("left"), src) == var_name
        ):
            return expr_stmt.child_by_field_name("right")
    return None


def _extract_django_qs_factory_model(
    ret_val: Node, rel_path: str, imap: ImportMap, src: bytes, idx: RepoIndex
) -> tuple[str, str] | None:
    root, steps = unwind_call_chain(ret_val, src)
    if (
        not steps
        or root.type != "attribute"
        or node_text(root.child_by_field_name("attribute"), src) != "objects"
        or any(step[0] in _DJANGO_TERMINAL_OPS for step in steps)
    ):
        return None
    model_ref = node_text(root.child_by_field_name("object"), src).strip()
    model_info = idx.resolve_django_model(model_ref, rel_path, imap)
    if model_info is None:
        return None
    return (model_info.rel_path, model_info.name)


def _index_return_artifacts(
    rel_path: str,
    file_consts: ChainMap[str, str],
    fn_node: Node,
    fn_name: str,
    param_list: list[str],
    body: Node,
    active_specs: dict[str, SdkSpec],
    is_method: bool,
    cls_scope_name: str,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> None:
    returns = [ret for ret in walk(body) if ret.type == "return_statement" and ret.named_children]
    if not returns:
        return
    scope_consts: ChainMap[str, str] | None = None

    for ret in returns:
        ret_val = ret.named_children[0]
        if ret_val.type == "call":
            qs_model_key = _extract_django_qs_factory_model(ret_val, rel_path, imap, src, idx)
            if qs_model_key is not None:
                if is_method and cls_scope_name:
                    idx.class_qs_factories_by_file.setdefault(
                        (rel_path, cls_scope_name, fn_name), qs_model_key
                    )
                else:
                    idx.qs_factories_by_file.setdefault((rel_path, fn_name), qs_model_key)

        if ret_val.type in (
            "string",
            "concatenated_string",
            "binary_operator",
            "identifier",
            "parenthesized_expression",
        ):
            if scope_consts is None:
                fn_scope = collect_scope(fn_node, src, file_consts)
                scope_consts = ChainMap(fn_scope.var_strings, file_consts)
            sql_val = eval_string_expr(ret_val, src, scope_consts)
            if sql_val and re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", sql_val, re.IGNORECASE):
                idx.sql_builders_by_file[(rel_path, fn_name)] = sql_val

        if ret_val.type == "dictionary":
            templates = _extract_dict_log_templates(ret_val, src)
            if templates:
                idx.log_helpers_by_file[(rel_path, fn_name)] = templates
            continue

        if ret_val.type == "identifier":
            rhs_node = _find_assigned_rhs(body, node_text(ret_val, src), src)
            if rhs_node is not None and rhs_node.type == "dictionary":
                templates = _extract_dict_log_templates(rhs_node, src)
                if templates:
                    idx.log_helpers_by_file[(rel_path, fn_name)] = templates
            elif rhs_node is not None and rhs_node.type == "call" and active_specs:
                matched_sdk = _match_sdk_factory(rhs_node, active_specs, src)
                if matched_sdk:
                    idx.sdk_factories_by_file[(rel_path, fn_name)] = SdkFactorySpec(
                        sdk_name=matched_sdk
                    )
            continue

        if ret_val.type in ("tuple", "expression_list") and active_specs:
            for elem in ret_val.named_children:
                if elem.type != "identifier":
                    continue
                rhs_node = _find_assigned_rhs(body, node_text(elem, src), src)
                if rhs_node is not None and rhs_node.type == "call":
                    matched_sdk = _match_sdk_factory(rhs_node, active_specs, src)
                    if matched_sdk:
                        idx.sdk_factories_by_file[(rel_path, fn_name)] = SdkFactorySpec(
                            sdk_name=matched_sdk
                        )
                        break

        ret_calls = (
            [ret_val]
            if ret_val.type == "call"
            else [
                child
                for child in ret_val.named_children
                if child.type == "call" and ret_val.type in ("tuple", "expression_list")
            ]
        )
        for ret_call in ret_calls:
            if not active_specs:
                break
            matched_sdk = _match_sdk_factory(ret_call, active_specs, src)
            if not matched_sdk:
                continue
            pos_args, _ = call_args(ret_call)
            svc_hint = ""
            svc_param_idx: int | None = None
            svc_idx = active_specs[matched_sdk].service_arg_idx
            if svc_idx is not None and svc_idx < len(pos_args):
                if pos_args[svc_idx].type == "string":
                    svc_hint = strip_quotes(node_text(pos_args[svc_idx], src))
                elif pos_args[svc_idx].type == "identifier":
                    arg_id = node_text(pos_args[svc_idx], src)
                    if arg_id in param_list:
                        svc_param_idx = param_list.index(arg_id)
            idx.sdk_factories_by_file[(rel_path, fn_name)] = SdkFactorySpec(
                sdk_name=matched_sdk,
                service_hint=svc_hint,
                service_param_idx=svc_param_idx,
            )


def index_functions(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Index env_wrappers, dispatch_wrappers, qs_factories, log_helpers, sdk_factories, sql."""
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        file_consts = idx.resolve_consts_for_file(rel_path, imap)
        active_specs = {
            sdk_name: sdk_spec
            for sdk_name, sdk_spec in specs.items()
            if any(imap.has_package(imp) for imp in sdk_spec.imports)
        }
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = node_text(node.child_by_field_name("name"), src)
            param_list = param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None:
                continue

            _index_env_wrapper(rel_path, fn_name, param_list, body, imap, src, idx)
            _index_dispatch_wrapper(rel_path, fn_name, param_list, body, active_specs, src, idx)
            _index_logger_factory(rel_path, fn_name, body, imap, src, idx)

            ret_type_node = node.child_by_field_name("return_type")
            is_method = bool(param_list and param_list[0] in ("self", "cls"))
            cls_scope_name = enclosing_class_name(node, src) if is_method else ""
            if ret_type_node is not None:
                ret_type_str = node_text(ret_type_node, src)
                if "QuerySet" in ret_type_str:
                    match_qs = re.search(
                        r"QuerySet\[[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?\]", ret_type_str
                    )
                    if match_qs:
                        model_info = idx.resolve_django_model(match_qs.group(1), rel_path, imap)
                        if model_info is not None:
                            m_key = (model_info.rel_path, model_info.name)
                            if is_method and cls_scope_name:
                                cls_key = (rel_path, cls_scope_name, fn_name)
                                idx.class_qs_factories_by_file[cls_key] = m_key
                            else:
                                idx.qs_factories_by_file[(rel_path, fn_name)] = m_key

            _index_return_artifacts(
                rel_path,
                file_consts,
                node,
                fn_name,
                param_list,
                body,
                active_specs,
                is_method,
                cls_scope_name,
                imap,
                src,
                idx,
            )


def _index_init_assignments(
    rel_path: str,
    class_name: str,
    method_body: Node,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> None:
    file_consts = idx.resolve_consts_for_file(rel_path, imap)
    cfg_names, _ = idx.resolve_config_scope(rel_path, imap, set())
    for sub in walk(method_body):
        if sub.type != "assignment":
            continue
        assign_left = sub.child_by_field_name("left")
        assign_right = sub.child_by_field_name("right")
        if assign_left is None or assign_left.type != "attribute" or assign_right is None:
            continue
        if node_text(assign_left.child_by_field_name("object"), src) != "self":
            continue
        attr_name = node_text(assign_left.child_by_field_name("attribute"), src)
        if attr_name == "extra" and assign_right.type == "dictionary":
            templates = _extract_dict_log_templates(assign_right, src)
            if templates:
                idx.class_extra_fields_by_file[(rel_path, class_name)] = templates
        elif assign_right.type == "call":
            callee_name = node_text(assign_right.child_by_field_name("function"), src)
            callee_short = callee_name.split(".")[-1]
            if is_http_client_ctor(callee_name, imap):
                _, call_kwargs = call_args(assign_right)
                base_cfg, base_pfx = "", ""
                base_node = call_kwargs.get("base_url")
                if base_node is not None:
                    base_text = node_text(base_node, src)
                    if base_text in cfg_names:
                        base_cfg = base_text
                    elif base_node.type == "string":
                        base_pfx = strip_quotes(base_text)
                idx.class_http_clients_by_file[(rel_path, class_name, attr_name)] = (
                    base_cfg,
                    base_pfx,
                )
            elif callee_short and callee_short[0].isupper():
                idx.class_attr_types_by_file[(rel_path, class_name, attr_name)] = callee_short
        else:
            str_val = eval_string_expr(assign_right, src, file_consts)
            if str_val is not None:
                idx.class_string_attrs_by_file[(rel_path, class_name, attr_name)] = str_val
            elif assign_right.type == "identifier" and node_text(assign_right, src) in cfg_names:
                idx.class_string_attrs_by_file[(rel_path, class_name, attr_name)] = node_text(
                    assign_right, src
                )


def index_class_attributes(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    idx: RepoIndex,
) -> None:
    """Populate class_attr_types, class_string_attrs, class_extra_fields, class_http_clients."""
    for rel_path, cls_node, src, _bases in raw_classes:
        imap = idx.imports_by_file.get(rel_path) or ImportMap()
        file_consts = idx.resolve_consts_for_file(rel_path, imap)
        class_name = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type == "expression_statement" and stmt.named_children:
                expr = stmt.named_children[0]
                if expr.type == "assignment":
                    left = expr.child_by_field_name("left")
                    type_node = expr.child_by_field_name("type")
                    right = expr.child_by_field_name("right")
                    if left is not None and left.type == "identifier":
                        attr_name = node_text(left, src)
                        if type_node is not None:
                            type_clean = (
                                node_text(type_node, src)
                                .split("|")[0]
                                .split("[")[-1]
                                .strip("]\"' ")
                                .split(".")[-1]
                            )
                            if type_clean:
                                idx.class_attr_types_by_file[(rel_path, class_name, attr_name)] = (
                                    type_clean
                                )
                        if right is not None:
                            str_val = eval_string_expr(right, src, file_consts)
                            if str_val is not None:
                                idx.class_string_attrs_by_file[
                                    (rel_path, class_name, attr_name)
                                ] = str_val
            elif stmt.type == "function_definition":
                method_name = node_text(stmt.child_by_field_name("name"), src)
                method_body = stmt.child_by_field_name("body")
                if method_body is None:
                    continue
                if method_name == "__init__":
                    _index_init_assignments(rel_path, class_name, method_body, imap, src, idx)
                elif method_name == "extra":
                    for sub in walk(method_body):
                        if sub.type == "return_statement" and sub.named_children:
                            ret_val = sub.named_children[0]
                            if ret_val.type == "dictionary":
                                templates = _extract_dict_log_templates(ret_val, src)
                                if templates:
                                    idx.class_extra_fields_by_file[(rel_path, class_name)] = (
                                        templates
                                    )
                                break


def _collect_local_sdks(
    body: Node,
    rel_path: str,
    imap: ImportMap,
    specs: dict[str, SdkSpec],
    src: bytes,
    idx: RepoIndex,
) -> dict[str, tuple[str, str]]:
    local_sdks: dict[str, tuple[str, str]] = {}
    for sub in walk(body):
        if sub.type != "assignment":
            continue
        assign_left = sub.child_by_field_name("left")
        assign_right = sub.child_by_field_name("right")
        if (
            assign_left is None
            or assign_left.type != "identifier"
            or assign_right is None
            or assign_right.type != "call"
        ):
            continue
        target_name = node_text(assign_left, src)
        callee_name = node_text(assign_right.child_by_field_name("function"), src)
        callee_short = callee_name.split(".")[-1]
        direct_factory = resolve_direct_sdk_factory(assign_right, rel_path, imap, src, idx)
        if direct_factory is not None:
            local_sdks[target_name] = direct_factory
            continue
        chained_factory = resolve_chained_sdk_factory(assign_right, rel_path, imap, src, idx)
        if chained_factory is not None:
            local_sdks[target_name] = chained_factory
            continue
        for sdk_name, sdk_spec in specs.items():
            if any(imap.has_package(imp) for imp in sdk_spec.imports) and (
                callee_short in sdk_spec.client_classes
                or callee_name in sdk_spec.factory_funcs
                or callee_short in sdk_spec.factory_funcs
            ):
                local_sdks[target_name] = (sdk_name, "")
                break
    return local_sdks


def index_fn_param_sdks(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Propagate intra-file SDK client bindings into called function parameters."""
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        active_specs = {
            sdk_name: sdk_spec
            for sdk_name, sdk_spec in specs.items()
            if any(imap.has_package(imp) for imp in sdk_spec.imports)
        }
        has_imported_factory = any(
            idx.resolve_from_map(rel_path, local_name, idx.sdk_factories_by_file, imap) is not None
            for local_name in imap.symbols
        )
        has_local_factory = any(f == rel_path for (f, _fn) in idx.sdk_factories_by_file)
        if not active_specs and not has_imported_factory and not has_local_factory:
            continue
        fn_defs: dict[str, list[str]] = {}
        for node in walk(tree.root_node):
            if node.type == "function_definition":
                fn_params = param_names(node, src)
                if fn_params and fn_params[0] in ("self", "cls"):
                    continue
                fn_defs[node_text(node.child_by_field_name("name"), src)] = fn_params
        if not fn_defs:
            continue
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            body = node.child_by_field_name("body")
            if body is None:
                continue
            local_sdks = _collect_local_sdks(body, rel_path, imap, specs, src, idx)
            if not local_sdks:
                continue
            for sub in walk(body):
                if sub.type != "call":
                    continue
                callee = node_text(sub.child_by_field_name("function"), src).split(".")[-1]
                if callee not in fn_defs:
                    continue
                callee_params = fn_defs[callee]
                call_pos_args, call_kwargs = call_args(sub)
                for arg_idx, arg_node in enumerate(call_pos_args):
                    if arg_node.type == "identifier" and arg_idx < len(callee_params):
                        arg_name = node_text(arg_node, src)
                        if arg_name in local_sdks:
                            idx.fn_param_sdks[(rel_path, callee, callee_params[arg_idx])] = (
                                local_sdks[arg_name]
                            )
                for kw_name, arg_node in call_kwargs.items():
                    if arg_node.type == "identifier" and kw_name in callee_params:
                        arg_name = node_text(arg_node, src)
                        if arg_name in local_sdks:
                            idx.fn_param_sdks[(rel_path, callee, kw_name)] = local_sdks[arg_name]
