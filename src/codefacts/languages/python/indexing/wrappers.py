"""Indexing of Python wrapper functions, factories, log helpers, and SQL builders."""

from collections import ChainMap
from dataclasses import dataclass

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    attr_parts,
    call_args,
    callee_text,
    collect_scope,
    enclosing_class_name,
    eval_string_expr,
    extract_generic_type_arg,
    extract_literal_default,
    iter_assignments,
    iter_dict_literal_entries,
    named_assignment,
    param_names,
    parse_imports,
    quoted_text,
    unwind_call_chain,
    walk_scope,
)
from codefacts.languages.python.client_specs import (
    active_sdk_specs,
    match_sdk_ctor,
    sdk_dispatch_methods,
)
from codefacts.languages.python.constants import LOGGER_FACTORY_NAMES, LOGGER_IMPORT_MODULES
from codefacts.languages.python.indexing.models import (
    DispatchWrapperSpec,
    EnvWrapperSpec,
    LogFieldTemplate,
    RepoIndex,
    SdkFactorySpec,
)
from codefacts.languages.python.patterns import (
    is_os_env_call,
    is_os_environ,
)
from codefacts.registry import SdkSpec, get_sdk_specs
from codefacts.sql_extract import SQL_KEYWORDS
from codefacts.ts_utils import (
    field_text,
    node_text,
    walk,
)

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


@dataclass(slots=True)
class _WrapperCtx:
    rel_path: str
    src: bytes
    imap: ImportMap
    file_consts: ChainMap[str, str]
    active_specs: dict[str, SdkSpec]
    index: RepoIndex


def _extract_param_default(
    fn_node: Node,
    param_name: str,
    src: bytes,
    consts: ChainMap[str, str],
) -> tuple[bool, str]:
    params_node = fn_node.child_by_field_name("parameters")
    if params_node is None:
        return False, ""
    for param in params_node.named_children:
        if param.type not in ("default_parameter", "typed_default_parameter"):
            continue
        name_node = param.child_by_field_name("name")
        if name_node is None or node_text(name_node, src) != param_name:
            continue
        val_node = param.child_by_field_name("value")
        if val_node is None:
            return False, ""
        return True, extract_literal_default(val_node, src, consts)
    return False, ""


def _index_env_wrapper(
    ctx: _WrapperCtx,
    fn_node: Node,
    fn_name: str,
    param_list: list[str],
    body: Node,
) -> None:
    if not param_list:
        return
    valid_params = {p for p in param_list if p not in ("self", "cls")}
    if not valid_params:
        return
    matched_param: str | None = None
    used_subscript = False
    for sub in walk_scope(body):
        if sub.type == "call":
            fn_node_call = sub.child_by_field_name("function")
            fn_text = node_text(fn_node_call, ctx.src)
            if is_os_env_call(fn_node_call, fn_text, ctx.imap, ctx.src, include_setdefault=False):
                pos_args, _ = call_args(sub)
                if pos_args and pos_args[0].type == "identifier":
                    candidate = node_text(pos_args[0], ctx.src)
                    if candidate in valid_params:
                        matched_param = candidate
                        used_subscript = False
                        break
        elif sub.type == "subscript":
            target_text = field_text(sub, "value", ctx.src)
            key_node = sub.child_by_field_name("subscript")
            if (
                is_os_environ(target_text, ctx.imap)
                and key_node is not None
                and key_node.type == "identifier"
            ):
                candidate = node_text(key_node, ctx.src)
                if candidate in valid_params:
                    matched_param = candidate
                    used_subscript = True
                    break
    if matched_param is None:
        return
    param_idx = param_list.index(matched_param)
    default_idx = (
        param_idx + 1
        if param_idx + 1 < len(param_list) and "default" in param_list[param_idx + 1]
        else None
    )
    default_param_name = param_list[default_idx] if default_idx is not None else None
    has_default_value, default_value = (
        _extract_param_default(fn_node, default_param_name, ctx.src, ctx.file_consts)
        if default_param_name is not None
        else (False, "")
    )
    ctx.index.config.env_wrappers_by_file[(ctx.rel_path, fn_name)] = EnvWrapperSpec(
        var_param_idx=param_idx,
        var_param_name=matched_param,
        default_param_idx=default_idx,
        default_param_name=default_param_name,
        default_value=default_value,
        has_default_value=has_default_value,
        required_when_omitted=used_subscript and not has_default_value,
    )


def _index_dispatch_wrapper(
    ctx: _WrapperCtx,
    fn_name: str,
    param_list: list[str],
    body: Node,
) -> None:
    dispatch_methods = sdk_dispatch_methods(ctx.active_specs)
    for call_node in walk_scope(body):
        if call_node.type != "call":
            continue
        callee_node = call_node.child_by_field_name("function")
        if callee_node is not None and callee_node.type == "call":
            inner_fn = callee_text(callee_node, ctx.src)
            if inner_fn == "getattr":
                getattr_pos, _ = call_args(callee_node)
                if len(getattr_pos) >= 2:
                    obj_text = node_text(getattr_pos[0], ctx.src)
                    method_text = node_text(getattr_pos[1], ctx.src)
                    if obj_text in param_list and method_text in param_list:
                        terminal_method = ""
                        parent = call_node.parent
                        if (
                            parent is not None
                            and parent.type == "attribute"
                            and parent.child_by_field_name("object") == call_node
                            and parent.parent is not None
                            and parent.parent.type == "call"
                            and parent.parent.child_by_field_name("function") == parent
                        ):
                            terminal_method = field_text(parent, "attribute", ctx.src)
                        ctx.index.outbound.dispatch_wrappers_by_file[(ctx.rel_path, fn_name)] = (
                            DispatchWrapperSpec(
                                obj_param_idx=param_list.index(obj_text),
                                method_param_idx=param_list.index(method_text),
                                terminal_method=terminal_method,
                            )
                        )
        elif dispatch_methods and callee_node is not None and callee_node.type == "attribute":
            obj_name, attr_name = attr_parts(callee_node, ctx.src)
            if attr_name in dispatch_methods and obj_name in param_list:
                call_pos, _ = call_args(call_node)
                if call_pos and call_pos[0].type == "identifier":
                    endpoint_text = node_text(call_pos[0], ctx.src)
                    if endpoint_text in param_list:
                        ctx.index.outbound.dispatch_wrappers_by_file[(ctx.rel_path, fn_name)] = (
                            DispatchWrapperSpec(
                                obj_param_idx=param_list.index(obj_name),
                                method_param_idx=param_list.index(endpoint_text),
                            )
                        )


def _index_logger_factory(
    ctx: _WrapperCtx,
    fn_name: str,
    body: Node,
) -> None:
    if not ctx.imap.has_any_package(LOGGER_IMPORT_MODULES):
        return
    for sub in walk_scope(body):
        if sub.type != "call":
            continue
        callee_short = callee_text(sub, ctx.src).split(".")[-1]
        if callee_short in LOGGER_FACTORY_NAMES:
            ctx.index.logs.logger_factories_by_file.add((ctx.rel_path, fn_name))
            return


def extract_dict_log_templates(dict_node: Node, src: bytes) -> list[LogFieldTemplate]:
    templates: list[LogFieldTemplate] = []
    for full_k, value_node in iter_dict_literal_entries(dict_node, src):
        if value_node.type == "attribute":
            obj_name = field_text(value_node, "object", src).split(".")[-1]
            attr_name = field_text(value_node, "attribute", src)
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
        return quoted_text(pos_args[spec.service_param_idx], src)
    return spec.service_hint


def resolve_direct_sdk_factory(
    call_node: Node,
    rel_path: str,
    imap: ImportMap,
    src: bytes,
    index: RepoIndex,
) -> tuple[str, str] | None:
    """Resolve factory(...) against scoped Pass 1 sdk_factories_by_file."""
    callee_name = callee_text(call_node, src)
    hit = index.resolve_from_map(rel_path, callee_name, index.outbound.sdk_factories_by_file, imap)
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
    index: RepoIndex,
) -> tuple[str, str] | None:
    """Resolve factory(...).resource(...) chains against scoped Pass 1 sdk_factories_by_file."""
    root_expr, root_steps = unwind_call_chain(call_node, src)
    if root_expr.type != "call" or not root_steps:
        return None
    root_fn = callee_text(root_expr, src)
    hit = index.resolve_from_map(rel_path, root_fn, index.outbound.sdk_factories_by_file, imap)
    if hit is None:
        return None
    factory_spec = hit[1]
    root_pos_args, _ = call_args(root_expr)
    hint = _resolve_factory_hint(factory_spec, root_pos_args, src)
    step_str = ".".join(step[0] for step in root_steps)
    return factory_spec.sdk_name, f"{hint}.{step_str}" if hint else step_str


def _find_assigned_rhs(body: Node, var_name: str, src: bytes) -> Node | None:
    for expr_stmt in iter_assignments(body):
        if field_text(expr_stmt, "left", src) == var_name:
            return expr_stmt.child_by_field_name("right")
    return None


def _extract_django_qs_factory_model(
    ret_val: Node, rel_path: str, imap: ImportMap, src: bytes, index: RepoIndex
) -> tuple[str, str] | None:
    root, steps = unwind_call_chain(ret_val, src)
    if (
        not steps
        or root.type != "attribute"
        or field_text(root, "attribute", src) != "objects"
        or any(step[0] in _DJANGO_TERMINAL_OPS for step in steps)
    ):
        return None
    model_ref = field_text(root, "object", src).strip()
    model_info = index.resolve_django_model(model_ref, rel_path, imap)
    if model_info is None:
        return None
    return (model_info.rel_path, model_info.name)


def _index_return_qs_and_sql(
    ctx: _WrapperCtx,
    ret_val: Node,
    fn_node: Node,
    fn_name: str,
    is_method: bool,
    cls_scope_name: str,
    scope_consts: ChainMap[str, str] | None,
) -> ChainMap[str, str] | None:
    if ret_val.type == "call":
        qs_model_key = _extract_django_qs_factory_model(
            ret_val, ctx.rel_path, ctx.imap, ctx.src, ctx.index
        )
        if qs_model_key is not None:
            if is_method and cls_scope_name:
                ctx.index.orm.class_qs_factories_by_file.setdefault(
                    (ctx.rel_path, cls_scope_name, fn_name), qs_model_key
                )
            else:
                ctx.index.orm.qs_factories_by_file.setdefault((ctx.rel_path, fn_name), qs_model_key)

    if ret_val.type in (
        "string",
        "concatenated_string",
        "binary_operator",
        "identifier",
        "parenthesized_expression",
    ):
        if scope_consts is None:
            fn_scope = collect_scope(fn_node, ctx.src, ctx.file_consts)
            scope_consts = ChainMap(fn_scope.var_strings, ctx.file_consts)
        sql_val = eval_string_expr(ret_val, ctx.src, scope_consts)
        if sql_val and SQL_KEYWORDS.search(sql_val):
            ctx.index.orm.sql_builders_by_file[(ctx.rel_path, fn_name)] = sql_val
    return scope_consts


def _record_log_dict_helper(ctx: _WrapperCtx, dict_node: Node, fn_name: str) -> None:
    templates = extract_dict_log_templates(dict_node, ctx.src)
    if templates:
        ctx.index.logs.helpers_by_file[(ctx.rel_path, fn_name)] = templates


def _record_sdk_var_factory(ctx: _WrapperCtx, rhs_node: Node, fn_name: str) -> bool:
    if rhs_node.type != "call" or not ctx.active_specs:
        return False
    matched_sdk = match_sdk_ctor(callee_text(rhs_node, ctx.src), ctx.active_specs, ctx.imap)
    if not matched_sdk:
        return False
    ctx.index.outbound.sdk_factories_by_file[(ctx.rel_path, fn_name)] = SdkFactorySpec(
        sdk_name=matched_sdk
    )
    return True


def _index_return_log_and_sdk(
    ctx: _WrapperCtx,
    ret_val: Node,
    fn_name: str,
    param_list: list[str],
    body: Node,
) -> None:
    if ret_val.type == "dictionary":
        _record_log_dict_helper(ctx, ret_val, fn_name)
        return

    if ret_val.type == "identifier":
        rhs_node = _find_assigned_rhs(body, node_text(ret_val, ctx.src), ctx.src)
        if rhs_node is not None and rhs_node.type == "dictionary":
            _record_log_dict_helper(ctx, rhs_node, fn_name)
        elif rhs_node is not None:
            _record_sdk_var_factory(ctx, rhs_node, fn_name)
        return

    if ret_val.type in ("tuple", "expression_list") and ctx.active_specs:
        for elem in ret_val.named_children:
            if elem.type != "identifier":
                continue
            rhs_node = _find_assigned_rhs(body, node_text(elem, ctx.src), ctx.src)
            if rhs_node is not None and _record_sdk_var_factory(ctx, rhs_node, fn_name):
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
        if not ctx.active_specs:
            break
        matched_sdk = match_sdk_ctor(callee_text(ret_call, ctx.src), ctx.active_specs, ctx.imap)
        if not matched_sdk:
            continue
        pos_args, _ = call_args(ret_call)
        svc_hint = ""
        svc_param_idx: int | None = None
        svc_idx = ctx.active_specs[matched_sdk].service_arg_idx
        if svc_idx is not None and svc_idx < len(pos_args):
            if pos_args[svc_idx].type == "string":
                svc_hint = quoted_text(pos_args[svc_idx], ctx.src)
            elif pos_args[svc_idx].type == "identifier":
                arg_id = node_text(pos_args[svc_idx], ctx.src)
                if arg_id in param_list:
                    svc_param_idx = param_list.index(arg_id)
        ctx.index.outbound.sdk_factories_by_file[(ctx.rel_path, fn_name)] = SdkFactorySpec(
            sdk_name=matched_sdk,
            service_hint=svc_hint,
            service_param_idx=svc_param_idx,
        )


def _index_return_artifacts(
    ctx: _WrapperCtx,
    fn_node: Node,
    fn_name: str,
    param_list: list[str],
    body: Node,
    is_method: bool,
    cls_scope_name: str,
) -> None:
    returns = [
        ret for ret in walk_scope(body) if ret.type == "return_statement" and ret.named_children
    ]
    if not returns:
        return
    scope_consts: ChainMap[str, str] | None = None
    for ret in returns:
        ret_val = ret.named_children[0]
        scope_consts = _index_return_qs_and_sql(
            ctx, ret_val, fn_node, fn_name, is_method, cls_scope_name, scope_consts
        )
        _index_return_log_and_sdk(ctx, ret_val, fn_name, param_list, body)


def _index_function(ctx: _WrapperCtx, node: Node) -> None:
    fn_name = field_text(node, "name", ctx.src)
    param_list = param_names(node, ctx.src)
    body = node.child_by_field_name("body")
    if body is None:
        return

    is_method = bool(param_list and param_list[0] in ("self", "cls"))
    if not is_method:
        _index_env_wrapper(ctx, node, fn_name, param_list, body)
        _index_dispatch_wrapper(ctx, fn_name, param_list, body)
    _index_logger_factory(ctx, fn_name, body)

    ret_type_node = node.child_by_field_name("return_type")
    cls_scope_name = enclosing_class_name(node, ctx.src) if is_method else ""
    if ret_type_node is not None:
        ret_type_str = node_text(ret_type_node, ctx.src)
        if "QuerySet" in ret_type_str:
            qs_model_name = extract_generic_type_arg(ret_type_node, ("QuerySet",), ctx.src)
            if qs_model_name:
                model_info = ctx.index.resolve_django_model(qs_model_name, ctx.rel_path, ctx.imap)
                if model_info is not None:
                    m_key = (model_info.rel_path, model_info.name)
                    if is_method and cls_scope_name:
                        cls_key = (ctx.rel_path, cls_scope_name, fn_name)
                        ctx.index.orm.class_qs_factories_by_file[cls_key] = m_key
                    else:
                        ctx.index.orm.qs_factories_by_file[(ctx.rel_path, fn_name)] = m_key

    _index_return_artifacts(ctx, node, fn_name, param_list, body, is_method, cls_scope_name)


def index_functions(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    """Index function-level wrappers, factories, log helpers, and SQL builders."""
    specs = get_sdk_specs("python")
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        file_consts = index.resolve_consts_for_file(rel_path, imap)
        active_specs = active_sdk_specs(specs, imap)
        ctx = _WrapperCtx(rel_path, src, imap, file_consts, active_specs, index)
        for node in walk(tree.root_node):
            if node.type == "function_definition":
                _index_function(ctx, node)


def _collect_local_sdks(
    body: Node,
    rel_path: str,
    imap: ImportMap,
    active_specs: dict[str, SdkSpec],
    src: bytes,
    index: RepoIndex,
) -> dict[str, tuple[str, str]]:
    local_sdks: dict[str, tuple[str, str]] = {}
    for sub in walk_scope(body):
        if sub.type != "assignment":
            continue
        pair = named_assignment(sub, src)
        if pair is None or pair[1].type != "call":
            continue
        target_name, assign_right = pair
        direct_factory = resolve_direct_sdk_factory(assign_right, rel_path, imap, src, index)
        if direct_factory is not None:
            local_sdks[target_name] = direct_factory
            continue
        chained_factory = resolve_chained_sdk_factory(assign_right, rel_path, imap, src, index)
        if chained_factory is not None:
            local_sdks[target_name] = chained_factory
            continue
        matched_sdk = match_sdk_ctor(callee_text(assign_right, src), active_specs, imap)
        if matched_sdk:
            local_sdks[target_name] = (matched_sdk, "")
    return local_sdks


def index_fn_param_sdks(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    """Propagate intra-file SDK client bindings into called function parameters."""
    specs = get_sdk_specs("python")
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        active_specs = active_sdk_specs(specs, imap)
        has_imported_factory = any(
            index.resolve_from_map(rel_path, local_name, index.outbound.sdk_factories_by_file, imap)
            is not None
            for local_name in imap.symbols
        )
        has_local_factory = any(f == rel_path for (f, _fn) in index.outbound.sdk_factories_by_file)
        if not active_specs and not has_imported_factory and not has_local_factory:
            continue
        fn_nodes = [n for n in walk(tree.root_node) if n.type == "function_definition"]
        fn_defs: dict[str, list[str]] = {}
        for node in fn_nodes:
            fn_params = param_names(node, src)
            if fn_params and fn_params[0] in ("self", "cls"):
                continue
            fn_defs[field_text(node, "name", src)] = fn_params
        if not fn_defs:
            continue
        for node in fn_nodes:
            body = node.child_by_field_name("body")
            if body is None:
                continue
            local_sdks = _collect_local_sdks(body, rel_path, imap, active_specs, src, index)
            if not local_sdks:
                continue
            for sub in walk_scope(body):
                if sub.type != "call":
                    continue
                callee = callee_text(sub, src).split(".")[-1]
                if callee not in fn_defs:
                    continue
                callee_params = fn_defs[callee]
                call_pos_args, call_kwargs = call_args(sub)
                for arg_idx, arg_node in enumerate(call_pos_args):
                    if arg_node.type == "identifier" and arg_idx < len(callee_params):
                        arg_name = node_text(arg_node, src)
                        if arg_name in local_sdks:
                            index.outbound.fn_param_sdks[
                                (rel_path, callee, callee_params[arg_idx])
                            ] = local_sdks[arg_name]
                for kw_name, arg_node in call_kwargs.items():
                    if arg_node.type == "identifier" and kw_name in callee_params:
                        arg_name = node_text(arg_node, src)
                        if arg_name in local_sdks:
                            index.outbound.fn_param_sdks[(rel_path, callee, kw_name)] = local_sdks[
                                arg_name
                            ]
