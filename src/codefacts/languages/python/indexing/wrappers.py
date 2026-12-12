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
    node_text,
    parse_imports,
    strip_quotes,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.indexing.models import (
    DispatchWrapperSpec,
    EnvWrapperSpec,
    RepoIndex,
    SdkFactorySpec,
    extract_dict_log_templates,
    param_names,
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


def _index_env_wrapper(
    fn_name: str,
    param_list: list[str],
    body_text: str,
    idx: RepoIndex,
) -> None:
    if not param_list or ("os.environ" not in body_text and "os.getenv" not in body_text):
        return
    for param_idx, param_name in enumerate(param_list):
        if param_name in ("self", "cls"):
            continue
        if re.search(
            rf"os\.(?:getenv|environ\.get)\(\s*{re.escape(param_name)}\b", body_text
        ) or re.search(rf"os\.environ\[\s*{re.escape(param_name)}\s*\]", body_text):
            default_idx = (
                param_idx + 1
                if param_idx + 1 < len(param_list) and "default" in param_list[param_idx + 1]
                else None
            )
            idx.env_wrappers[fn_name] = EnvWrapperSpec(
                name=fn_name,
                var_param_idx=param_idx,
                var_param_name=param_name,
                default_param_idx=default_idx,
                default_param_name=param_list[default_idx] if default_idx is not None else None,
            )
            break


def _index_dispatch_wrapper(
    fn_name: str,
    param_list: list[str],
    body: Node,
    body_text: str,
    src: bytes,
    idx: RepoIndex,
) -> None:
    if "getattr" not in body_text and "api_call" not in body_text:
        return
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
                        idx.dispatch_wrappers[fn_name] = DispatchWrapperSpec(
                            name=fn_name,
                            obj_param_idx=param_list.index(obj_text),
                            method_param_idx=param_list.index(method_text),
                        )
                        idx.dispatch_wrapper_names.add(fn_name)
        elif callee_node is not None and callee_node.type == "attribute":
            attr_name = node_text(callee_node.child_by_field_name("attribute"), src)
            obj_name = node_text(callee_node.child_by_field_name("object"), src)
            if attr_name == "api_call" and obj_name in param_list:
                call_pos, _ = call_args(call_node)
                if call_pos and call_pos[0].type == "identifier":
                    endpoint_text = node_text(call_pos[0], src)
                    if endpoint_text in param_list:
                        idx.dispatch_wrappers[fn_name] = DispatchWrapperSpec(
                            name=fn_name,
                            obj_param_idx=param_list.index(obj_name),
                            method_param_idx=param_list.index(endpoint_text),
                        )
                        idx.dispatch_wrapper_names.add(fn_name)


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


def _index_return_artifacts(
    fn_node: Node,
    fn_name: str,
    param_list: list[str],
    body: Node,
    active_specs: dict[str, SdkSpec],
    is_method: bool,
    cls_scope_name: str,
    src: bytes,
    idx: RepoIndex,
) -> None:
    for ret in walk(body):
        if ret.type != "return_statement" or not ret.named_children:
            continue
        ret_val = ret.named_children[0]
        if ret_val.type == "call":
            ret_text = node_text(ret_val, src)
            if ".objects." in ret_text:
                after_obj = ret_text.split(".objects.", 1)[1]
                if not any(f".{op}(" in f".{after_obj}" for op in _DJANGO_TERMINAL_OPS):
                    model_name = ret_text.split(".objects.", 1)[0].split(".")[-1].strip()
                    if model_name in idx.django_models:
                        if is_method and cls_scope_name:
                            idx.class_qs_factories.setdefault(
                                (cls_scope_name, fn_name), model_name
                            )
                        else:
                            idx.qs_factories.setdefault(fn_name, model_name)
        fn_scope = collect_scope(fn_node, src, idx.global_constants)
        sql_val = eval_string_expr(
            ret_val, src, ChainMap(fn_scope.var_strings, idx.global_constants)
        )
        if sql_val and re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", sql_val, re.IGNORECASE):
            idx.sql_builders[fn_name] = sql_val
        if ret_val.type == "dictionary":
            templates = extract_dict_log_templates(ret_val, src)
            if templates:
                idx.log_helpers[fn_name] = templates
            continue
        if ret_val.type == "identifier":
            ret_var = node_text(ret_val, src)
            for body_stmt in body.named_children:
                if body_stmt.type == "expression_statement" and body_stmt.named_children:
                    expr_stmt = body_stmt.named_children[0]
                    if (
                        expr_stmt.type == "assignment"
                        and node_text(expr_stmt.child_by_field_name("left"), src) == ret_var
                    ):
                        rhs_node = expr_stmt.child_by_field_name("right")
                        if rhs_node is not None and rhs_node.type == "dictionary":
                            templates = extract_dict_log_templates(rhs_node, src)
                            if templates:
                                idx.log_helpers[fn_name] = templates
                            break
                        if rhs_node is not None and rhs_node.type == "call" and active_specs:
                            matched_sdk = _match_sdk_factory(rhs_node, active_specs, src)
                            if matched_sdk:
                                idx.sdk_factories[fn_name] = SdkFactorySpec(sdk_name=matched_sdk)
                                break
            continue
        if ret_val.type in ("tuple", "expression_list") and active_specs:
            for elem in ret_val.named_children:
                if elem.type != "identifier":
                    continue
                elem_var = node_text(elem, src)
                for body_stmt in body.named_children:
                    if body_stmt.type == "expression_statement" and body_stmt.named_children:
                        expr_stmt = body_stmt.named_children[0]
                        if (
                            expr_stmt.type == "assignment"
                            and node_text(expr_stmt.child_by_field_name("left"), src) == elem_var
                        ):
                            rhs_node = expr_stmt.child_by_field_name("right")
                            if rhs_node is not None and rhs_node.type == "call":
                                matched_sdk = _match_sdk_factory(rhs_node, active_specs, src)
                                if matched_sdk:
                                    idx.sdk_factories[fn_name] = SdkFactorySpec(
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
            if pos_args and matched_sdk in ("boto3", "googleapiclient"):
                if pos_args[0].type == "string":
                    svc_hint = strip_quotes(node_text(pos_args[0], src))
                elif pos_args[0].type == "identifier":
                    arg_id = node_text(pos_args[0], src)
                    if arg_id in param_list:
                        svc_param_idx = param_list.index(arg_id)
            idx.sdk_factories[fn_name] = SdkFactorySpec(
                sdk_name=matched_sdk,
                service_hint=svc_hint,
                service_param_idx=svc_param_idx,
            )


def index_functions(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Index env_wrappers, dispatch_wrappers, qs_factories, log_helpers, sdk_factories, sql."""
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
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
            body_text = node_text(body, src)

            _index_env_wrapper(fn_name, param_list, body_text, idx)
            _index_dispatch_wrapper(fn_name, param_list, body, body_text, src, idx)

            ret_type_node = node.child_by_field_name("return_type")
            is_method = bool(param_list and param_list[0] in ("self", "cls"))
            cls_scope_name = enclosing_class_name(node, src) if is_method else ""
            if ret_type_node is not None:
                ret_type_str = node_text(ret_type_node, src)
                if "QuerySet" in ret_type_str:
                    match_qs = re.search(
                        r"QuerySet\[[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?\]", ret_type_str
                    )
                    if match_qs and match_qs.group(1) in idx.django_models:
                        # Scope methods by (class_name, method) so shared names like
                        # `get_ordering_queryset` do not overwrite each other globally.
                        if is_method and cls_scope_name:
                            idx.class_qs_factories[(cls_scope_name, fn_name)] = match_qs.group(1)
                        else:
                            idx.qs_factories[fn_name] = match_qs.group(1)

            _index_return_artifacts(
                node, fn_name, param_list, body, active_specs, is_method, cls_scope_name, src, idx
            )


def _index_init_assignments(
    class_name: str,
    method_body: Node,
    imap: ImportMap,
    src: bytes,
    idx: RepoIndex,
) -> None:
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
            templates = extract_dict_log_templates(assign_right, src)
            if templates:
                idx.class_extra_fields[class_name] = templates
        elif assign_right.type == "call":
            callee_name = node_text(assign_right.child_by_field_name("function"), src)
            callee_short = callee_name.split(".")[-1]
            is_http_client = (
                callee_name
                in (
                    "requests.Session",
                    "requests_hardened.Manager",
                    "httpx.Client",
                    "httpx.AsyncClient",
                    "aiohttp.ClientSession",
                    "urllib3.PoolManager",
                )
                or (
                    callee_short == "Session"
                    and imap.has_package("requests")
                    and not imap.symbols.get("Session", ("", ""))[0].startswith("sqlalchemy")
                )
                or (callee_short in ("Client", "AsyncClient") and imap.has_package("httpx"))
                or (callee_short == "ClientSession" and imap.has_package("aiohttp"))
            )
            if is_http_client:
                _, call_kwargs = call_args(assign_right)
                base_cfg, base_pfx = "", ""
                base_node = call_kwargs.get("base_url")
                if base_node is not None:
                    base_text = node_text(base_node, src)
                    if base_text in idx.config_names:
                        base_cfg = base_text
                    elif base_node.type == "string":
                        base_pfx = strip_quotes(base_text)
                idx.class_http_clients[(class_name, attr_name)] = (base_cfg, base_pfx)
            elif callee_short and callee_short[0].isupper():
                idx.class_attr_types[(class_name, attr_name)] = callee_short
        else:
            str_val = eval_string_expr(assign_right, src, idx.global_constants)
            if str_val is not None:
                idx.class_string_attrs[(class_name, attr_name)] = str_val
            elif (
                assign_right.type == "identifier"
                and node_text(assign_right, src) in idx.config_names
            ):
                idx.class_string_attrs[(class_name, attr_name)] = node_text(assign_right, src)


def index_class_attributes(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    idx: RepoIndex,
) -> None:
    """Populate class_attr_types, class_string_attrs, class_extra_fields, class_http_clients."""
    for rel_path, cls_node, src, _bases in raw_classes:
        imap = idx.imports_by_file.get(rel_path) or ImportMap()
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
                                idx.class_attr_types[(class_name, attr_name)] = type_clean
                        if right is not None:
                            str_val = eval_string_expr(right, src, idx.global_constants)
                            if str_val is not None:
                                idx.class_string_attrs[(class_name, attr_name)] = str_val
            elif stmt.type == "function_definition":
                method_name = node_text(stmt.child_by_field_name("name"), src)
                method_body = stmt.child_by_field_name("body")
                if method_body is None:
                    continue
                if method_name == "__init__":
                    _index_init_assignments(class_name, method_body, imap, src, idx)
                elif method_name == "extra":
                    for sub in walk(method_body):
                        if sub.type == "return_statement" and sub.named_children:
                            ret_val = sub.named_children[0]
                            if ret_val.type == "dictionary":
                                templates = extract_dict_log_templates(ret_val, src)
                                if templates:
                                    idx.class_extra_fields[class_name] = templates
                                break


def _collect_local_sdks(
    body: Node,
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
        pos_args, _ = call_args(assign_right)
        if callee_short in idx.sdk_factories:
            factory_spec = idx.sdk_factories[callee_short]
            hint = factory_spec.service_hint
            if (
                not hint
                and factory_spec.service_param_idx is not None
                and factory_spec.service_param_idx < len(pos_args)
                and pos_args[factory_spec.service_param_idx].type == "string"
            ):
                hint = strip_quotes(node_text(pos_args[factory_spec.service_param_idx], src))
            local_sdks[target_name] = (factory_spec.sdk_name, hint)
            continue
        root_expr, root_steps = unwind_call_chain(assign_right, src)
        if root_expr.type == "call" and root_steps:
            root_fn = node_text(root_expr.child_by_field_name("function"), src).split(".")[-1]
            if root_fn in idx.sdk_factories:
                factory_spec = idx.sdk_factories[root_fn]
                root_pos_args, _ = call_args(root_expr)
                hint = factory_spec.service_hint
                if (
                    not hint
                    and factory_spec.service_param_idx is not None
                    and factory_spec.service_param_idx < len(root_pos_args)
                    and root_pos_args[factory_spec.service_param_idx].type == "string"
                ):
                    hint = strip_quotes(
                        node_text(root_pos_args[factory_spec.service_param_idx], src)
                    )
                step_str = ".".join(s[0] for s in root_steps)
                local_sdks[target_name] = (
                    factory_spec.sdk_name,
                    f"{hint}.{step_str}" if hint else step_str,
                )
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
        src_text = src.decode("utf-8", errors="ignore")
        if not active_specs and not any(fn in src_text for fn in idx.sdk_factories):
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
            local_sdks = _collect_local_sdks(body, imap, specs, src, idx)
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
