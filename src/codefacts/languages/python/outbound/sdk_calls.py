"""Client SDK and dynamic dispatch-wrapper call resolution for Python outbound_calls."""

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    CallStep,
    attr_parts,
    call_args,
    callee_text,
    node_text,
    quoted_text,
    unwind_call_chain,
)
from codefacts.languages.python.client_specs import (
    DEFAULT_PYTHON_DENY_METHODS,
    iter_untyped_dispatch_sdks,
    resolve_sdk_symbol_name,
    sdk_subresource_allow_methods,
)
from codefacts.languages.python.outbound.context import CallSite, OutboundFileCtx
from codefacts.languages.python.patterns import resolve_imported_module
from codefacts.schema import OutboundCall


def _make_sdk_call(
    file_ctx: OutboundFileCtx, site: CallSite, sdk_name: str, *parts: str
) -> OutboundCall:
    joined = ".".join(p for p in parts if p)
    return OutboundCall(
        file=file_ctx.rel_path,
        line=site.line,
        function=site.fn,
        protocol="http",
        method="CALL",
        base="",
        path=f"{sdk_name}/{joined}" if joined else sdk_name,
    )


def _resolve_method_arg(arg_node: Node, file_ctx: OutboundFileCtx) -> str:
    if arg_node.type == "string":
        return quoted_text(arg_node, file_ctx.src)
    if arg_node.type == "attribute":
        cls_ref, attr_name = attr_parts(arg_node, file_ctx.src)
        cls_target = file_ctx.index.resolve_class_target(
            file_ctx.rel_path, cls_ref, file_ctx.imap, dotted=True
        )
        if cls_target is not None:
            val = file_ctx.index.resolve_class_member(
                cls_target[0], cls_target[1], attr_name, file_ctx.index.enum_values_by_file
            )
            if val is not None:
                return val
        return attr_name
    return node_text(arg_node, file_ctx.src)


def _dispatch_call_target(
    obj_arg: Node, method_name: str, file_ctx: OutboundFileCtx, site: CallSite
) -> OutboundCall | None:
    inner_root, inner_steps = unwind_call_chain(obj_arg, file_ctx.src)
    if not inner_steps:
        return None
    inner_root_name = node_text(inner_root, file_ctx.src)
    resource = inner_steps[0][0]
    if inner_root_name in site.bindings.sdk_vars:
        sdk_name, service = site.bindings.sdk_vars[inner_root_name]
        return _make_sdk_call(file_ctx, site, sdk_name, service, resource, method_name)
    for sdk_name in iter_untyped_dispatch_sdks(file_ctx.active_specs):
        service = next(
            (val[1] for val in site.bindings.sdk_vars.values() if val[0] == sdk_name and val[1]),
            "",
        )
        return _make_sdk_call(file_ctx, site, sdk_name, service, resource, method_name)
    return None


def _dispatch_ref_target(
    obj_arg: Node, method_name: str, file_ctx: OutboundFileCtx, site: CallSite
) -> OutboundCall | None:
    base_name = node_text(obj_arg, file_ctx.src).split(".")[0]
    if base_name in site.bindings.sdk_vars:
        sdk_name, _ = site.bindings.sdk_vars[base_name]
        return _make_sdk_call(file_ctx, site, sdk_name, method_name)
    if obj_arg.type != "attribute":
        return None
    obj_name, attr_name = attr_parts(obj_arg, file_ctx.src)
    cls_name = site.scope.param_types.get(obj_name, "")
    if not cls_name:
        return None
    cls_target = file_ctx.index.resolve_class_target(file_ctx.rel_path, cls_name, file_ctx.imap)
    if cls_target is None:
        return None
    attr_type = file_ctx.index.resolve_class_member(
        cls_target[0], cls_target[1], attr_name, file_ctx.index.class_attr_types_by_file
    )
    if not attr_type:
        return None
    resolved_attr_type = resolve_sdk_symbol_name(attr_type, file_ctx.imap).split(".")[-1]
    for sdk_name, spec in file_ctx.specs.items():
        if attr_type in spec.client_classes or resolved_attr_type in spec.client_classes:
            return _make_sdk_call(file_ctx, site, sdk_name, method_name)
    return None


def try_dispatch_wrapper(
    node: Node, file_ctx: OutboundFileCtx, site: CallSite
) -> OutboundCall | None:
    """Resolve dynamic dispatch wrappers like call_api(client, 'method', ...)."""
    fn_ref = callee_text(node, file_ctx.src)
    hit = file_ctx.index.resolve_from_map(
        file_ctx.rel_path, fn_ref, file_ctx.index.outbound.dispatch_wrappers_by_file, file_ctx.imap
    )
    if hit is None:
        return None
    wrapper_spec = hit[1]
    pos_args, _ = call_args(node)
    if wrapper_spec.obj_param_idx >= len(pos_args) or wrapper_spec.method_param_idx >= len(
        pos_args
    ):
        return None
    obj_arg = pos_args[wrapper_spec.obj_param_idx]
    method_name = _resolve_method_arg(pos_args[wrapper_spec.method_param_idx], file_ctx)
    if not method_name:
        return None
    if obj_arg.type == "call":
        return _dispatch_call_target(obj_arg, method_name, file_ctx, site)
    return _dispatch_ref_target(obj_arg, method_name, file_ctx, site)


def try_sdk_var_call(
    root_text: str,
    steps: list[CallStep],
    last_attr: str,
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> bool:
    """Handle calls on bound SDK client variables (returns True if handled)."""
    root_parts = root_text.split(".")
    root_base, root_attrs = root_parts[0], root_parts[1:]
    if root_base in site.bindings.sdk_vars:
        sdk_name, service_hint = site.bindings.sdk_vars[root_base]
    elif root_base == "self" and len(root_parts) >= 2 and site.cls_name:
        self_attr = root_parts[1]
        matched = file_ctx.index.resolve_class_member(
            file_ctx.rel_path,
            site.cls_name,
            self_attr,
            file_ctx.index.outbound.class_sdk_clients_by_file,
        )
        if matched is None:
            attr_type = file_ctx.index.resolve_class_member(
                file_ctx.rel_path,
                site.cls_name,
                self_attr,
                file_ctx.index.class_attr_types_by_file,
            )
            if attr_type:
                resolved_attr_type = resolve_sdk_symbol_name(attr_type, file_ctx.imap).split(
                    "."
                )[-1]
                for cand_sdk, cand_spec in file_ctx.specs.items():
                    if (
                        attr_type in cand_spec.client_classes
                        or resolved_attr_type in cand_spec.client_classes
                    ):
                        matched = (cand_sdk, "")
                        break
        if matched is None:
            return False
        sdk_name, service_hint = matched
        root_attrs = root_parts[2:]
    else:
        return False
    spec = file_ctx.specs[sdk_name]
    if (file_ctx.rel_path, site.fn_short) in file_ctx.index.outbound.dispatch_wrappers_by_file:
        return True

    if spec.terminal_method:
        exec_idx = next((i for i, step in enumerate(steps) if step[0] == spec.terminal_method), -1)
        if exec_idx >= 1:
            chain_parts = root_attrs + [step[0] for step in steps[:exec_idx]]
            file_ctx.calls.append(
                _make_sdk_call(file_ctx, site, sdk_name, service_hint, *chain_parts)
            )
        return True

    call_attr = last_attr if spec.chained_resource_style else steps[0][0]
    subresource_allow = (
        sdk_subresource_allow_methods(spec, service_hint) if service_hint else None
    )
    if subresource_allow is not None:
        if subresource_allow and call_attr not in subresource_allow:
            return True
    else:
        deny = spec.deny_methods or (
            DEFAULT_PYTHON_DENY_METHODS if not spec.allow_methods else frozenset()
        )
        if call_attr in deny:
            return True
        if spec.allow_methods and call_attr not in spec.allow_methods:
            return True

    if spec.chained_resource_style and (root_attrs or len(steps) >= 2):
        chain_parts = root_attrs + [step[0] for step in steps]
        file_ctx.calls.append(_make_sdk_call(file_ctx, site, sdk_name, service_hint, *chain_parts))
    else:
        file_ctx.calls.append(_make_sdk_call(file_ctx, site, sdk_name, service_hint, call_attr))
    return True


def try_module_sdk_call(
    root_text: str,
    steps: list[CallStep],
    last_attr: str,
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> bool:
    """Handle module-style SDK calls like stripe.Customer.create(...)."""
    root_parts = root_text.split(".")
    root_base, root_attrs = root_parts[0], root_parts[1:]
    resolved_base = resolve_imported_module(root_base, file_ctx.imap)
    for sdk_name, spec in file_ctx.active_specs.items():
        if not (
            spec.module_call_style
            and (root_base in spec.imports or resolved_base in spec.imports)
        ):
            continue
        deny = spec.deny_methods or (
            DEFAULT_PYTHON_DENY_METHODS if not spec.allow_methods else frozenset()
        )
        if last_attr in deny or (spec.allow_methods and last_attr not in spec.allow_methods):
            return True
        sub_parts = root_attrs + [step[0] for step in steps]
        file_ctx.calls.append(_make_sdk_call(file_ctx, site, sdk_name, *sub_parts))
        return True
    return False
