"""SDK client calls, module-style SDKs, and method-dispatch wrapper extraction."""

from dataclasses import dataclass

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    node_text,
    strip_quotes,
    unwind_call_chain,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.registry import SdkSpec
from codefacts.schema import OutboundCall


@dataclass(frozen=True)
class SdkCallContext:
    rel_path: str
    line: int
    function: str
    src: bytes
    imports: ImportMap
    index: RepoIndex
    scope: FunctionScope
    sdk_vars: dict[str, tuple[str, str]]
    specs: dict[str, SdkSpec]


def _make_sdk_call(call_ctx: SdkCallContext, path: str) -> OutboundCall:
    return OutboundCall(
        file=call_ctx.rel_path,
        line=call_ctx.line,
        function=call_ctx.function,
        protocol="http",
        method="CALL",
        base="",
        path=path,
    )


def _resolve_method_arg(arg_node: Node, call_ctx: SdkCallContext) -> str:
    if arg_node.type == "string":
        return strip_quotes(node_text(arg_node, call_ctx.src))
    if arg_node.type == "attribute":
        cls_ref = node_text(arg_node.child_by_field_name("object"), call_ctx.src)
        attr_name = node_text(arg_node.child_by_field_name("attribute"), call_ctx.src)
        cls_target = call_ctx.index.resolve_dotted_target(
            call_ctx.rel_path,
            cls_ref,
            call_ctx.imports,
            predicate=lambda f, s: s in call_ctx.index.defined_classes_by_file.get(f, ()),
        )
        if cls_target is not None:
            val = call_ctx.index.resolve_class_member(
                cls_target[0], cls_target[1], attr_name, call_ctx.index.enum_values_by_file
            )
            if val is not None:
                return val
        return attr_name
    return node_text(arg_node, call_ctx.src)


def _dispatch_call_target(
    obj_arg: Node, method_name: str, call_ctx: SdkCallContext
) -> OutboundCall | None:
    inner_root, inner_steps = unwind_call_chain(obj_arg, call_ctx.src)
    if not inner_steps:
        return None
    inner_root_name = node_text(inner_root, call_ctx.src)
    resource = inner_steps[0][0]
    if inner_root_name in call_ctx.sdk_vars:
        sdk_name, service = call_ctx.sdk_vars[inner_root_name]
        prefix = f"{service}.{resource}" if service else resource
        return _make_sdk_call(call_ctx, f"{sdk_name}/{prefix}.{method_name}")
    for sdk_name, spec in call_ctx.specs.items():
        if not spec.infer_untyped_dispatch:
            continue
        if not any(call_ctx.imports.has_package(imp) for imp in spec.imports):
            continue
        service = next(
            (val[1] for val in call_ctx.sdk_vars.values() if val[0] == sdk_name and val[1]),
            "",
        )
        prefix = f"{service}.{resource}" if service else resource
        return _make_sdk_call(call_ctx, f"{sdk_name}/{prefix}.{method_name}")
    return None


def _dispatch_ref_target(
    obj_arg: Node, method_name: str, call_ctx: SdkCallContext
) -> OutboundCall | None:
    base_name = node_text(obj_arg, call_ctx.src).split(".")[0]
    if base_name in call_ctx.sdk_vars:
        sdk_name, _ = call_ctx.sdk_vars[base_name]
        return _make_sdk_call(call_ctx, f"{sdk_name}/{method_name}")
    if obj_arg.type != "attribute":
        return None
    obj_name = node_text(obj_arg.child_by_field_name("object"), call_ctx.src)
    attr_name = node_text(obj_arg.child_by_field_name("attribute"), call_ctx.src)
    cls_name = call_ctx.scope.param_types.get(obj_name, "")
    if not cls_name:
        return None
    cls_target = call_ctx.index.resolve_symbol_target(
        call_ctx.rel_path,
        cls_name,
        call_ctx.imports,
        predicate=lambda f, s: s in call_ctx.index.defined_classes_by_file.get(f, ()),
    )
    if cls_target is None:
        return None
    attr_type = call_ctx.index.resolve_class_member(
        cls_target[0], cls_target[1], attr_name, call_ctx.index.class_attr_types_by_file
    )
    if not attr_type:
        return None
    for sdk_name, spec in call_ctx.specs.items():
        if attr_type in spec.client_classes:
            return _make_sdk_call(call_ctx, f"{sdk_name}/{method_name}")
    return None


def try_dispatch_wrapper(node: Node, call_ctx: SdkCallContext) -> OutboundCall | None:
    """Resolve `make_call(client, "method", ...)` style dynamic SDK wrappers."""
    fn_ref = node_text(node.child_by_field_name("function"), call_ctx.src)
    hit = call_ctx.index.resolve_from_map(
        call_ctx.rel_path, fn_ref, call_ctx.index.dispatch_wrappers_by_file, call_ctx.imports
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
    method_name = _resolve_method_arg(pos_args[wrapper_spec.method_param_idx], call_ctx)
    if not method_name:
        return None
    if obj_arg.type == "call":
        return _dispatch_call_target(obj_arg, method_name, call_ctx)
    return _dispatch_ref_target(obj_arg, method_name, call_ctx)


def _resolve_terminal_chain_path(
    sdk_name: str,
    terminal_method: str,
    root_attrs: list[str],
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    service_hint: str,
) -> str | None:
    exec_idx = next((i for i, step in enumerate(steps) if step[0] == terminal_method), -1)
    if exec_idx < 1:
        return None
    chain_parts = root_attrs + [step[0] for step in steps[:exec_idx]]
    joined = ".".join(chain_parts)
    if service_hint:
        return f"{sdk_name}/{service_hint}.{joined}"
    return f"{sdk_name}/{joined}"


def try_sdk_var_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    last_attr: str,
    fn_short_scope: str,
    call_ctx: SdkCallContext,
    calls: list[OutboundCall],
) -> bool:
    """Handle calls on bound SDK client variables (returns True if handled)."""
    root_parts = root_text.split(".")
    root_base, root_attrs = root_parts[0], root_parts[1:]
    if root_base not in call_ctx.sdk_vars:
        return False

    sdk_name, service_hint = call_ctx.sdk_vars[root_base]
    spec = call_ctx.specs[sdk_name]
    if (call_ctx.rel_path, fn_short_scope) in call_ctx.index.dispatch_wrappers_by_file:
        return True

    if spec.terminal_method:
        path = _resolve_terminal_chain_path(
            sdk_name, spec.terminal_method, root_attrs, steps, service_hint
        )
        if path is not None:
            calls.append(_make_sdk_call(call_ctx, path))
        return True

    call_attr = last_attr if spec.chained_resource_style else steps[0][0]
    is_subresource = bool(service_hint and service_hint in spec.subresource_attrs)
    if is_subresource:
        if spec.subresource_allow_methods and call_attr not in spec.subresource_allow_methods:
            return True
    else:
        if call_attr in spec.deny_methods:
            return True
        if spec.allow_methods and call_attr not in spec.allow_methods:
            return True

    if spec.chained_resource_style and (root_attrs or len(steps) >= 2):
        chain_parts = root_attrs + [step[0] for step in steps]
        joined = ".".join(chain_parts)
        path = f"{sdk_name}/{service_hint}.{joined}" if service_hint else f"{sdk_name}/{joined}"
    elif service_hint:
        path = f"{sdk_name}/{service_hint}.{call_attr}"
    else:
        path = f"{sdk_name}/{call_attr}"
    calls.append(_make_sdk_call(call_ctx, path))
    return True


def try_module_sdk_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    last_attr: str,
    call_ctx: SdkCallContext,
    active_specs: dict[str, SdkSpec],
    calls: list[OutboundCall],
) -> bool:
    """Handle module-style SDK calls like `stripe.Customer.create(...)`."""
    root_parts = root_text.split(".")
    root_base, root_attrs = root_parts[0], root_parts[1:]
    for sdk_name, spec in active_specs.items():
        if not (spec.module_call_style and root_base in spec.imports):
            continue
        if last_attr in spec.deny_methods or (
            spec.allow_methods and last_attr not in spec.allow_methods
        ):
            return True
        sub_parts = root_attrs + [step[0] for step in steps]
        calls.append(_make_sdk_call(call_ctx, f"{sdk_name}/{'.'.join(sub_parts)}"))
        return True
    return False
