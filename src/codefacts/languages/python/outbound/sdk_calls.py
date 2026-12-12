"""SDK client calls, module-style SDKs, and method-dispatch wrapper extraction."""

from __future__ import annotations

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


def _resolve_method_arg(arg_node: Node, src: bytes, index: RepoIndex) -> str:
    if arg_node.type == "string":
        return strip_quotes(node_text(arg_node, src))
    if arg_node.type == "attribute":
        cls_name = node_text(arg_node.child_by_field_name("object"), src).split(".")[-1]
        attr_name = node_text(arg_node.child_by_field_name("attribute"), src)
        return index.enum_values.get((cls_name, attr_name), attr_name)
    return node_text(arg_node, src)


def try_dispatch_wrapper(
    node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    scope: FunctionScope,
    sdk_vars: dict[str, tuple[str, str]],
    specs: dict[str, SdkSpec],
) -> OutboundCall | None:
    """Resolve `make_call(client, "method", ...)` style dynamic SDK wrappers."""
    fn_text = node_text(node.child_by_field_name("function"), src).split(".")[-1]
    wspec = index.dispatch_wrappers.get(fn_text)
    if wspec is None:
        return None
    pos, _ = call_args(node)
    if wspec.obj_param_idx >= len(pos) or wspec.method_param_idx >= len(pos):
        return None
    obj_arg = pos[wspec.obj_param_idx]
    meth_str = _resolve_method_arg(pos[wspec.method_param_idx], src, index)
    if not meth_str:
        return None

    if obj_arg.type == "call":
        r0, s0 = unwind_call_chain(obj_arg, src)
        r0_text = node_text(r0, src)
        if r0_text in sdk_vars and s0:
            sname, svc = sdk_vars[r0_text]
            res = s0[0][0]
            prefix = f"{svc}.{res}" if svc else res
            return OutboundCall(
                file=rel_path,
                line=line,
                function=fn,
                protocol="http",
                method="CALL",
                base="",
                path=f"{sname}/{prefix}.{meth_str}",
            )
        if s0 and imap.has_package("googleapiclient"):
            res = s0[0][0]
            svc = next((v[1] for v in sdk_vars.values() if v[0] == "googleapiclient" and v[1]), "")
            prefix = f"{svc}.{res}" if svc else res
            return OutboundCall(
                file=rel_path,
                line=line,
                function=fn,
                protocol="http",
                method="CALL",
                base="",
                path=f"googleapiclient/{prefix}.{meth_str}",
            )
    else:
        r0_text = node_text(obj_arg, src).split(".")[0]
        if r0_text in sdk_vars:
            sname, _ = sdk_vars[r0_text]
            return OutboundCall(
                file=rel_path,
                line=line,
                function=fn,
                protocol="http",
                method="CALL",
                base="",
                path=f"{sname}/{meth_str}",
            )
        if obj_arg.type == "attribute":
            o_base = node_text(obj_arg.child_by_field_name("object"), src)
            o_attr = node_text(obj_arg.child_by_field_name("attribute"), src)
            cls_name = scope.param_types.get(o_base, "")
            attr_type = index.class_attr_types.get((cls_name, o_attr), "")
            if attr_type:
                for sname, sp in specs.items():
                    if attr_type in sp.client_classes:
                        return OutboundCall(
                            file=rel_path,
                            line=line,
                            function=fn,
                            protocol="http",
                            method="CALL",
                            base="",
                            path=f"{sname}/{meth_str}",
                        )
    return None


def try_sdk_var_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    last_attr: str,
    rel_path: str,
    line: int,
    fn: str,
    fn_short_scope: str,
    index: RepoIndex,
    sdk_vars: dict[str, tuple[str, str]],
    specs: dict[str, SdkSpec],
    calls: list[OutboundCall],
) -> bool:
    """Handle calls on bound SDK client variables (returns True if handled)."""
    root_parts = root_text.split(".")
    root_base = root_parts[0]
    root_attrs = root_parts[1:]
    if root_base not in sdk_vars:
        return False

    sname, svc_hint = sdk_vars[root_base]
    sp = specs[sname]
    if fn_short_scope in index.dispatch_wrapper_names:
        return True
    exec_idx = next((i for i, s in enumerate(steps) if s[0] == "execute"), -1)
    if sname == "googleapiclient":
        if exec_idx >= 1:
            chain_parts = root_attrs + [s[0] for s in steps[:exec_idx]]
            path = (
                f"googleapiclient/{svc_hint}.{'.'.join(chain_parts)}"
                if svc_hint
                else f"googleapiclient/{'.'.join(chain_parts)}"
            )
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="http",
                    method="CALL",
                    base="",
                    path=path,
                )
            )
        return True

    call_attr = last_attr if sp.chained_resource_style else steps[0][0]
    if call_attr in sp.deny_methods:
        return True
    if sp.allow_methods and call_attr not in sp.allow_methods:
        if not (sname == "jira" and svc_hint == "issue" and call_attr in ("update", "delete")):
            return True
    if sname == "boto3" and svc_hint:
        path = f"boto3/{svc_hint}.{call_attr}"
    elif sp.class_suffixes and svc_hint:
        path = f"{sname}/{svc_hint}.{call_attr}"
    elif sname == "jira" and svc_hint:
        path = f"jira/{svc_hint}.{call_attr}"
    elif sp.chained_resource_style and (root_attrs or len(steps) >= 2):
        chain_parts = root_attrs + [s[0] for s in steps]
        path = f"{sname}/{'.'.join(chain_parts)}"
    else:
        path = f"{sname}/{call_attr}"
    calls.append(
        OutboundCall(
            file=rel_path,
            line=line,
            function=fn,
            protocol="http",
            method="CALL",
            base="",
            path=path,
        )
    )
    return True


def try_module_sdk_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    last_attr: str,
    rel_path: str,
    line: int,
    fn: str,
    active_specs: dict[str, SdkSpec],
    calls: list[OutboundCall],
) -> bool:
    """Handle module-style SDK calls like `stripe.Customer.create(...)`."""
    root_parts = root_text.split(".")
    root_base = root_parts[0]
    root_attrs = root_parts[1:]
    for sname, sp in active_specs.items():
        if sp.module_call_style and root_base in sp.imports:
            if last_attr in sp.deny_methods or (
                sp.allow_methods and last_attr not in sp.allow_methods
            ):
                return True
            sub_parts = root_attrs + [s[0] for s in steps]
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="http",
                    method="CALL",
                    base="",
                    path=f"{sname}/{'.'.join(sub_parts)}",
                )
            )
            return True
    return False
