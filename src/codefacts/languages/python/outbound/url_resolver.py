from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    attr_parts,
    call_args,
    field_text,
    is_fstring,
    node_text,
    quoted_text,
    unwrap_parens,
)
from codefacts.ts_utils import join_url_paths, split_url_base_path

if TYPE_CHECKING:
    from codefacts.languages.python.outbound.context import OutboundFileCtx


def _substitute_template(
    pattern: str,
    template: str,
    resolved_args: list[tuple[str, str]],
    config_names: set[str],
) -> list[tuple[str, str]]:
    base_out = ""
    arg_idx = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal arg_idx, base_out
        if arg_idx >= len(resolved_args):
            return match.group(0)
        arg_base, arg_path = resolved_args[arg_idx]
        arg_idx += 1
        if arg_base and match.start() == 0 and not base_out:
            base_out = arg_base
        return arg_path

    built = re.sub(pattern, _replace, template).split("?", 1)[0]
    return [(base_out, built)] if base_out else [split_url_base_path(built, config_names)]


def resolve_url_candidates(
    node: Node | None,
    file_ctx: OutboundFileCtx,
    *,
    scope: FunctionScope | None = None,
    config_objects: Mapping[str, set[str]] | None = None,
    cls_name: str = "",
) -> list[tuple[str, str]]:
    """Resolve a URL AST expression into (base_config_name, path) candidates.

    Returns an empty list when the expression cannot be resolved statically.
    """
    active_scope = scope if scope is not None else FunctionScope()
    active_cfg_objs = config_objects if config_objects is not None else file_ctx.config_objects
    src = file_ctx.src
    config_names = file_ctx.config_names

    def _lookup_config_or_self_attr(obj_text: str, attr: str) -> tuple[str, str | None]:
        if attr in active_cfg_objs.get(obj_text, ()):
            return attr, None
        if obj_text == "self" and cls_name:
            val = file_ctx.index.resolve_class_member(
                file_ctx.rel_path, cls_name, attr, file_ctx.index.class_string_attrs_by_file
            )
            return "", val
        return "", None

    def _resolve_fstring(fnode: Node) -> list[tuple[str, str]]:
        parts: list[str] = []
        base_found = ""
        # Keep a leading config var (e.g. f"{API_BASE}/v1") in base instead of inlining it
        for child in fnode.children:
            if child.type == "string_content":
                parts.append(node_text(child, src))
                continue
            if child.type != "interpolation":
                continue
            expr = child.child_by_field_name("expression")
            if expr is None:
                continue
            can_set_base = not parts and not base_found
            if expr.type == "identifier":
                identifier = node_text(expr, src)
                if identifier in config_names and can_set_base:
                    base_found = identifier
                elif identifier in active_scope.var_strings:
                    parts.append(active_scope.var_strings[identifier])
                elif identifier in file_ctx.consts:
                    parts.append(file_ctx.consts[identifier])
                else:
                    parts.append(f"{{{identifier}}}")
            elif expr.type == "attribute":
                obj_text, attr = attr_parts(expr, src)
                cfg_base, self_val = _lookup_config_or_self_attr(obj_text, attr)
                if cfg_base and can_set_base:
                    base_found = cfg_base
                elif self_val is not None:
                    if self_val in config_names and can_set_base:
                        base_found = self_val
                    else:
                        parts.append(self_val)
                else:
                    parts.append(f"{{{attr}}}")
            else:
                parts.append("{expr}")
        joined = "".join(parts).split("?", 1)[0]
        return [(base_found, joined)] if base_found else [split_url_base_path(joined, config_names)]

    def _resolve_template_args(
        arg_nodes: list[Node], depth: int, *, default_name: str = ""
    ) -> list[tuple[str, str]]:
        resolved_args: list[tuple[str, str]] = []
        for arg_node in arg_nodes:
            arg_candidates = _resolve(arg_node, depth + 1)
            if arg_candidates:
                resolved_args.append(arg_candidates[0])
            else:
                arg_name = node_text(arg_node, src).split(".")[-1] or default_name
                resolved_args.append(("", f"{{{arg_name}}}"))
        return resolved_args

    def _resolve_call(cnode: Node, depth: int) -> list[tuple[str, str]]:
        func_node = cnode.child_by_field_name("function")
        func_text = node_text(func_node, src)
        call_pos_args, _ = call_args(cnode)

        if func_node is not None and func_node.type == "attribute":
            attr = field_text(func_node, "attribute", src)
            obj_node = func_node.child_by_field_name("object")
            if attr == "format" and obj_node is not None and obj_node.type == "string":
                # Positional str.format() args only; named kwargs fall back to placeholder names.
                template = quoted_text(obj_node, src)
                resolved_args = _resolve_template_args(call_pos_args, depth, default_name="arg")
                return _substitute_template(r"\{[^}]*\}", template, resolved_args, config_names)

        if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
            left = _resolve(call_pos_args[0], depth + 1)
            right = _resolve(call_pos_args[1], depth + 1)
            if left and right:
                left_base, left_path = left[0]
                _right_base, right_path = right[0]
                return [(left_base, join_url_paths(left_path, right_path))]
        return []

    def _resolve_binary(bnode: Node, depth: int) -> list[tuple[str, str]]:
        operator_node = bnode.child_by_field_name("operator")
        operator_text = node_text(operator_node, src) if operator_node is not None else ""
        left_node = bnode.child_by_field_name("left")
        right_node = bnode.child_by_field_name("right")

        if operator_text == "%":
            if left_node is None or left_node.type != "string" or right_node is None:
                return []
            template = quoted_text(left_node, src)
            right_items = (
                list(right_node.named_children) if right_node.type == "tuple" else [right_node]
            )
            right_values = _resolve_template_args(right_items, depth)
            return _substitute_template(r"%[sd]", template, right_values, config_names)

        if operator_text == "+":
            left = _resolve(left_node, depth + 1)
            if not left:
                return []
            right = _resolve(right_node, depth + 1)
            if right:
                return [
                    (left_base, (left_path + right_path).split("?", 1)[0])
                    for left_base, left_path in left
                    for _right_base, right_path in right
                ]
            right_hint = (
                node_text(right_node, src).split("(")[0].split(".")[-1] if right_node else "param"
            )
            return [(left_base, f"{left_path}{{{right_hint}}}") for left_base, left_path in left]
        return []

    def _resolve(cur: Node | None, depth: int) -> list[tuple[str, str]]:
        unwrapped = unwrap_parens(cur)
        if unwrapped is None or depth > 5:
            return []
        if unwrapped.type == "string":
            if not is_fstring(unwrapped):
                return [split_url_base_path(quoted_text(unwrapped, src), config_names)]
            return _resolve_fstring(unwrapped)
        if unwrapped.type == "identifier":
            identifier = node_text(unwrapped, src)
            if identifier in config_names:
                return [(identifier, "")]
            if identifier in active_scope.var_exprs:
                candidates: list[tuple[str, str]] = []
                for rhs in active_scope.var_exprs[identifier]:
                    candidates.extend(_resolve(rhs, depth + 1))
                if candidates:
                    return candidates
            if identifier in file_ctx.consts:
                return [split_url_base_path(file_ctx.consts[identifier], config_names)]
            return []
        if unwrapped.type == "attribute":
            obj_text, attr = attr_parts(unwrapped, src)
            if attr in file_ctx.sdk_url_consts:
                return [("", file_ctx.sdk_url_consts[attr])]
            cfg_base, self_val = _lookup_config_or_self_attr(obj_text, attr)
            if cfg_base:
                return [(cfg_base, "")]
            if self_val is not None:
                if self_val in config_names:
                    return [(self_val, "")]
                return [split_url_base_path(self_val, config_names)]
            return []
        if unwrapped.type == "call":
            return _resolve_call(unwrapped, depth)
        if unwrapped.type == "binary_operator":
            return _resolve_binary(unwrapped, depth)
        return []

    return _resolve(node, 0)
