"""URL AST expression resolver for Python outbound_calls."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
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

if TYPE_CHECKING:
    from codefacts.languages.python.outbound.context import OutboundFileCtx


@dataclass(frozen=True)
class _UrlState:
    file: OutboundFileCtx
    scope: FunctionScope
    config_objects: Mapping[str, set[str]]
    cls_name: str = ""


def _split_url(raw: str, config_names: set[str]) -> tuple[str, str]:
    """Split a static URL string into (base_config_name, path)."""
    # Strip query strings before normalizing routes
    cleaned = raw.split("?", 1)[0].strip()
    if not cleaned:
        return "", ""
    match = re.match(r"^\{([A-Za-z_][A-Za-z0-9_]*)\}(.*)$", cleaned)
    if match and match.group(1) in config_names:
        return match.group(1), match.group(2) or ""
    if cleaned in config_names:
        return cleaned, ""
    return "", cleaned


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
    return [(base_out, built)] if base_out else [_split_url(built, config_names)]


def _lookup_self_string_attr(state: _UrlState, attr: str) -> str | None:
    if not state.cls_name:
        return None
    return state.file.index.resolve_class_member(
        state.file.rel_path, state.cls_name, attr, state.file.index.class_string_attrs_by_file
    )


def _lookup_config_or_self_attr(
    obj_text: str, attr: str, state: _UrlState
) -> tuple[str, str | None]:
    if attr in state.config_objects.get(obj_text, ()):
        return attr, None
    if obj_text == "self":
        return "", _lookup_self_string_attr(state, attr)
    return "", None


def _resolve_fstring_attr(
    expr: Node, state: _UrlState, parts: list[str], *, can_set_base: bool
) -> str:
    obj_text, attr = attr_parts(expr, state.file.src)
    cfg_base, self_val = _lookup_config_or_self_attr(obj_text, attr, state)
    if cfg_base and can_set_base:
        return cfg_base
    if self_val is not None:
        if self_val in state.file.config_names and can_set_base:
            return self_val
        parts.append(self_val)
        return ""
    parts.append(f"{{{attr}}}")
    return ""


def _resolve_fstring(node: Node, state: _UrlState) -> list[tuple[str, str]]:
    parts: list[str] = []
    base_found = ""
    src = state.file.src
    config_names = state.file.config_names
    # Keep a leading config var (e.g. f"{API_BASE}/v1") in base instead of inlining it
    for child in node.children:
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
            elif identifier in state.scope.var_strings:
                parts.append(state.scope.var_strings[identifier])
            elif identifier in state.file.consts:
                parts.append(state.file.consts[identifier])
            else:
                parts.append(f"{{{identifier}}}")
        elif expr.type == "attribute":
            found = _resolve_fstring_attr(expr, state, parts, can_set_base=can_set_base)
            if found:
                base_found = found
        else:
            parts.append("{expr}")
    joined = "".join(parts).split("?", 1)[0]
    return [(base_found, joined)] if base_found else [_split_url(joined, config_names)]


def _resolve_identifier(node: Node, state: _UrlState, depth: int) -> list[tuple[str, str]]:
    identifier = node_text(node, state.file.src)
    if identifier in state.file.config_names:
        return [(identifier, "")]
    if identifier in state.scope.var_exprs:
        candidates: list[tuple[str, str]] = []
        for rhs in state.scope.var_exprs[identifier]:
            candidates.extend(_resolve_node(rhs, state, depth + 1))
        if candidates:
            return candidates
    if identifier in state.file.consts:
        return [_split_url(state.file.consts[identifier], state.file.config_names)]
    return []


def _resolve_attribute(node: Node, state: _UrlState) -> list[tuple[str, str]]:
    obj_text, attr = attr_parts(node, state.file.src)
    if attr in state.file.sdk_url_consts:
        return [("", state.file.sdk_url_consts[attr])]
    cfg_base, self_val = _lookup_config_or_self_attr(obj_text, attr, state)
    if cfg_base:
        return [(cfg_base, "")]
    if self_val is not None:
        if self_val in state.file.config_names:
            return [(self_val, "")]
        return [_split_url(self_val, state.file.config_names)]
    return []


def _resolve_template_args(
    arg_nodes: list[Node],
    state: _UrlState,
    depth: int,
    *,
    default_name: str = "",
) -> list[tuple[str, str]]:
    resolved_args: list[tuple[str, str]] = []
    for arg_node in arg_nodes:
        arg_candidates = _resolve_node(arg_node, state, depth + 1)
        if arg_candidates:
            resolved_args.append(arg_candidates[0])
        else:
            arg_name = node_text(arg_node, state.file.src).split(".")[-1] or default_name
            resolved_args.append(("", f"{{{arg_name}}}"))
    return resolved_args


def _resolve_call_url(node: Node, state: _UrlState, depth: int) -> list[tuple[str, str]]:
    src = state.file.src
    func_node = node.child_by_field_name("function")
    func_text = node_text(func_node, src)
    call_pos_args, _ = call_args(node)

    if func_node is not None and func_node.type == "attribute":
        attr = field_text(func_node, "attribute", src)
        obj_node = func_node.child_by_field_name("object")
        if attr == "format" and obj_node is not None and obj_node.type == "string":
            # TODO: support named placeholders in str.format(**kwargs)
            template = quoted_text(obj_node, src)
            resolved_args = _resolve_template_args(call_pos_args, state, depth, default_name="arg")
            return _substitute_template(
                r"\{[^}]*\}", template, resolved_args, state.file.config_names
            )

    if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
        left = _resolve_node(call_pos_args[0], state, depth + 1)
        right = _resolve_node(call_pos_args[1], state, depth + 1)
        if left and right:
            left_base, left_path = left[0]
            _right_base, right_path = right[0]
            joined = (
                (left_path.rstrip("/") + "/" + right_path.lstrip("/")) if left_path else right_path
            )
            return [(left_base, joined.split("?", 1)[0])]
    return []


def _resolve_binary_url(node: Node, state: _UrlState, depth: int) -> list[tuple[str, str]]:
    src = state.file.src
    operator_node = node.child_by_field_name("operator")
    operator_text = node_text(operator_node, src) if operator_node is not None else ""
    left_node = node.child_by_field_name("left")
    right_node = node.child_by_field_name("right")

    if operator_text == "%":
        if left_node is None or left_node.type != "string" or right_node is None:
            return []
        template = quoted_text(left_node, src)
        right_items = (
            list(right_node.named_children) if right_node.type == "tuple" else [right_node]
        )
        right_values = _resolve_template_args(right_items, state, depth)
        return _substitute_template(r"%[sd]", template, right_values, state.file.config_names)

    if operator_text == "+":
        left = _resolve_node(left_node, state, depth + 1)
        if not left:
            return []
        right = _resolve_node(right_node, state, depth + 1)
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


def _resolve_node(node: Node | None, state: _UrlState, depth: int) -> list[tuple[str, str]]:
    unwrapped = unwrap_parens(node)
    if unwrapped is None or depth > 5:
        return []
    if unwrapped.type == "string":
        if not is_fstring(unwrapped):
            return [_split_url(quoted_text(unwrapped, state.file.src), state.file.config_names)]
        return _resolve_fstring(unwrapped, state)
    if unwrapped.type == "identifier":
        return _resolve_identifier(unwrapped, state, depth)
    if unwrapped.type == "attribute":
        return _resolve_attribute(unwrapped, state)
    if unwrapped.type == "call":
        return _resolve_call_url(unwrapped, state, depth)
    if unwrapped.type == "binary_operator":
        return _resolve_binary_url(unwrapped, state, depth)
    return []


def resolve_url_candidates(
    node: Node | None,
    file_ctx: OutboundFileCtx,
    *,
    scope: FunctionScope | None = None,
    config_objects: Mapping[str, set[str]] | None = None,
    cls_name: str = "",
) -> list[tuple[str, str]]:
    """Resolve URL AST node into a list of (base, path) candidates; empty if unresolved."""
    state = _UrlState(
        file=file_ctx,
        scope=scope if scope is not None else FunctionScope(),
        config_objects=config_objects if config_objects is not None else file_ctx.config_objects,
        cls_name=cls_name,
    )
    return _resolve_node(node, state, 0)
