"""URL AST expression resolver for Python outbound_calls."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from codefacts.languages.python.ast_utils import FunctionScope, call_args, node_text, strip_quotes


@dataclass(frozen=True)
class _UrlResolveCtx:
    src: bytes
    scope: FunctionScope
    consts: Mapping[str, str]
    config_names: set[str]
    sdk_url_consts: dict[str, str]
    class_string_attrs: dict[tuple[str, str], str] | None
    cls_name: str


def split_url(raw: str, config_names: set[str]) -> tuple[str, str]:
    """Split a static URL string into (base_config_name, path)."""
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
    return [(base_out, built)] if base_out else [split_url(built, config_names)]


def _resolve_fstring_attr(
    expr: Node, uctx: _UrlResolveCtx, parts: list[str], *, can_set_base: bool
) -> str:
    attr = node_text(expr.child_by_field_name("attribute"), uctx.src)
    obj_text = node_text(expr.child_by_field_name("object"), uctx.src)
    if attr in uctx.config_names and can_set_base:
        return attr
    if (
        obj_text == "self"
        and uctx.class_string_attrs
        and (uctx.cls_name, attr) in uctx.class_string_attrs
    ):
        value = uctx.class_string_attrs[(uctx.cls_name, attr)]
        if value in uctx.config_names and can_set_base:
            return value
        parts.append(value)
        return ""
    parts.append(f"{{{attr}}}")
    return ""


def _resolve_fstring(node: Node, uctx: _UrlResolveCtx) -> list[tuple[str, str]]:
    parts: list[str] = []
    base_found = ""
    for child in node.children:
        if child.type == "string_content":
            parts.append(node_text(child, uctx.src))
            continue
        if child.type != "interpolation":
            continue
        expr = child.child_by_field_name("expression")
        if expr is None:
            continue
        can_set_base = not parts and not base_found
        if expr.type == "identifier":
            identifier = node_text(expr, uctx.src)
            if identifier in uctx.config_names and can_set_base:
                base_found = identifier
            elif identifier in uctx.scope.var_strings:
                parts.append(uctx.scope.var_strings[identifier])
            elif identifier in uctx.consts:
                parts.append(uctx.consts[identifier])
            else:
                parts.append(f"{{{identifier}}}")
        elif expr.type == "attribute":
            found = _resolve_fstring_attr(expr, uctx, parts, can_set_base=can_set_base)
            if found:
                base_found = found
        else:
            parts.append("{expr}")
    joined = "".join(parts).split("?", 1)[0]
    return [(base_found, joined)] if base_found else [split_url(joined, uctx.config_names)]


def _resolve_identifier(node: Node, uctx: _UrlResolveCtx, depth: int) -> list[tuple[str, str]]:
    identifier = node_text(node, uctx.src)
    if identifier in uctx.config_names:
        return [(identifier, "")]
    if identifier in uctx.scope.var_exprs:
        candidates: list[tuple[str, str]] = []
        for rhs in uctx.scope.var_exprs[identifier]:
            candidates.extend(_resolve_node(rhs, uctx, depth + 1))
        if candidates:
            return candidates
    if identifier in uctx.consts:
        return [split_url(uctx.consts[identifier], uctx.config_names)]
    return []


def _resolve_attribute(node: Node, uctx: _UrlResolveCtx) -> list[tuple[str, str]]:
    attr = node_text(node.child_by_field_name("attribute"), uctx.src)
    obj_text = node_text(node.child_by_field_name("object"), uctx.src)
    if attr in uctx.sdk_url_consts:
        return [("", uctx.sdk_url_consts[attr])]
    if attr in uctx.config_names:
        return [(attr, "")]
    if (
        obj_text == "self"
        and uctx.class_string_attrs
        and (uctx.cls_name, attr) in uctx.class_string_attrs
    ):
        value = uctx.class_string_attrs[(uctx.cls_name, attr)]
        if value in uctx.config_names:
            return [(value, "")]
        return [split_url(value, uctx.config_names)]
    return []


def _resolve_call_url(node: Node, uctx: _UrlResolveCtx, depth: int) -> list[tuple[str, str]]:
    func_node = node.child_by_field_name("function")
    func_text = node_text(func_node, uctx.src)
    call_pos_args, _ = call_args(node)

    if func_node is not None and func_node.type == "attribute":
        attr = node_text(func_node.child_by_field_name("attribute"), uctx.src)
        obj_node = func_node.child_by_field_name("object")
        if attr == "format" and obj_node is not None and obj_node.type == "string":
            template = strip_quotes(node_text(obj_node, uctx.src))
            resolved_args: list[tuple[str, str]] = []
            for arg_node in call_pos_args:
                arg_candidates = _resolve_node(arg_node, uctx, depth + 1)
                if arg_candidates:
                    resolved_args.append(arg_candidates[0])
                else:
                    arg_name = node_text(arg_node, uctx.src).split(".")[-1] or "arg"
                    resolved_args.append(("", f"{{{arg_name}}}"))
            return _substitute_template(r"\{[^}]*\}", template, resolved_args, uctx.config_names)

    if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
        left = _resolve_node(call_pos_args[0], uctx, depth + 1)
        right = _resolve_node(call_pos_args[1], uctx, depth + 1)
        if left and right:
            left_base, left_path = left[0]
            _right_base, right_path = right[0]
            joined = (
                (left_path.rstrip("/") + "/" + right_path.lstrip("/")) if left_path else right_path
            )
            return [(left_base, joined.split("?", 1)[0])]
    return []


def _resolve_binary_url(node: Node, uctx: _UrlResolveCtx, depth: int) -> list[tuple[str, str]]:
    operator_node = node.child_by_field_name("operator")
    operator_text = node_text(operator_node, uctx.src) if operator_node is not None else ""
    left_node = node.child_by_field_name("left")
    right_node = node.child_by_field_name("right")

    if operator_text == "%":
        if left_node is None or left_node.type != "string" or right_node is None:
            return []
        template = strip_quotes(node_text(left_node, uctx.src))
        right_items = (
            list(right_node.named_children) if right_node.type == "tuple" else [right_node]
        )
        right_values: list[tuple[str, str]] = []
        for item_node in right_items:
            item_candidates = _resolve_node(item_node, uctx, depth + 1)
            right_values.append(
                item_candidates[0]
                if item_candidates
                else ("", f"{{{node_text(item_node, uctx.src).split('.')[-1]}}}")
            )
        return _substitute_template(r"%[sd]", template, right_values, uctx.config_names)

    if operator_text == "+":
        left = _resolve_node(left_node, uctx, depth + 1)
        if not left:
            return []
        right = _resolve_node(right_node, uctx, depth + 1)
        if right:
            return [
                (left_base, (left_path + right_path).split("?", 1)[0])
                for left_base, left_path in left
                for _right_base, right_path in right
            ]
        right_hint = (
            node_text(right_node, uctx.src).split("(")[0].split(".")[-1] if right_node else "param"
        )
        return [(left_base, f"{left_path}{{{right_hint}}}") for left_base, left_path in left]
    return []


def _resolve_node(node: Node | None, uctx: _UrlResolveCtx, depth: int) -> list[tuple[str, str]]:
    if node is None or depth > 5:
        return []
    if node.type == "parenthesized_expression":
        return _resolve_node(node.named_children[0], uctx, depth + 1) if node.named_children else []
    if node.type == "string":
        if not any(c.type == "interpolation" for c in node.children):
            return [split_url(strip_quotes(node_text(node, uctx.src)), uctx.config_names)]
        return _resolve_fstring(node, uctx)
    if node.type == "identifier":
        return _resolve_identifier(node, uctx, depth)
    if node.type == "attribute":
        return _resolve_attribute(node, uctx)
    if node.type == "call":
        return _resolve_call_url(node, uctx, depth)
    if node.type == "binary_operator":
        return _resolve_binary_url(node, uctx, depth)
    return []


def resolve_url_candidates(
    node: Node | None,
    src: bytes,
    scope: FunctionScope,
    consts: Mapping[str, str],
    config_names: set[str],
    sdk_url_consts: dict[str, str],
    class_string_attrs: dict[tuple[str, str], str] | None = None,
    cls_name: str = "",
    depth: int = 0,
) -> list[tuple[str, str]]:
    """Resolve URL AST node into a list of (base, path) candidates; empty if unresolved."""
    uctx = _UrlResolveCtx(
        src=src,
        scope=scope,
        consts=consts,
        config_names=config_names,
        sdk_url_consts=sdk_url_consts,
        class_string_attrs=class_string_attrs,
        cls_name=cls_name,
    )
    return _resolve_node(node, uctx, depth)
