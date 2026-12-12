"""URL AST expression resolver for Python outbound_calls."""

from __future__ import annotations

import re
from collections.abc import Mapping

from tree_sitter import Node

from codefacts.languages.python.ast_utils import FunctionScope, call_args, node_text, strip_quotes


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


def _resolve_fstring(
    node: Node,
    src: bytes,
    scope: FunctionScope,
    consts: Mapping[str, str],
    config_names: set[str],
    class_string_attrs: dict[tuple[str, str], str] | None,
    cls_name: str,
) -> list[tuple[str, str]]:
    parts: list[str] = []
    base_found = ""
    for child in node.children:
        if child.type == "string_content":
            parts.append(node_text(child, src))
        elif child.type == "interpolation":
            expr = child.child_by_field_name("expression")
            if expr is not None and expr.type == "identifier":
                identifier = node_text(expr, src)
                if identifier in config_names and not parts and not base_found:
                    base_found = identifier
                elif identifier in scope.var_strings:
                    parts.append(scope.var_strings[identifier])
                elif identifier in consts:
                    parts.append(consts[identifier])
                else:
                    parts.append(f"{{{identifier}}}")
            elif expr is not None and expr.type == "attribute":
                attr = node_text(expr.child_by_field_name("attribute"), src)
                obj_text = node_text(expr.child_by_field_name("object"), src)
                if attr in config_names and not parts and not base_found:
                    base_found = attr
                elif (
                    obj_text == "self"
                    and class_string_attrs
                    and (cls_name, attr) in class_string_attrs
                ):
                    value = class_string_attrs[(cls_name, attr)]
                    if value in config_names and not parts and not base_found:
                        base_found = value
                    else:
                        parts.append(value)
                else:
                    parts.append(f"{{{attr}}}")
            elif expr is not None:
                parts.append("{expr}")
    joined = "".join(parts).split("?", 1)[0]
    if base_found:
        return [(base_found, joined)]
    return [split_url(joined, config_names)]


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
    if node is None or depth > 5:
        return []
    if node.type == "parenthesized_expression":
        for child in node.named_children:
            return resolve_url_candidates(
                child,
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                class_string_attrs,
                cls_name,
                depth + 1,
            )
        return []
    if node.type == "string":
        if not any(c.type == "interpolation" for c in node.children):
            return [split_url(strip_quotes(node_text(node, src)), config_names)]
        return _resolve_fstring(
            node, src, scope, consts, config_names, class_string_attrs, cls_name
        )
    if node.type == "identifier":
        identifier = node_text(node, src)
        if identifier in config_names:
            return [(identifier, "")]
        if identifier in scope.var_exprs:
            candidates: list[tuple[str, str]] = []
            for rhs in scope.var_exprs[identifier]:
                candidates.extend(
                    resolve_url_candidates(
                        rhs,
                        src,
                        scope,
                        consts,
                        config_names,
                        sdk_url_consts,
                        class_string_attrs,
                        cls_name,
                        depth + 1,
                    )
                )
            if candidates:
                return candidates
        if identifier in consts:
            return [split_url(consts[identifier], config_names)]
        return []
    if node.type == "attribute":
        attr = node_text(node.child_by_field_name("attribute"), src)
        obj_text = node_text(node.child_by_field_name("object"), src)
        if attr in sdk_url_consts:
            return [("", sdk_url_consts[attr])]
        if attr in config_names:
            return [(attr, "")]
        if obj_text == "self" and class_string_attrs and (cls_name, attr) in class_string_attrs:
            value = class_string_attrs[(cls_name, attr)]
            return [(value, "")] if value in config_names else [split_url(value, config_names)]
        return []
    if node.type == "call":
        func_node = node.child_by_field_name("function")
        func_text = node_text(func_node, src)
        call_pos_args, _ = call_args(node)
        if func_node is not None and func_node.type == "attribute":
            attr = node_text(func_node.child_by_field_name("attribute"), src)
            obj_node = func_node.child_by_field_name("object")
            if attr == "format" and obj_node is not None and obj_node.type == "string":
                template = strip_quotes(node_text(obj_node, src))
                resolved_args: list[tuple[str, str]] = []
                for arg_node in call_pos_args:
                    arg_candidates = resolve_url_candidates(
                        arg_node,
                        src,
                        scope,
                        consts,
                        config_names,
                        sdk_url_consts,
                        class_string_attrs,
                        cls_name,
                        depth + 1,
                    )
                    if arg_candidates:
                        resolved_args.append(arg_candidates[0])
                    else:
                        arg_name = node_text(arg_node, src).split(".")[-1] or "arg"
                        resolved_args.append(("", f"{{{arg_name}}}"))
                base_out = ""
                arg_idx = 0

                def _sub_fmt(match: re.Match[str]) -> str:
                    nonlocal arg_idx, base_out
                    if arg_idx < len(resolved_args):
                        arg_base, arg_path = resolved_args[arg_idx]
                        arg_idx += 1
                        if arg_base and match.start() == 0 and not base_out:
                            base_out = arg_base
                            return arg_path
                        return arg_path
                    return match.group(0)

                built = re.sub(r"\{[^}]*\}", _sub_fmt, template).split("?", 1)[0]
                return [(base_out, built)] if base_out else [split_url(built, config_names)]
        if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
            left = resolve_url_candidates(
                call_pos_args[0],
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                class_string_attrs,
                cls_name,
                depth + 1,
            )
            right = resolve_url_candidates(
                call_pos_args[1],
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                class_string_attrs,
                cls_name,
                depth + 1,
            )
            if left and right:
                left_base, left_path = left[0]
                _right_base, right_path = right[0]
                joined = (
                    (left_path.rstrip("/") + "/" + right_path.lstrip("/"))
                    if left_path
                    else right_path
                )
                return [(left_base, joined.split("?", 1)[0])]
        return []
    if node.type == "binary_operator":
        operator_node = node.child_by_field_name("operator")
        operator_text = node_text(operator_node, src) if operator_node is not None else ""
        if operator_text == "%":
            left_node = node.child_by_field_name("left")
            right_node = node.child_by_field_name("right")
            if left_node is not None and left_node.type == "string" and right_node is not None:
                template = strip_quotes(node_text(left_node, src))
                right_items = (
                    list(right_node.named_children)
                    if right_node.type == "tuple"
                    else [right_node]
                )
                right_values: list[tuple[str, str]] = []
                for item_node in right_items:
                    item_candidates = resolve_url_candidates(
                        item_node,
                        src,
                        scope,
                        consts,
                        config_names,
                        sdk_url_consts,
                        class_string_attrs,
                        cls_name,
                        depth + 1,
                    )
                    right_values.append(
                        item_candidates[0]
                        if item_candidates
                        else ("", f"{{{node_text(item_node, src).split('.')[-1]}}}")
                    )
                base_out = ""
                item_idx = 0

                def _sub_pct(match: re.Match[str]) -> str:
                    nonlocal item_idx, base_out
                    if item_idx < len(right_values):
                        item_base, item_path = right_values[item_idx]
                        item_idx += 1
                        if item_base and match.start() == 0 and not base_out:
                            base_out = item_base
                            return item_path
                        return item_path
                    return match.group(0)

                built = re.sub(r"%[sd]", _sub_pct, template).split("?", 1)[0]
                return [(base_out, built)] if base_out else [split_url(built, config_names)]
        if operator_text == "+":
            left = resolve_url_candidates(
                node.child_by_field_name("left"),
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                class_string_attrs,
                cls_name,
                depth + 1,
            )
            if not left:
                return []
            right = resolve_url_candidates(
                node.child_by_field_name("right"),
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                class_string_attrs,
                cls_name,
                depth + 1,
            )
            if right:
                results: list[tuple[str, str]] = []
                for left_base, left_path in left:
                    for _right_base, right_path in right:
                        results.append((left_base, (left_path + right_path).split("?", 1)[0]))
                return results
            right_node = node.child_by_field_name("right")
            right_hint = (
                node_text(right_node, src).split("(")[0].split(".")[-1]
                if right_node
                else "param"
            )
            return [(left_base, f"{left_path}{{{right_hint}}}") for left_base, left_path in left]
    return []
