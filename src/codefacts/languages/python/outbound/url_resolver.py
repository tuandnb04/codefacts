"""Static URL expression resolver for Python outbound_calls."""

import re
from collections.abc import Mapping

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    attr_parts,
    call_args,
    contains_identifier,
    field_text,
    is_fstring,
    node_text,
    quoted_text,
    unwrap_parens,
)
from codefacts.languages.python.outbound.context import OutboundFileCtx
from codefacts.ts_utils import join_url_paths, split_url_base_path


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


def _substitute_format_template(
    template: str,
    resolved_pos: list[tuple[str, str]],
    resolved_kw: dict[str, tuple[str, str]],
    config_names: set[str],
) -> list[tuple[str, str]]:
    base_out = ""
    auto_idx = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal auto_idx, base_out
        spec = match.group(1)
        field_key = spec.split("!", 1)[0].split(":", 1)[0].strip()
        picked: tuple[str, str] | None = None
        if field_key == "":
            if auto_idx < len(resolved_pos):
                picked = resolved_pos[auto_idx]
                auto_idx += 1
        elif field_key.isdigit():
            pos_i = int(field_key)
            if pos_i < len(resolved_pos):
                picked = resolved_pos[pos_i]
        elif field_key in resolved_kw:
            picked = resolved_kw[field_key]
        if picked is None:
            return match.group(0)
        arg_base, arg_path = picked
        if arg_base and match.start() == 0 and not base_out:
            base_out = arg_base
        return arg_path

    built = re.sub(r"\{([^}]*)\}", _replace, template).split("?", 1)[0]
    return [(base_out, built)] if base_out else [split_url_base_path(built, config_names)]


def _placeholder_hint(rhs_node: Node | None, src: bytes) -> str:
    if rhs_node is None:
        return "param"
    cur = unwrap_parens(rhs_node)
    if cur is None:
        return "param"
    if cur.type == "call":
        fn = cur.child_by_field_name("function")
        if fn is not None:
            return node_text(fn, src).split(".")[-1] or "param"
    if cur.type == "attribute":
        return field_text(cur, "attribute", src) or "param"
    return node_text(cur, src).split(".")[-1] or "param"


def _apply_strip(text: str, method: str, chars: str | None) -> str:
    if method == "rstrip":
        return text.rstrip(chars)
    if method == "lstrip":
        return text.lstrip(chars)
    return text.strip(chars)


def _is_from_sdk_packages(obj_text: str, packages: tuple[str, ...], imap: ImportMap) -> bool:
    if not obj_text:
        return False
    root = obj_text.split(".", 1)[0]
    if any(root == pkg or obj_text == pkg or obj_text.startswith(pkg + ".") for pkg in packages):
        return True
    mod = imap.symbols.get(root, ("", ""))[0] or imap.module_aliases.get(root, "")
    return bool(mod and any(mod == pkg or mod.startswith(pkg + ".") for pkg in packages))


class _UrlResolver:
    def __init__(
        self,
        file_ctx: OutboundFileCtx,
        scope: FunctionScope,
        config_objects: Mapping[str, set[str]],
        cls_name: str,
    ) -> None:
        self.file_ctx = file_ctx
        self.scope = scope
        self.config_objects = config_objects
        self.cls_name = cls_name
        self.src = file_ctx.src
        self.config_names = file_ctx.config_names

    def _lookup_config_or_self_attr(self, obj_text: str, attr: str) -> tuple[str, str | None]:
        if attr in self.config_objects.get(obj_text, ()):
            return attr, None
        if obj_text == "self" and self.cls_name:
            val = self.file_ctx.index.resolve_class_member(
                self.file_ctx.rel_path,
                self.cls_name,
                attr,
                self.file_ctx.index.class_string_attrs_by_file,
            )
            return "", val
        return "", None

    def _resolve_fstring(
        self, fnode: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        parts: list[str] = []
        base_found = ""
        # Keep a leading config var (e.g. f"{API_BASE}/v1") in base instead of inlining it
        for child in fnode.children:
            if child.type == "string_content":
                parts.append(node_text(child, self.src))
                continue
            if child.type != "interpolation":
                continue
            expr = unwrap_parens(child.child_by_field_name("expression"))
            if expr is None:
                continue
            can_set_base = not parts and not base_found
            if expr.type == "identifier":
                identifier = node_text(expr, self.src)
                if identifier in self.config_names and can_set_base:
                    base_found = identifier
                elif identifier in self.scope.var_strings:
                    parts.append(self.scope.var_strings[identifier])
                elif identifier in self.scope.var_exprs:
                    resolved = self.resolve(expr, depth + 1, var_limits)
                    if resolved:
                        r_base, r_path = resolved[0]
                        if r_base and can_set_base:
                            base_found = r_base
                        if r_path:
                            parts.append(r_path)
                    else:
                        parts.append(f"{{{identifier}}}")
                elif identifier in self.file_ctx.consts:
                    parts.append(self.file_ctx.consts[identifier])
                else:
                    parts.append(f"{{{identifier}}}")
            elif expr.type == "attribute":
                obj_text, attr = attr_parts(expr, self.src)
                cfg_base, self_val = self._lookup_config_or_self_attr(obj_text, attr)
                if cfg_base and can_set_base:
                    base_found = cfg_base
                elif self_val is not None:
                    if self_val in self.config_names and can_set_base:
                        base_found = self_val
                    else:
                        parts.append(self_val)
                else:
                    parts.append(f"{{{attr}}}")
            elif expr.type == "call":
                resolved = self._resolve_call(expr, depth + 1, var_limits)
                if resolved:
                    r_base, r_path = resolved[0]
                    if r_base and can_set_base:
                        base_found = r_base
                    if r_path:
                        parts.append(r_path)
                else:
                    parts.append("{expr}")
            else:
                parts.append("{expr}")
        joined = "".join(parts).split("?", 1)[0]
        return (
            [(base_found, joined)]
            if base_found
            else [split_url_base_path(joined, self.config_names)]
        )

    def _resolve_template_args(
        self,
        arg_nodes: list[Node],
        depth: int,
        var_limits: Mapping[str, int],
        *,
        default_name: str = "",
    ) -> list[tuple[str, str]]:
        resolved_args: list[tuple[str, str]] = []
        for arg_node in arg_nodes:
            arg_candidates = self.resolve(arg_node, depth + 1, var_limits)
            if arg_candidates:
                resolved_args.append(arg_candidates[0])
            else:
                arg_name = node_text(arg_node, self.src).split(".")[-1] or default_name
                resolved_args.append(("", f"{{{arg_name}}}"))
        return resolved_args

    def _resolve_call(
        self, cnode: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        func_node = cnode.child_by_field_name("function")
        func_text = node_text(func_node, self.src)
        call_pos_args, call_kw_args = call_args(cnode)

        if func_text == "str" and len(call_pos_args) == 1:
            return self.resolve(call_pos_args[0], depth + 1, var_limits)

        if func_node is not None and func_node.type == "attribute":
            attr = field_text(func_node, "attribute", self.src)
            obj_node = func_node.child_by_field_name("object")
            if attr in ("rstrip", "lstrip", "strip") and obj_node is not None:
                obj_cands = self.resolve(obj_node, depth + 1, var_limits)
                if obj_cands:
                    chars = (
                        quoted_text(call_pos_args[0], self.src)
                        if call_pos_args and call_pos_args[0].type == "string"
                        else None
                    )
                    return [(b, _apply_strip(p, attr, chars) if p else "") for b, p in obj_cands]
            if attr == "format" and obj_node is not None and obj_node.type == "string":
                template = quoted_text(obj_node, self.src)
                resolved_pos = self._resolve_template_args(
                    call_pos_args, depth, var_limits, default_name="arg"
                )
                resolved_kw = {
                    k: self._resolve_template_args([v], depth, var_limits, default_name=k)[0]
                    for k, v in call_kw_args.items()
                }
                return _substitute_format_template(
                    template, resolved_pos, resolved_kw, self.config_names
                )

        if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
            left = self.resolve(call_pos_args[0], depth + 1, var_limits)
            right = self.resolve(call_pos_args[1], depth + 1, var_limits)
            if left and right:
                left_base, left_path = left[0]
                _right_base, right_path = right[0]
                return [(left_base, join_url_paths(left_path, right_path))]
        return []

    def _concat_node(
        self,
        base_cands: list[tuple[str, str]],
        rhs_node: Node | None,
        depth: int,
        var_limits: Mapping[str, int],
    ) -> list[tuple[str, str]]:
        right = self.resolve(rhs_node, depth + 1, var_limits)
        if right:
            return [
                (left_base, (left_path + right_path).split("?", 1)[0])
                for left_base, left_path in base_cands
                for _right_base, right_path in right
            ]
        right_hint = _placeholder_hint(rhs_node, self.src)
        return [(left_base, f"{left_path}{{{right_hint}}}") for left_base, left_path in base_cands]

    def _resolve_binary(
        self, bnode: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        operator_node = bnode.child_by_field_name("operator")
        operator_text = node_text(operator_node, self.src) if operator_node is not None else ""
        left_node = bnode.child_by_field_name("left")
        right_node = bnode.child_by_field_name("right")

        if operator_text == "%":
            if left_node is None or left_node.type != "string" or right_node is None:
                return []
            template = quoted_text(left_node, self.src)
            right_items = (
                list(right_node.named_children) if right_node.type == "tuple" else [right_node]
            )
            right_values = self._resolve_template_args(right_items, depth, var_limits)
            return _substitute_template(r"%[sd]", template, right_values, self.config_names)

        if operator_text == "+":
            left = self.resolve(left_node, depth + 1, var_limits)
            if not left:
                return []
            return self._concat_node(left, right_node, depth, var_limits)
        return []

    def _resolve_identifier(
        self, identifier: str, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        if identifier in self.config_names:
            return [(identifier, "")]
        if identifier in self.scope.var_exprs:
            rhs_list = self.scope.var_exprs[identifier]
            limit = var_limits.get(identifier, len(rhs_list))
            if limit <= 0:
                return []
            active_slice = rhs_list[:limit]
            candidates: list[tuple[str, str]] = []
            if contains_identifier(active_slice[-1], identifier, self.src):
                candidates = self.resolve(
                    active_slice[-1], depth + 1, {**var_limits, identifier: limit - 1}
                )
            else:
                for idx, rhs in enumerate(active_slice):
                    sub_limit = idx if contains_identifier(rhs, identifier, self.src) else 0
                    for cand in self.resolve(rhs, depth + 1, {**var_limits, identifier: sub_limit}):
                        if cand not in candidates:
                            candidates.append(cand)
            if candidates:
                if limit == len(rhs_list):
                    for aug_node in self.scope.var_augments.get(identifier, ()):
                        candidates = self._concat_node(candidates, aug_node, depth, var_limits)
                return candidates
        if identifier in self.file_ctx.consts:
            return [split_url_base_path(self.file_ctx.consts[identifier], self.config_names)]
        return []

    def resolve(
        self, cur: Node | None, depth: int = 0, var_limits: Mapping[str, int] | None = None
    ) -> list[tuple[str, str]]:
        unwrapped = unwrap_parens(cur)
        if unwrapped is None or depth > 5:
            return []
        limits = var_limits if var_limits is not None else {}
        if unwrapped.type == "string":
            if not is_fstring(unwrapped):
                return [split_url_base_path(quoted_text(unwrapped, self.src), self.config_names)]
            return self._resolve_fstring(unwrapped, depth, limits)
        if unwrapped.type == "identifier":
            return self._resolve_identifier(node_text(unwrapped, self.src), depth, limits)
        if unwrapped.type == "attribute":
            obj_text, attr = attr_parts(unwrapped, self.src)
            if attr in self.file_ctx.sdk_url_consts:
                sdk_pkgs, sdk_url = self.file_ctx.sdk_url_consts[attr]
                # Verify the receiver originates from the SDK package.
                if _is_from_sdk_packages(obj_text, sdk_pkgs, self.file_ctx.imap):
                    return [("", sdk_url)]
            cfg_base, self_val = self._lookup_config_or_self_attr(obj_text, attr)
            if cfg_base:
                return [(cfg_base, "")]
            if self_val is not None:
                if self_val in self.config_names:
                    return [(self_val, "")]
                return [split_url_base_path(self_val, self.config_names)]
            return []
        if unwrapped.type == "call":
            return self._resolve_call(unwrapped, depth, limits)
        if unwrapped.type == "binary_operator":
            return self._resolve_binary(unwrapped, depth, limits)
        return []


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
    return _UrlResolver(file_ctx, active_scope, active_cfg_objs, cls_name).resolve(node)
