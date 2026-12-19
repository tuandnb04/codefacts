"""Static URL expression resolver for Python outbound_calls."""

from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    attr_parts,
    call_args,
    is_fstring,
    quoted_text,
    sub_format_fields,
    sub_percent_fields,
    unwrap_parens,
)
from codefacts.languages.python.constants import URL_SCHEME_PREFIXES
from codefacts.languages.python.outbound.context import OutboundFileCtx
from codefacts.ts_utils import (
    contains_identifier,
    field_text,
    join_url_paths,
    node_text,
    split_url_base_path,
)

_MAX_URL_DEPTH = 5
_MAX_URL_BRANCHES = 16


def _substitute_format_template(
    template: str,
    resolved_pos: list[tuple[str, str]],
    resolved_kw: dict[str, tuple[str, str]],
    config_names: set[str],
) -> list[tuple[str, str]]:
    base_out = ""

    def _pick(picked: tuple[str, str], start: int) -> str:
        nonlocal base_out
        arg_base, arg_path = picked
        if arg_base and start == 0 and not base_out:
            base_out = arg_base
        return arg_path

    built = sub_format_fields(
        template,
        lambda idx, start: _pick(resolved_pos[idx], start) if idx < len(resolved_pos) else None,
        lambda key, start: _pick(resolved_kw[key], start) if key in resolved_kw else None,
    ).split("?", 1)[0]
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


def _is_from_sdk_packages(obj_text: str, packages: tuple[str, ...], imap: ImportMap) -> bool:
    if not obj_text:
        return False
    root = obj_text.split(".", 1)[0]
    if any(root == pkg or obj_text == pkg or obj_text.startswith(pkg + ".") for pkg in packages):
        return True
    mod = imap.symbols.get(root, ("", ""))[0] or imap.module_aliases.get(root, "")
    return bool(mod and any(mod == pkg or mod.startswith(pkg + ".") for pkg in packages))


def _finalize_url_states(
    states: list[tuple[str, str]], config_names: set[str]
) -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []
    for base_found, joined_raw in states:
        joined = joined_raw.split("?", 1)[0]
        item = (base_found, joined) if base_found else split_url_base_path(joined, config_names)
        if item not in results:
            results.append(item)
    return results


def _append_url_segments(
    states: list[tuple[str, str]],
    additions: list[tuple[str, str]],
    *,
    cap: int = _MAX_URL_BRANCHES,
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for cur_base, cur_path in states:
        for add_base, add_path in additions:
            next_base = cur_base
            if not cur_path and not cur_base and add_base:
                next_base = add_base
            next_state = (next_base, cur_path + add_path)
            if next_state not in seen:
                seen.add(next_state)
                out.append(next_state)
                if len(out) >= cap:
                    return out
    return out


def _set_leading_config_base(
    states: list[tuple[str, str]], config_name: str
) -> list[tuple[str, str]] | None:
    if not any(not b and (not p or p in URL_SCHEME_PREFIXES) for b, p in states):
        return None
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for base_val, path_val in states:
        next_state = (
            (config_name, "")
            if (not base_val and (not path_val or path_val in URL_SCHEME_PREFIXES))
            else (base_val, f"{path_val}{{{config_name}}}")
        )
        if next_state not in seen:
            seen.add(next_state)
            out.append(next_state)
            if len(out) >= _MAX_URL_BRANCHES:
                break
    return out


@dataclass(slots=True)
class _UrlResolver:
    file_ctx: OutboundFileCtx
    scope: FunctionScope
    config_objects: Mapping[str, set[str]]
    cls_name: str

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
        self, fstring_node: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        src = self.file_ctx.src
        config_names = self.file_ctx.config_names
        states: list[tuple[str, str]] = [("", "")]
        # Only promote a config variable to `base` when it leads the URL or follows a scheme.
        for child in fstring_node.children:
            if child.type == "string_content":
                states = _append_url_segments(states, [("", node_text(child, src))])
                continue
            if child.type != "interpolation":
                continue
            expr = unwrap_parens(child.child_by_field_name("expression"))
            if expr is None:
                continue
            if expr.type == "identifier":
                identifier = node_text(expr, src)
                if identifier in config_names:
                    led = _set_leading_config_base(states, identifier)
                    if led is not None:
                        states = led
                        continue
                if (
                    identifier in self.scope.var_strings
                    and len(self.scope.var_exprs.get(identifier, ())) <= 1
                ):
                    states = _append_url_segments(
                        states, [("", self.scope.var_strings[identifier])]
                    )
                elif identifier in self.scope.var_exprs:
                    resolved = self.resolve(expr, depth + 1, var_limits)
                    additions = resolved if resolved else [("", f"{{{identifier}}}")]
                    states = _append_url_segments(states, additions)
                elif identifier in self.file_ctx.consts:
                    states = _append_url_segments(
                        states, [("", self.file_ctx.consts[identifier])]
                    )
                else:
                    states = _append_url_segments(states, [("", f"{{{identifier}}}")])
            elif expr.type == "attribute":
                obj_text, attr = attr_parts(expr, src)
                cfg_base, self_val = self._lookup_config_or_self_attr(obj_text, attr)
                if cfg_base:
                    led = _set_leading_config_base(states, cfg_base)
                    if led is not None:
                        states = led
                        continue
                if self_val is not None:
                    if self_val in config_names:
                        led = _set_leading_config_base(states, self_val)
                        if led is not None:
                            states = led
                            continue
                    states = _append_url_segments(states, [("", self_val)])
                else:
                    states = _append_url_segments(states, [("", f"{{{attr}}}")])
            elif expr.type == "call":
                resolved = self._resolve_call(expr, depth + 1, var_limits)
                additions = resolved if resolved else [("", "{expr}")]
                states = _append_url_segments(states, additions)
            else:
                states = _append_url_segments(states, [("", "{expr}")])

        return _finalize_url_states(states, config_names)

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
                arg_name = node_text(arg_node, self.file_ctx.src).split(".")[-1] or default_name
                resolved_args.append(("", f"{{{arg_name}}}"))
        return resolved_args

    def _resolve_call(
        self, call_node: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        src = self.file_ctx.src
        func_node = call_node.child_by_field_name("function")
        func_text = node_text(func_node, src)
        call_pos_args, call_kw_args = call_args(call_node)

        if func_text == "str" and len(call_pos_args) == 1:
            return self.resolve(call_pos_args[0], depth + 1, var_limits)

        if func_node is not None and func_node.type == "attribute":
            attr = field_text(func_node, "attribute", src)
            obj_node = func_node.child_by_field_name("object")
            if attr in ("rstrip", "lstrip", "strip") and obj_node is not None:
                obj_cands = self.resolve(obj_node, depth + 1, var_limits)
                if obj_cands:
                    chars = (
                        quoted_text(call_pos_args[0], src)
                        if call_pos_args and call_pos_args[0].type == "string"
                        else None
                    )
                    if attr == "rstrip":
                        return [(b, p.rstrip(chars) if p else "") for b, p in obj_cands]
                    if attr == "lstrip":
                        return [(b, p.lstrip(chars) if p else "") for b, p in obj_cands]
                    return [(b, p.strip(chars) if p else "") for b, p in obj_cands]
            if attr == "format" and obj_node is not None and obj_node.type == "string":
                template = quoted_text(obj_node, src)
                resolved_pos = self._resolve_template_args(
                    call_pos_args, depth, var_limits, default_name="arg"
                )
                resolved_kw = {
                    k: self._resolve_template_args([v], depth, var_limits, default_name=k)[0]
                    for k, v in call_kw_args.items()
                }
                return _substitute_format_template(
                    template, resolved_pos, resolved_kw, self.file_ctx.config_names
                )

        if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
            left = self.resolve(call_pos_args[0], depth + 1, var_limits)
            right = self.resolve(call_pos_args[1], depth + 1, var_limits)
            if left and right:
                joined_pairs: list[tuple[str, str]] = []
                for left_base, left_path in left:
                    for _right_base, right_path in right:
                        pair = (left_base, join_url_paths(left_path, right_path))
                        if pair not in joined_pairs:
                            joined_pairs.append(pair)
                            if len(joined_pairs) >= _MAX_URL_BRANCHES:
                                return joined_pairs
                return joined_pairs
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
        right_hint = _placeholder_hint(rhs_node, self.file_ctx.src)
        return [
            (left_base, f"{left_path}{{{right_hint}}}") for left_base, left_path in base_cands
        ]

    def _resolve_binary(
        self, bin_node: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        src = self.file_ctx.src
        operator_node = bin_node.child_by_field_name("operator")
        operator_text = node_text(operator_node, src) if operator_node is not None else ""
        left_node = bin_node.child_by_field_name("left")
        right_node = bin_node.child_by_field_name("right")

        if operator_text == "%":
            if left_node is None or left_node.type != "string" or right_node is None:
                return []
            template = quoted_text(left_node, src)
            base_out = ""

            def _resolve_pct_arg(arg_node: Node | None, start: int, key: str) -> str | None:
                nonlocal base_out
                if arg_node is None:
                    return None
                arg_base, arg_path = self._resolve_template_args(
                    [arg_node], depth, var_limits, default_name=key or "arg"
                )[0]
                if arg_base and start == 0 and not base_out:
                    base_out = arg_base
                return arg_path

            built = sub_percent_fields(template, right_node, src, _resolve_pct_arg).split("?", 1)[0]
            return (
                [(base_out, built)]
                if base_out
                else [split_url_base_path(built, self.file_ctx.config_names)]
            )

        if operator_text == "+":
            left = self.resolve(left_node, depth + 1, var_limits)
            if not left:
                return []
            return self._concat_node(left, right_node, depth, var_limits)
        return []

    def _resolve_identifier(
        self, identifier: str, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        config_names = self.file_ctx.config_names
        if identifier in config_names:
            return [(identifier, "")]
        # Walk var_exprs backwards via var_limits so reassignments like url = f"{url}/v2" resolve.
        if identifier in self.scope.var_exprs:
            rhs_list = self.scope.var_exprs[identifier]
            limit = var_limits.get(identifier, len(rhs_list))
            if limit <= 0:
                return []
            active_slice = rhs_list[:limit]
            candidates: list[tuple[str, str]] = []
            if contains_identifier(active_slice[-1], identifier, self.file_ctx.src):
                candidates = self.resolve(
                    active_slice[-1], depth + 1, {**var_limits, identifier: limit - 1}
                )
            else:
                for idx, rhs in enumerate(active_slice):
                    sub_limit = (
                        idx if contains_identifier(rhs, identifier, self.file_ctx.src) else 0
                    )
                    for cand in self.resolve(
                        rhs, depth + 1, {**var_limits, identifier: sub_limit}
                    ):
                        if cand not in candidates:
                            candidates.append(cand)
            if candidates:
                if limit == len(rhs_list):
                    for aug_node in self.scope.var_augments.get(identifier, ()):
                        candidates = self._concat_node(candidates, aug_node, depth, var_limits)
                return candidates
        if identifier in self.file_ctx.consts:
            return [split_url_base_path(self.file_ctx.consts[identifier], config_names)]
        return []

    def _resolve_concatenated_string(
        self, node: Node, depth: int, var_limits: Mapping[str, int]
    ) -> list[tuple[str, str]]:
        states: list[tuple[str, str]] = [("", "")]
        for ch in node.named_children:
            part = self.resolve(ch, depth + 1, var_limits)
            if not part:
                return []
            states = _append_url_segments(states, part)
        return _finalize_url_states(states, self.file_ctx.config_names)

    def resolve(
        self,
        cur: Node | None,
        depth: int = 0,
        var_limits: Mapping[str, int] | None = None,
    ) -> list[tuple[str, str]]:
        unwrapped = unwrap_parens(cur)
        if unwrapped is None or depth > _MAX_URL_DEPTH:
            return []
        src = self.file_ctx.src
        config_names = self.file_ctx.config_names
        limits = var_limits if var_limits is not None else {}
        if unwrapped.type == "string":
            if not is_fstring(unwrapped):
                return [split_url_base_path(quoted_text(unwrapped, src), config_names)]
            return self._resolve_fstring(unwrapped, depth, limits)
        if unwrapped.type == "concatenated_string":
            return self._resolve_concatenated_string(unwrapped, depth, limits)
        if unwrapped.type == "identifier":
            return self._resolve_identifier(node_text(unwrapped, src), depth, limits)
        if unwrapped.type == "attribute":
            obj_text, attr = attr_parts(unwrapped, src)
            if attr in self.file_ctx.sdk_url_consts:
                sdk_pkgs, sdk_url = self.file_ctx.sdk_url_consts[attr]
                if _is_from_sdk_packages(obj_text, sdk_pkgs, self.file_ctx.imap):
                    return [("", sdk_url)]
            cfg_base, self_val = self._lookup_config_or_self_attr(obj_text, attr)
            if cfg_base:
                return [(cfg_base, "")]
            if self_val is not None:
                if self_val in config_names:
                    return [(self_val, "")]
                return [split_url_base_path(self_val, config_names)]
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
