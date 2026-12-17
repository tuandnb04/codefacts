"""Static URL expression resolver for Python outbound_calls."""

import re
from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    attr_parts,
    call_args,
    contains_identifier,
    field_text,
    is_fstring,
    iter_dict_literal_entries,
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


def _is_from_sdk_packages(obj_text: str, packages: tuple[str, ...], imap: ImportMap) -> bool:
    if not obj_text:
        return False
    root = obj_text.split(".", 1)[0]
    if any(root == pkg or obj_text == pkg or obj_text.startswith(pkg + ".") for pkg in packages):
        return True
    mod = imap.symbols.get(root, ("", ""))[0] or imap.module_aliases.get(root, "")
    return bool(mod and any(mod == pkg or mod.startswith(pkg + ".") for pkg in packages))


@dataclass(slots=True)
class _UrlCtx:
    file_ctx: OutboundFileCtx
    scope: FunctionScope
    config_objects: Mapping[str, set[str]]
    cls_name: str


def _lookup_config_or_self_attr(ctx: _UrlCtx, obj_text: str, attr: str) -> tuple[str, str | None]:
    if attr in ctx.config_objects.get(obj_text, ()):
        return attr, None
    if obj_text == "self" and ctx.cls_name:
        val = ctx.file_ctx.index.resolve_class_member(
            ctx.file_ctx.rel_path,
            ctx.cls_name,
            attr,
            ctx.file_ctx.index.class_string_attrs_by_file,
        )
        return "", val
    return "", None


def _append_url_segments(
    states: list[tuple[str, str]],
    additions: list[tuple[str, str]],
    *,
    # Cap Cartesian branch expansion across concatenated/f-string expressions.
    cap: int = 16,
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


_URL_SCHEMES = ("http://", "https://", "ws://", "wss://")


def _set_leading_config_base(
    states: list[tuple[str, str]], config_name: str
) -> list[tuple[str, str]] | None:
    if not any(not b and (not p or p in _URL_SCHEMES) for b, p in states):
        return None
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for base_val, path_val in states:
        next_state = (
            (config_name, "")
            if (not base_val and (not path_val or path_val in _URL_SCHEMES))
            else (base_val, f"{path_val}{{{config_name}}}")
        )
        if next_state not in seen:
            seen.add(next_state)
            out.append(next_state)
            if len(out) >= 16:
                break
    return out


def _resolve_fstring(
    url_ctx: _UrlCtx, fstring_node: Node, depth: int, var_limits: Mapping[str, int]
) -> list[tuple[str, str]]:
    src = url_ctx.file_ctx.src
    config_names = url_ctx.file_ctx.config_names
    states: list[tuple[str, str]] = [("", "")]
    # Keep a leading config var (e.g. f"{API_BASE}/v1") in base instead of inlining it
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
                identifier in url_ctx.scope.var_strings
                and len(url_ctx.scope.var_exprs.get(identifier, ())) <= 1
            ):
                states = _append_url_segments(states, [("", url_ctx.scope.var_strings[identifier])])
            elif identifier in url_ctx.scope.var_exprs:
                resolved = _resolve_url(url_ctx, expr, depth + 1, var_limits)
                additions = resolved if resolved else [("", f"{{{identifier}}}")]
                states = _append_url_segments(states, additions)
            elif identifier in url_ctx.file_ctx.consts:
                states = _append_url_segments(states, [("", url_ctx.file_ctx.consts[identifier])])
            else:
                states = _append_url_segments(states, [("", f"{{{identifier}}}")])
        elif expr.type == "attribute":
            obj_text, attr = attr_parts(expr, src)
            cfg_base, self_val = _lookup_config_or_self_attr(url_ctx, obj_text, attr)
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
            resolved = _resolve_call(url_ctx, expr, depth + 1, var_limits)
            additions = resolved if resolved else [("", "{expr}")]
            states = _append_url_segments(states, additions)
        else:
            states = _append_url_segments(states, [("", "{expr}")])

    results: list[tuple[str, str]] = []
    for base_found, joined_raw in states:
        joined = joined_raw.split("?", 1)[0]
        item = (base_found, joined) if base_found else split_url_base_path(joined, config_names)
        if item not in results:
            results.append(item)
    return results


def _resolve_template_args(
    ctx: _UrlCtx,
    arg_nodes: list[Node],
    depth: int,
    var_limits: Mapping[str, int],
    *,
    default_name: str = "",
) -> list[tuple[str, str]]:
    resolved_args: list[tuple[str, str]] = []
    for arg_node in arg_nodes:
        arg_candidates = _resolve_url(ctx, arg_node, depth + 1, var_limits)
        if arg_candidates:
            resolved_args.append(arg_candidates[0])
        else:
            arg_name = node_text(arg_node, ctx.file_ctx.src).split(".")[-1] or default_name
            resolved_args.append(("", f"{{{arg_name}}}"))
    return resolved_args


def _resolve_call(
    url_ctx: _UrlCtx, call_node: Node, depth: int, var_limits: Mapping[str, int]
) -> list[tuple[str, str]]:
    src = url_ctx.file_ctx.src
    func_node = call_node.child_by_field_name("function")
    func_text = node_text(func_node, src)
    call_pos_args, call_kw_args = call_args(call_node)

    if func_text == "str" and len(call_pos_args) == 1:
        return _resolve_url(url_ctx, call_pos_args[0], depth + 1, var_limits)

    if func_node is not None and func_node.type == "attribute":
        attr = field_text(func_node, "attribute", src)
        obj_node = func_node.child_by_field_name("object")
        if attr in ("rstrip", "lstrip", "strip") and obj_node is not None:
            obj_cands = _resolve_url(url_ctx, obj_node, depth + 1, var_limits)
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
            resolved_pos = _resolve_template_args(
                url_ctx, call_pos_args, depth, var_limits, default_name="arg"
            )
            resolved_kw = {
                k: _resolve_template_args(url_ctx, [v], depth, var_limits, default_name=k)[0]
                for k, v in call_kw_args.items()
            }
            return _substitute_format_template(
                template, resolved_pos, resolved_kw, url_ctx.file_ctx.config_names
            )

    if func_text in ("urljoin", "urllib.parse.urljoin") and len(call_pos_args) >= 2:
        left = _resolve_url(url_ctx, call_pos_args[0], depth + 1, var_limits)
        right = _resolve_url(url_ctx, call_pos_args[1], depth + 1, var_limits)
        if left and right:
            joined_pairs: list[tuple[str, str]] = []
            for left_base, left_path in left:
                for _right_base, right_path in right:
                    pair = (left_base, join_url_paths(left_path, right_path))
                    if pair not in joined_pairs:
                        joined_pairs.append(pair)
                        if len(joined_pairs) >= 16:
                            return joined_pairs
            return joined_pairs
    return []


def _concat_node(
    ctx: _UrlCtx,
    base_cands: list[tuple[str, str]],
    rhs_node: Node | None,
    depth: int,
    var_limits: Mapping[str, int],
) -> list[tuple[str, str]]:
    right = _resolve_url(ctx, rhs_node, depth + 1, var_limits)
    if right:
        return [
            (left_base, (left_path + right_path).split("?", 1)[0])
            for left_base, left_path in base_cands
            for _right_base, right_path in right
        ]
    right_hint = _placeholder_hint(rhs_node, ctx.file_ctx.src)
    return [(left_base, f"{left_path}{{{right_hint}}}") for left_base, left_path in base_cands]


def _resolve_binary(
    ctx: _UrlCtx, bin_node: Node, depth: int, var_limits: Mapping[str, int]
) -> list[tuple[str, str]]:
    src = ctx.file_ctx.src
    operator_node = bin_node.child_by_field_name("operator")
    operator_text = node_text(operator_node, src) if operator_node is not None else ""
    left_node = bin_node.child_by_field_name("left")
    right_node = bin_node.child_by_field_name("right")

    if operator_text == "%":
        if left_node is None or left_node.type != "string" or right_node is None:
            return []
        template = quoted_text(left_node, src)
        if right_node.type == "dictionary":
            resolved_kw = {
                k: _resolve_template_args(ctx, [v], depth, var_limits, default_name=k)[0]
                for k, v in iter_dict_literal_entries(right_node, src)
            }
            base_out = ""

            def _replace_pct_kw(match: re.Match[str]) -> str:
                nonlocal base_out
                key = match.group(1)
                if key not in resolved_kw:
                    return match.group(0)
                arg_base, arg_path = resolved_kw[key]
                if arg_base and match.start() == 0 and not base_out:
                    base_out = arg_base
                return arg_path

            built = re.sub(r"%\(([^)]+)\)[sdfr]", _replace_pct_kw, template).split("?", 1)[0]
            return (
                [(base_out, built)]
                if base_out
                else [split_url_base_path(built, ctx.file_ctx.config_names)]
            )
        right_items = (
            list(right_node.named_children) if right_node.type == "tuple" else [right_node]
        )
        right_values = _resolve_template_args(ctx, right_items, depth, var_limits)
        return _substitute_template(r"%[sdfr]", template, right_values, ctx.file_ctx.config_names)

    if operator_text == "+":
        left = _resolve_url(ctx, left_node, depth + 1, var_limits)
        if not left:
            return []
        return _concat_node(ctx, left, right_node, depth, var_limits)
    return []


def _resolve_identifier(
    ctx: _UrlCtx, identifier: str, depth: int, var_limits: Mapping[str, int]
) -> list[tuple[str, str]]:
    config_names = ctx.file_ctx.config_names
    if identifier in config_names:
        return [(identifier, "")]
    if identifier in ctx.scope.var_exprs:
        rhs_list = ctx.scope.var_exprs[identifier]
        limit = var_limits.get(identifier, len(rhs_list))
        if limit <= 0:
            return []
        active_slice = rhs_list[:limit]
        candidates: list[tuple[str, str]] = []
        if contains_identifier(active_slice[-1], identifier, ctx.file_ctx.src):
            candidates = _resolve_url(
                ctx, active_slice[-1], depth + 1, {**var_limits, identifier: limit - 1}
            )
        else:
            for idx, rhs in enumerate(active_slice):
                sub_limit = (
                    idx if contains_identifier(rhs, identifier, ctx.file_ctx.src) else 0
                )
                for cand in _resolve_url(
                    ctx, rhs, depth + 1, {**var_limits, identifier: sub_limit}
                ):
                    if cand not in candidates:
                        candidates.append(cand)
        if candidates:
            if limit == len(rhs_list):
                for aug_node in ctx.scope.var_augments.get(identifier, ()):
                    candidates = _concat_node(ctx, candidates, aug_node, depth, var_limits)
            return candidates
    if identifier in ctx.file_ctx.consts:
        return [split_url_base_path(ctx.file_ctx.consts[identifier], config_names)]
    return []


def _resolve_concatenated_string(
    url_ctx: _UrlCtx, node: Node, depth: int, var_limits: Mapping[str, int]
) -> list[tuple[str, str]]:
    states: list[tuple[str, str]] = [("", "")]
    for ch in node.named_children:
        part = _resolve_url(url_ctx, ch, depth + 1, var_limits)
        if not part:
            return []
        states = _append_url_segments(states, part)
    config_names = url_ctx.file_ctx.config_names
    results: list[tuple[str, str]] = []
    for base_found, joined_raw in states:
        joined = joined_raw.split("?", 1)[0]
        item = (base_found, joined) if base_found else split_url_base_path(joined, config_names)
        if item not in results:
            results.append(item)
    return results


def _resolve_url(
    ctx: _UrlCtx,
    cur: Node | None,
    depth: int = 0,
    var_limits: Mapping[str, int] | None = None,
) -> list[tuple[str, str]]:
    unwrapped = unwrap_parens(cur)
    # Bound recursive expression/variable resolution depth.
    if unwrapped is None or depth > 5:
        return []
    src = ctx.file_ctx.src
    config_names = ctx.file_ctx.config_names
    limits = var_limits if var_limits is not None else {}
    if unwrapped.type == "string":
        if not is_fstring(unwrapped):
            return [split_url_base_path(quoted_text(unwrapped, src), config_names)]
        return _resolve_fstring(ctx, unwrapped, depth, limits)
    if unwrapped.type == "concatenated_string":
        return _resolve_concatenated_string(ctx, unwrapped, depth, limits)
    if unwrapped.type == "identifier":
        return _resolve_identifier(ctx, node_text(unwrapped, src), depth, limits)
    if unwrapped.type == "attribute":
        obj_text, attr = attr_parts(unwrapped, src)
        if attr in ctx.file_ctx.sdk_url_consts:
            sdk_pkgs, sdk_url = ctx.file_ctx.sdk_url_consts[attr]
            if _is_from_sdk_packages(obj_text, sdk_pkgs, ctx.file_ctx.imap):
                return [("", sdk_url)]
        cfg_base, self_val = _lookup_config_or_self_attr(ctx, obj_text, attr)
        if cfg_base:
            return [(cfg_base, "")]
        if self_val is not None:
            if self_val in config_names:
                return [(self_val, "")]
            return [split_url_base_path(self_val, config_names)]
        return []
    if unwrapped.type == "call":
        return _resolve_call(ctx, unwrapped, depth, limits)
    if unwrapped.type == "binary_operator":
        return _resolve_binary(ctx, unwrapped, depth, limits)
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
    return _resolve_url(_UrlCtx(file_ctx, active_scope, active_cfg_objs, cls_name), node)
