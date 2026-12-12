"""Python outbound_calls extractor (HTTP, gRPC, Kafka, AMQP, Redis, and client SDKs)."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    collect_scope,
    enclosing_class_name,
    enclosing_function,
    enclosing_scope_node,
    is_outermost_chain_call,
    node_text,
    strip_quotes,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.index import RepoIndex
from codefacts.registry import SdkSpec, get_sdk_specs
from codefacts.schema import OutboundCall, UnresolvedItem

_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "request"})
_HTTP_LIBS = frozenset({"requests", "httpx", "aiohttp", "urllib3"})
_REDIS_CMDS = frozenset(
    {
        "get",
        "set",
        "setex",
        "psetex",
        "mget",
        "mset",
        "delete",
        "exists",
        "hget",
        "hset",
        "hdel",
        "hgetall",
        "publish",
        "xadd",
        "lpush",
        "rpush",
        "lpop",
        "rpop",
        "incr",
        "decr",
        "expire",
        "ttl",
    }
)


def _split_url(raw: str, config_names: set[str]) -> tuple[str, str]:
    cleaned = raw.split("?", 1)[0].strip()
    if not cleaned:
        return "", ""
    m = re.match(r"^\{([A-Za-z_][A-Za-z0-9_]*)\}(.*)$", cleaned)
    if m and m.group(1) in config_names:
        return m.group(1), m.group(2) or ""
    if cleaned in config_names:
        return cleaned, ""
    return "", cleaned


def _resolve_url_candidates(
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
        for ch in node.named_children:
            return _resolve_url_candidates(
                ch,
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
        has_interp = any(c.type == "interpolation" for c in node.children)
        if not has_interp:
            return [_split_url(strip_quotes(node_text(node, src)), config_names)]
        parts: list[str] = []
        base_found = ""
        for child in node.children:
            if child.type == "string_content":
                parts.append(node_text(child, src))
            elif child.type == "interpolation":
                expr = child.child_by_field_name("expression")
                if expr is not None and expr.type == "identifier":
                    ident = node_text(expr, src)
                    if ident in config_names and not parts and not base_found:
                        base_found = ident
                    elif ident in scope.var_strings:
                        parts.append(scope.var_strings[ident])
                    elif ident in consts:
                        parts.append(consts[ident])
                    else:
                        parts.append(f"{{{ident}}}")
                elif expr is not None and expr.type == "attribute":
                    attr = node_text(expr.child_by_field_name("attribute"), src)
                    obj_t = node_text(expr.child_by_field_name("object"), src)
                    if attr in config_names and not parts and not base_found:
                        base_found = attr
                    elif (
                        obj_t == "self"
                        and class_string_attrs
                        and (cls_name, attr) in class_string_attrs
                    ):
                        val = class_string_attrs[(cls_name, attr)]
                        if val in config_names and not parts and not base_found:
                            base_found = val
                        else:
                            parts.append(val)
                    else:
                        parts.append(f"{{{attr}}}")
                elif expr is not None:
                    parts.append("{expr}")
        joined = "".join(parts).split("?", 1)[0]
        if base_found:
            return [(base_found, joined)]
        return [_split_url(joined, config_names)]
    if node.type == "identifier":
        ident = node_text(node, src)
        if ident in config_names:
            return [(ident, "")]
        if ident in scope.var_exprs:
            cands: list[tuple[str, str]] = []
            for rhs in scope.var_exprs[ident]:
                cands.extend(
                    _resolve_url_candidates(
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
            if cands:
                return cands
        if ident in consts:
            return [_split_url(consts[ident], config_names)]
        return []
    if node.type == "attribute":
        attr = node_text(node.child_by_field_name("attribute"), src)
        obj_t = node_text(node.child_by_field_name("object"), src)
        if attr in sdk_url_consts:
            return [("", sdk_url_consts[attr])]
        if attr in config_names:
            return [(attr, "")]
        if obj_t == "self" and class_string_attrs and (cls_name, attr) in class_string_attrs:
            val = class_string_attrs[(cls_name, attr)]
            return [(val, "")] if val in config_names else [_split_url(val, config_names)]
        return []
    if node.type == "call":
        fn_n = node.child_by_field_name("function")
        fn_txt = node_text(fn_n, src)
        cpos, _ = call_args(node)
        if fn_n is not None and fn_n.type == "attribute":
            attr = node_text(fn_n.child_by_field_name("attribute"), src)
            obj_n = fn_n.child_by_field_name("object")
            if attr == "format" and obj_n is not None and obj_n.type == "string":
                tmpl = strip_quotes(node_text(obj_n, src))
                resolved_args: list[tuple[str, str]] = []
                for a in cpos:
                    ac = _resolve_url_candidates(
                        a,
                        src,
                        scope,
                        consts,
                        config_names,
                        sdk_url_consts,
                        class_string_attrs,
                        cls_name,
                        depth + 1,
                    )
                    if ac:
                        resolved_args.append(ac[0])
                    else:
                        aname = node_text(a, src).split(".")[-1] or "arg"
                        resolved_args.append(("", f"{{{aname}}}"))
                base_out = ""
                idx_a = 0

                def _sub_fmt(m: re.Match[str]) -> str:
                    nonlocal idx_a, base_out
                    if idx_a < len(resolved_args):
                        ab, ap = resolved_args[idx_a]
                        idx_a += 1
                        if ab and m.start() == 0 and not base_out:
                            base_out = ab
                            return ap
                        return ap
                    return m.group(0)

                built = re.sub(r"\{[^}]*\}", _sub_fmt, tmpl).split("?", 1)[0]
                return [(base_out, built)] if base_out else [_split_url(built, config_names)]
        if fn_txt in ("urljoin", "urllib.parse.urljoin") and len(cpos) >= 2:
            left = _resolve_url_candidates(
                cpos[0],
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                class_string_attrs,
                cls_name,
                depth + 1,
            )
            right = _resolve_url_candidates(
                cpos[1],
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
                lb, lp = left[0]
                _rb, rp = right[0]
                joined = (lp.rstrip("/") + "/" + rp.lstrip("/")) if lp else rp
                return [(lb, joined.split("?", 1)[0])]
        return []
    if node.type == "binary_operator":
        op = node.child_by_field_name("operator")
        op_txt = node_text(op, src) if op is not None else ""
        if op_txt == "%":
            lnode = node.child_by_field_name("left")
            rnode = node.child_by_field_name("right")
            if lnode is not None and lnode.type == "string" and rnode is not None:
                tmpl = strip_quotes(node_text(lnode, src))
                r_items = list(rnode.named_children) if rnode.type == "tuple" else [rnode]
                r_vals: list[tuple[str, str]] = []
                for ri in r_items:
                    rc = _resolve_url_candidates(
                        ri,
                        src,
                        scope,
                        consts,
                        config_names,
                        sdk_url_consts,
                        class_string_attrs,
                        cls_name,
                        depth + 1,
                    )
                    r_vals.append(rc[0] if rc else ("", f"{{{node_text(ri, src).split('.')[-1]}}}"))
                base_out = ""
                idx_r = 0

                def _sub_pct(m: re.Match[str]) -> str:
                    nonlocal idx_r, base_out
                    if idx_r < len(r_vals):
                        rb, rp = r_vals[idx_r]
                        idx_r += 1
                        if rb and m.start() == 0 and not base_out:
                            base_out = rb
                            return rp
                        return rp
                    return m.group(0)

                built = re.sub(r"%[sd]", _sub_pct, tmpl).split("?", 1)[0]
                return [(base_out, built)] if base_out else [_split_url(built, config_names)]
        if op_txt == "+":
            left = _resolve_url_candidates(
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
            right = _resolve_url_candidates(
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
                out: list[tuple[str, str]] = []
                for lb, lp in left:
                    for _rb, rp in right:
                        out.append((lb, (lp + rp).split("?", 1)[0]))
                return out
            rnode = node.child_by_field_name("right")
            r_hint = node_text(rnode, src).split("(")[0].split(".")[-1] if rnode else "param"
            return [(lb, f"{lp}{{{r_hint}}}") for lb, lp in left]
    return []


_LOCAL_HTTP_CTORS = frozenset(
    {
        "requests.Session",
        "Session",
        "requests_hardened.Manager",
        "httpx.Client",
        "httpx.AsyncClient",
        "Client",
        "AsyncClient",
        "aiohttp.ClientSession",
        "ClientSession",
        "urllib3.PoolManager",
        "PoolManager",
    }
)


def _bind_sdk_vars(
    scope_node: Node,
    rel_path: str,
    fn_name: str,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    specs: dict[str, SdkSpec],
    config_names: set[str],
    consts: Mapping[str, str],
    sdk_url_consts: dict[str, str],
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Return (sdk_vars, grpc_stubs, local_http_clients) for a scope."""
    sdk_vars: dict[str, tuple[str, str]] = {}
    grpc_channels: dict[str, str] = {}
    grpc_stubs: dict[str, tuple[str, str]] = {}
    local_http_clients: dict[str, tuple[str, str]] = {}

    if scope_node.type == "function_definition":
        params = scope_node.child_by_field_name("parameters")
        if params is not None:
            for p in params.named_children:
                pname = ""
                if p.type == "identifier":
                    pname = node_text(p, src)
                elif p.type in ("typed_parameter", "typed_default_parameter"):
                    for ch in p.named_children:
                        if ch.type == "identifier":
                            pname = node_text(ch, src)
                            break
                    tname = (
                        node_text(p.child_by_field_name("type"), src).split(".")[-1].strip("\"'")
                    )
                    if pname and tname:
                        for sname, sp in specs.items():
                            if tname in sp.client_classes:
                                sdk_vars[pname] = (sname, "")
                                break
                if pname and (rel_path, fn_name, pname) in index.fn_param_sdks:
                    sdk_vars.setdefault(pname, index.fn_param_sdks[(rel_path, fn_name, pname)])

    for node in walk(scope_node):
        if node.type == "as_pattern" and node.named_children:
            alias_n = node.child_by_field_name("alias")
            expr_n = node.named_children[0]
            if alias_n is not None and expr_n.type == "call":
                t_n = alias_n.named_children[0] if alias_n.named_children else alias_n
                if t_n.type == "identifier":
                    lname = node_text(t_n, src)
                    rfn = node_text(expr_n.child_by_field_name("function"), src)
                    if rfn in _LOCAL_HTTP_CTORS or rfn.split(".")[-1] in (
                        "Session",
                        "ClientSession",
                    ):
                        _, ckw = call_args(expr_n)
                        b_node = ckw.get("base_url")
                        b_pair = ("", "")
                        if b_node is not None:
                            bcands = _resolve_url_candidates(
                                b_node, src, FunctionScope(), consts, config_names, sdk_url_consts
                            )
                            if bcands:
                                b_pair = bcands[0]
                        local_http_clients[lname] = b_pair
            continue
        if node.type != "assignment":
            continue
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is None or right is None or right.type != "call":
            continue
        # Support both `x = call()` and tuple unpacking `x, _ = call()`
        if left.type == "pattern_list" and left.named_children:
            lname = node_text(left.named_children[0], src)
        else:
            lname = node_text(left, src)

        rfn = node_text(right.child_by_field_name("function"), src)
        rfn_short = rfn.split(".")[-1]
        pos, rkw = call_args(right)

        if rfn in _LOCAL_HTTP_CTORS or rfn_short in ("Session", "ClientSession"):
            b_node = rkw.get("base_url")
            b_pair = ("", "")
            if b_node is not None:
                bcands = _resolve_url_candidates(
                    b_node, src, FunctionScope(), consts, config_names, sdk_url_consts
                )
                if bcands:
                    b_pair = bcands[0]
            local_http_clients[lname] = b_pair
            continue

        if (
            rfn in ("grpc.insecure_channel", "grpc.secure_channel", "grpc.aio.insecure_channel")
            and pos
        ):
            arg0 = pos[0]
            arg0_t = node_text(arg0, src)
            grpc_channels[lname] = (
                arg0_t if arg0.type == "identifier" and arg0_t in config_names else ""
            )
            continue

        if rfn_short.endswith("Stub") and len(rfn_short) > 4:
            svc = rfn_short[:-4]
            base_addr = ""
            if pos:
                ch_var = node_text(pos[0], src)
                base_addr = grpc_channels.get(ch_var, ch_var)
            grpc_stubs[lname] = (svc, base_addr)
            continue

        if rfn_short in index.sdk_factories:
            fspec = index.sdk_factories[rfn_short]
            hint = fspec.service_hint
            if (
                not hint
                and fspec.service_param_idx is not None
                and fspec.service_param_idx < len(pos)
            ):
                if pos[fspec.service_param_idx].type == "string":
                    hint = strip_quotes(node_text(pos[fspec.service_param_idx], src))
            sdk_vars[lname] = (fspec.sdk_name, hint)
            continue

        for sname, sp in specs.items():
            if not any(imap.has_package(imp) for imp in sp.imports):
                continue
            if (
                rfn_short in sp.client_classes
                or rfn in sp.factory_funcs
                or rfn_short in sp.factory_funcs
            ):
                svc_hint = (
                    strip_quotes(node_text(pos[0], src))
                    if pos and sname in ("boto3", "googleapiclient")
                    else ""
                )
                sdk_vars[lname] = (sname, svc_hint)
                break
            if sp.class_suffixes and any(rfn_short.endswith(suf) for suf in sp.class_suffixes):
                sdk_vars[lname] = (sname, rfn_short)
                break

        # Chained factory/resource binding:
        # e.g. client = get_service(...).documents() or doc_client = service.documents()
        fn_c = right.child_by_field_name("function")
        if fn_c is not None and fn_c.type == "attribute":
            r_root, r_steps = unwind_call_chain(right, src)
            if r_root.type == "call":
                rr_fn = node_text(r_root.child_by_field_name("function"), src).split(".")[-1]
                if rr_fn in index.sdk_factories:
                    fspec = index.sdk_factories[rr_fn]
                    rr_pos, _ = call_args(r_root)
                    hint = fspec.service_hint
                    if (
                        not hint
                        and fspec.service_param_idx is not None
                        and fspec.service_param_idx < len(rr_pos)
                        and rr_pos[fspec.service_param_idx].type == "string"
                    ):
                        hint = strip_quotes(node_text(rr_pos[fspec.service_param_idx], src))
                    step_str = ".".join(s[0] for s in r_steps)
                    new_hint = f"{hint}.{step_str}" if hint else step_str
                    sdk_vars[lname] = (fspec.sdk_name, new_hint)
                    continue
            obj_t = node_text(fn_c.child_by_field_name("object"), src)
            res_t = node_text(fn_c.child_by_field_name("attribute"), src)
            if obj_t in sdk_vars:
                sname, svc_hint = sdk_vars[obj_t]
                sp_cur = specs.get(sname)
                if (sp_cur is not None and sp_cur.chained_resource_style) or (
                    sname == "jira" and res_t == "issue"
                ):
                    new_hint = f"{svc_hint}.{res_t}" if svc_hint else res_t
                    sdk_vars[lname] = (sname, new_hint)

    return sdk_vars, grpc_stubs, local_http_clients


def _resolve_method_arg(arg_node: Node, src: bytes, index: RepoIndex) -> str:
    if arg_node.type == "string":
        return strip_quotes(node_text(arg_node, src))
    if arg_node.type == "attribute":
        cls_t = node_text(arg_node.child_by_field_name("object"), src).split(".")[-1]
        attr_t = node_text(arg_node.child_by_field_name("attribute"), src)
        return index.enum_values.get((cls_t, attr_t), attr_t)
    return node_text(arg_node, src)


def _try_dispatch_wrapper(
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
            cls_t = scope.param_types.get(o_base, "")
            attr_t = index.class_attr_types.get((cls_t, o_attr), "")
            if attr_t:
                for sname, sp in specs.items():
                    if attr_t in sp.client_classes:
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


def extract_outbound_calls(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    local_config_names: set[str],
) -> tuple[list[OutboundCall], list[UnresolvedItem]]:
    """Extract outbound_calls and outbound_call unresolved items from a Python file."""
    calls: list[OutboundCall] = []
    unresolved: list[UnresolvedItem] = []

    specs = get_sdk_specs()
    active_specs = {
        sname: sp for sname, sp in specs.items() if any(imap.has_package(imp) for imp in sp.imports)
    }
    sdk_url_consts: dict[str, str] = {}
    for sp in active_specs.values():
        for k, v in sp.url_constants:
            sdk_url_consts[k] = v

    config_names = index.config_names | local_config_names
    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = ChainMap(mod_consts, index.global_constants)

    mod_sdk_vars, mod_grpc_stubs, mod_http_clients = _bind_sdk_vars(
        tree.root_node,
        rel_path,
        "<module>",
        src,
        imap,
        index,
        specs,
        config_names,
        consts,
        sdk_url_consts,
    )
    has_locust = imap.has_package("locust")

    scope_cache: dict[
        int,
        tuple[
            FunctionScope,
            dict[str, tuple[str, str]],
            dict[str, tuple[str, str]],
            dict[str, tuple[str, str]],
        ],
    ] = {}

    def get_ctx(
        node: Node,
        fn_name: str,
    ) -> tuple[
        FunctionScope,
        dict[str, tuple[str, str]],
        dict[str, tuple[str, str]],
        dict[str, tuple[str, str]],
    ]:
        snode = enclosing_scope_node(node) or tree.root_node
        sid = snode.start_byte
        if sid not in scope_cache:
            fs = collect_scope(snode, src, consts)
            sv, gs, hc = _bind_sdk_vars(
                snode,
                rel_path,
                fn_name,
                src,
                imap,
                index,
                specs,
                config_names,
                consts,
                sdk_url_consts,
            )
            scope_cache[sid] = (
                fs,
                {**mod_sdk_vars, **sv},
                {**mod_grpc_stubs, **gs},
                {**mod_http_clients, **hc},
            )
        return scope_cache[sid]

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        fn_short_scope = fn.split(".")[-1]
        cls_name = enclosing_class_name(node, src)
        scope, sdk_vars, grpc_stubs, local_http_clients = get_ctx(node, fn_short_scope)
        root, steps = unwind_call_chain(node, src)

        if not steps:
            wrapped = _try_dispatch_wrapper(
                node, rel_path, line, fn, src, imap, index, scope, sdk_vars, specs
            )
            if wrapped is not None:
                calls.append(wrapped)
                continue
            fn_text = node_text(node.child_by_field_name("function"), src)
            fn_short = fn_text.split(".")[-1]
            if fn_short in index.http_wrappers:
                hw = index.http_wrappers[fn_short]
                pos, kw = call_args(node)
                method = hw.method
                if hw.method_param_idx is not None and hw.method_param_idx < len(pos):
                    method = (
                        strip_quotes(node_text(pos[hw.method_param_idx], src)).upper() or method
                    )
                url_node = pos[hw.url_param_idx] if hw.url_param_idx < len(pos) else kw.get("url")
                cands = _resolve_url_candidates(
                    url_node,
                    src,
                    scope,
                    consts,
                    config_names,
                    sdk_url_consts,
                    index.class_string_attrs,
                    cls_name,
                )
                if cands:
                    for b, p in cands:
                        calls.append(
                            OutboundCall(
                                file=rel_path,
                                line=line,
                                function=fn,
                                protocol="http",
                                method=method,
                                base=b or hw.base_config,
                                path=p,
                            )
                        )
                else:
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="outbound_call",
                            reason="Dynamic URL expression in HTTP wrapper could not be resolved",
                        )
                    )
                continue
            if fn_text in ("urlopen", "urllib.request.urlopen") and imap.has_package("urllib"):
                pos, kw = call_args(node)
                url_node = pos[0] if pos else kw.get("url")
                cands = _resolve_url_candidates(
                    url_node,
                    src,
                    scope,
                    consts,
                    config_names,
                    sdk_url_consts,
                    index.class_string_attrs,
                    cls_name,
                )
                if cands:
                    for b, p in cands:
                        calls.append(
                            OutboundCall(
                                file=rel_path,
                                line=line,
                                function=fn,
                                protocol="http",
                                method="GET",
                                base=b,
                                path=p,
                            )
                        )
                else:
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="outbound_call",
                            reason="Dynamic URL expression could not be resolved statically",
                        )
                    )
            continue

        root_text = node_text(root, src)
        last_attr, _, last_pos, last_kw = steps[-1]

        if len(steps) == 1 and root_text in grpc_stubs:
            svc, base_addr = grpc_stubs[root_text]
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="grpc",
                    method="CALL",
                    base=base_addr,
                    path=f"{svc}/{last_attr}",
                )
            )
            continue

        root_parts = root_text.split(".")
        root_base = root_parts[0]
        root_attrs = root_parts[1:]
        if root_base in sdk_vars:
            sname, svc_hint = sdk_vars[root_base]
            sp = specs[sname]
            if fn_short_scope in index.dispatch_wrapper_names:
                continue
            exec_idx = next((i for i, s in enumerate(steps) if s[0] == "execute"), -1)
            if sname == "googleapiclient" and exec_idx >= 1:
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
                continue
            call_attr = last_attr if sp.chained_resource_style else steps[0][0]
            if call_attr in sp.deny_methods:
                continue
            if sp.allow_methods and call_attr not in sp.allow_methods:
                if not (
                    sname == "jira" and svc_hint == "issue" and call_attr in ("update", "delete")
                ):
                    continue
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
            continue

        matched_mod_sdk = False
        for sname, sp in active_specs.items():
            if sp.module_call_style and root_base in sp.imports:
                if last_attr in sp.deny_methods or (
                    sp.allow_methods and last_attr not in sp.allow_methods
                ):
                    matched_mod_sdk = True
                    break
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
                matched_mod_sdk = True
                break
        if matched_mod_sdk:
            continue

        is_http_receiver = (
            root_text in _HTTP_LIBS
            or root_text in index.http_client_symbols
            or root_text in local_http_clients
            or (has_locust and (root_text == "self.client" or root_text.endswith(".client")))
        )
        http_step = next(
            (s for s in steps if s[0] in _HTTP_METHODS or s[0] == "send_request"),
            None,
        )
        if is_http_receiver and http_step is not None:
            h_attr, _, h_pos, h_kw = http_step
            method = h_attr.upper()
            url_node = h_pos[0] if h_pos else h_kw.get("url")
            if method in ("REQUEST", "SEND_REQUEST") and len(h_pos) >= 2:
                method = strip_quotes(node_text(h_pos[0], src)).upper() or "GET"
                url_node = h_pos[1]
            cands = _resolve_url_candidates(
                url_node,
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                index.class_string_attrs,
                cls_name,
            )
            base_cfg, base_pfx = local_http_clients.get(root_text, ("", ""))
            if cands:
                for b, p in cands:
                    if not b and base_cfg and p.startswith("/"):
                        b = base_cfg
                    elif not b and base_pfx and p.startswith("/"):
                        p = base_pfx.rstrip("/") + p
                    calls.append(
                        OutboundCall(
                            file=rel_path,
                            line=line,
                            function=fn,
                            protocol="http",
                            method=method,
                            base=b,
                            path=p,
                        )
                    )
            else:
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="outbound_call",
                        reason="Dynamic URL expression could not be resolved statically",
                    )
                )
            continue

        if (
            imap.has_package("redis")
            and last_attr in _REDIS_CMDS
            and (
                "redis" in root_text.lower()
                or any(
                    node_text(rhs, src).startswith(
                        ("redis.", "Redis(", "StrictRedis(", "from_url(")
                    )
                    for rhs in scope.var_exprs.get(root_text, [])
                )
            )
        ):
            key = strip_quotes(node_text(last_pos[0], src)) if last_pos else ""
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="redis",
                    method=last_attr.upper(),
                    base="",
                    path=key,
                )
            )
        elif (imap.has_package("kafka") or imap.has_package("confluent_kafka")) and last_attr in (
            "send",
            "produce",
        ):
            topic = strip_quotes(node_text(last_pos[0], src)) if last_pos else ""
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="kafka",
                    method="PRODUCE",
                    base="",
                    path=topic,
                )
            )
        elif (
            imap.has_package("pika") or imap.has_package("aio_pika")
        ) and last_attr == "basic_publish":
            rk = (
                strip_quotes(node_text(last_kw["routing_key"], src))
                if "routing_key" in last_kw
                else ""
            )
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="amqp",
                    method="PUBLISH",
                    base="",
                    path=rk,
                )
            )

    return calls, unresolved
