"""Python outbound_calls extractor (HTTP, gRPC, Kafka, AMQP, Redis, and client SDKs)."""

from __future__ import annotations

import re

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    collect_scope,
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
    consts: dict[str, str],
    config_names: set[str],
    sdk_url_consts: dict[str, str],
    depth: int = 0,
) -> list[tuple[str, str]]:
    """Resolve URL AST node into a list of (base, path) candidates; empty if unresolved."""
    if node is None or depth > 5:
        return []
    if node.type == "parenthesized_expression":
        for ch in node.named_children:
            return _resolve_url_candidates(
                ch, src, scope, consts, config_names, sdk_url_consts, depth + 1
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
                        rhs, src, scope, consts, config_names, sdk_url_consts, depth + 1
                    )
                )
            if cands:
                return cands
        if ident in consts:
            return [_split_url(consts[ident], config_names)]
        return []
    if node.type == "attribute":
        attr = node_text(node.child_by_field_name("attribute"), src)
        if attr in sdk_url_consts:
            return [("", sdk_url_consts[attr])]
        if attr in config_names:
            return [(attr, "")]
        return []
    if node.type == "binary_operator":
        op = node.child_by_field_name("operator")
        if op is not None and node_text(op, src) == "+":
            left = _resolve_url_candidates(
                node.child_by_field_name("left"),
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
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


def _bind_sdk_vars(
    scope_node: Node,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    specs: dict[str, SdkSpec],
    config_names: set[str],
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Return (sdk_vars, grpc_stubs) for a scope."""
    sdk_vars: dict[str, tuple[str, str]] = {}
    grpc_channels: dict[str, str] = {}
    grpc_stubs: dict[str, tuple[str, str]] = {}

    if scope_node.type == "function_definition":
        params = scope_node.child_by_field_name("parameters")
        if params is not None:
            for p in params.named_children:
                if p.type in ("typed_parameter", "typed_default_parameter"):
                    pname = ""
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

    for node in walk(scope_node):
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
        pos, _kw = call_args(right)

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

        # Chained resource binding: doc_client = service.documents()
        if right.child_by_field_name("function") is not None:
            fn_c = right.child_by_field_name("function")
            if fn_c is not None and fn_c.type == "attribute":
                obj_t = node_text(fn_c.child_by_field_name("object"), src)
                res_t = node_text(fn_c.child_by_field_name("attribute"), src)
                if obj_t in sdk_vars:
                    sname, svc_hint = sdk_vars[obj_t]
                    new_hint = f"{svc_hint}.{res_t}" if svc_hint else res_t
                    sdk_vars[lname] = (sname, new_hint)

    return sdk_vars, grpc_stubs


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
    sdk_vars: dict[str, tuple[str, str]],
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
    sdk_url_consts: dict[str, str] = {}
    for sp in specs.values():
        if any(imap.has_package(imp) for imp in sp.imports):
            for k, v in sp.url_constants:
                sdk_url_consts[k] = v

    config_names = index.config_names | local_config_names
    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = {**index.global_constants, **mod_consts}

    mod_sdk_vars, mod_grpc_stubs = _bind_sdk_vars(
        tree.root_node, src, imap, index, specs, config_names
    )
    has_locust = imap.has_package("locust")

    scope_cache: dict[
        int, tuple[FunctionScope, dict[str, tuple[str, str]], dict[str, tuple[str, str]]]
    ] = {}

    def get_ctx(
        node: Node,
    ) -> tuple[FunctionScope, dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
        snode = enclosing_scope_node(node) or tree.root_node
        sid = snode.start_byte
        if sid not in scope_cache:
            fs = collect_scope(snode, src, consts)
            sv, gs = _bind_sdk_vars(snode, src, imap, index, specs, config_names)
            scope_cache[sid] = (fs, {**mod_sdk_vars, **sv}, {**mod_grpc_stubs, **gs})
        return scope_cache[sid]

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        scope, sdk_vars, grpc_stubs = get_ctx(node)
        root, steps = unwind_call_chain(node, src)

        if not steps:
            wrapped = _try_dispatch_wrapper(node, rel_path, line, fn, src, imap, index, sdk_vars)
            if wrapped is not None:
                calls.append(wrapped)
                continue
            fn_text = node_text(node.child_by_field_name("function"), src)
            if fn_text in ("urlopen", "urllib.request.urlopen") and imap.has_package("urllib"):
                pos, kw = call_args(node)
                url_node = pos[0] if pos else kw.get("url")
                cands = _resolve_url_candidates(
                    url_node, src, scope, consts, config_names, sdk_url_consts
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
            if last_attr in sp.deny_methods:
                continue
            if sp.allow_methods and last_attr not in sp.allow_methods:
                continue
            if sname == "boto3" and svc_hint:
                path = f"boto3/{svc_hint}.{last_attr}"
            elif sp.class_suffixes and svc_hint:
                path = f"{sname}/{svc_hint}.{last_attr}"
            elif sp.chained_resource_style and (root_attrs or len(steps) >= 2):
                chain_parts = root_attrs + [s[0] for s in steps]
                path = f"{sname}/{'.'.join(chain_parts)}"
            else:
                path = f"{sname}/{last_attr}"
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
        for sname, sp in specs.items():
            if sp.module_call_style and root_base in sp.imports and imap.has_package(sname):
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
                url_node, src, scope, consts, config_names, sdk_url_consts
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
