"""Python outbound_calls extractor (HTTP, gRPC, Kafka, AMQP, Redis, and client SDKs)."""

from __future__ import annotations

from collections import ChainMap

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
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.outbound.bindings import ScopeBindings, bind_scope_vars
from codefacts.languages.python.outbound.sdk_calls import (
    try_dispatch_wrapper,
    try_module_sdk_call,
    try_sdk_var_call,
)
from codefacts.languages.python.outbound.url_resolver import resolve_url_candidates
from codefacts.registry import get_sdk_specs
from codefacts.schema import OutboundCall, UnresolvedItem

__all__ = ["extract_outbound_calls"]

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
    sdk_url_consts: dict[str, str] = {
        k: v for sp in active_specs.values() for k, v in sp.url_constants
    }

    config_names = index.config_names | local_config_names
    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = ChainMap(mod_consts, index.global_constants)

    mod_bindings = bind_scope_vars(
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
    scope_cache: dict[int, tuple[FunctionScope, ScopeBindings]] = {}

    def get_ctx(node: Node, fn_name: str) -> tuple[FunctionScope, ScopeBindings]:
        snode = enclosing_scope_node(node) or tree.root_node
        sid = snode.start_byte
        if sid not in scope_cache:
            fs = collect_scope(snode, src, consts)
            b = bind_scope_vars(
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
            merged = ScopeBindings(
                sdk_vars={**mod_bindings.sdk_vars, **b.sdk_vars},
                grpc_stubs={**mod_bindings.grpc_stubs, **b.grpc_stubs},
                local_http_clients={**mod_bindings.local_http_clients, **b.local_http_clients},
                redis_vars={**mod_bindings.redis_vars, **b.redis_vars},
                kafka_vars={**mod_bindings.kafka_vars, **b.kafka_vars},
                amqp_vars={**mod_bindings.amqp_vars, **b.amqp_vars},
            )
            scope_cache[sid] = (fs, merged)
        return scope_cache[sid]

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        fn_short_scope = fn.split(".")[-1]
        cls_name = enclosing_class_name(node, src)
        scope, bindings = get_ctx(node, fn_short_scope)
        root, steps = unwind_call_chain(node, src)

        if not steps:
            wrapped = try_dispatch_wrapper(
                node, rel_path, line, fn, src, imap, index, scope, bindings.sdk_vars, specs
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
                if hw.method_param_idx is not None:
                    m_node = (
                        pos[hw.method_param_idx]
                        if hw.method_param_idx < len(pos)
                        else kw.get("method")
                    )
                    if m_node is not None and m_node.type == "string":
                        method = strip_quotes(node_text(m_node, src)).upper() or method
                url_node = pos[hw.url_param_idx] if hw.url_param_idx < len(pos) else kw.get("url")
                cands = resolve_url_candidates(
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
                cands = resolve_url_candidates(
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

        if len(steps) == 1 and root_text in bindings.grpc_stubs:
            svc, base_addr = bindings.grpc_stubs[root_text]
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

        if try_sdk_var_call(
            root_text,
            steps,
            last_attr,
            rel_path,
            line,
            fn,
            fn_short_scope,
            index,
            bindings.sdk_vars,
            specs,
            calls,
        ):
            continue

        if try_module_sdk_call(
            root_text, steps, last_attr, rel_path, line, fn, active_specs, calls
        ):
            continue

        if (
            root_text == "self"
            and len(steps) >= 1
            and (cls_name, steps[0][0]) in index.class_http_wrappers
        ):
            hw = index.class_http_wrappers[(cls_name, steps[0][0])]
            _, _, hpos, hkw = steps[0]
            method = hw.method
            if hw.method_param_idx is not None:
                m_node = (
                    hpos[hw.method_param_idx]
                    if hw.method_param_idx < len(hpos)
                    else hkw.get("method")
                )
                if m_node is not None and m_node.type == "string":
                    raw_m = strip_quotes(node_text(m_node, src)).upper()
                    method = raw_m or method
            url_node = hpos[hw.url_param_idx] if hw.url_param_idx < len(hpos) else hkw.get("url")
            cands = resolve_url_candidates(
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
                        reason="Dynamic URL expression in class HTTP wrapper could not be resolved",
                    )
                )
            continue

        self_client_key = (
            (cls_name, root_text.split(".", 1)[1]) if root_text.startswith("self.") else None
        )
        is_self_http_client = (
            self_client_key is not None and self_client_key in index.class_http_clients
        )

        is_http_receiver = (
            root_text in _HTTP_LIBS
            or root_text in index.http_client_symbols
            or root_text in bindings.local_http_clients
            or is_self_http_client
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
            if method in ("REQUEST", "SEND_REQUEST"):
                method_node = h_pos[0] if h_pos else h_kw.get("method")
                if method_node is not None and method_node.type == "string":
                    method = strip_quotes(node_text(method_node, src)).upper() or "GET"
                url_node = h_pos[1] if len(h_pos) >= 2 else h_kw.get("url")
            cands = resolve_url_candidates(
                url_node,
                src,
                scope,
                consts,
                config_names,
                sdk_url_consts,
                index.class_string_attrs,
                cls_name,
            )
            if is_self_http_client and self_client_key is not None:
                base_cfg, base_pfx = index.class_http_clients[self_client_key]
            else:
                base_cfg, base_pfx = bindings.local_http_clients.get(root_text, ("", ""))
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
                root_text in bindings.redis_vars
                or "redis" in root_text.lower()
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
                    base=bindings.redis_vars.get(root_text, ""),
                    path=key,
                )
            )
        elif (
            (
                imap.has_package("kafka")
                or imap.has_package("confluent_kafka")
                or imap.has_package("aiokafka")
            )
            and last_attr in ("send", "produce", "send_and_wait")
            and (
                root_text in bindings.kafka_vars
                or "kafka" in root_text.lower()
                or "producer" in root_text.lower()
            )
        ):
            topic = strip_quotes(node_text(last_pos[0], src)) if last_pos else ""
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="kafka",
                    method="PRODUCE",
                    base=bindings.kafka_vars.get(root_text, ""),
                    path=topic,
                )
            )
        elif (imap.has_package("pika") or imap.has_package("aio_pika")) and (
            last_attr == "basic_publish"
            or (last_attr == "publish" and imap.has_package("aio_pika"))
        ):
            rk = (
                strip_quotes(node_text(last_kw["routing_key"], src))
                if "routing_key" in last_kw
                else (
                    strip_quotes(node_text(last_pos[1], src))
                    if (
                        last_attr == "publish"
                        and len(last_pos) >= 2
                        and last_pos[1].type == "string"
                    )
                    else ""
                )
            )
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="amqp",
                    method="PUBLISH",
                    base=bindings.amqp_vars.get(root_text, ""),
                    path=rk,
                )
            )

    return calls, unresolved
