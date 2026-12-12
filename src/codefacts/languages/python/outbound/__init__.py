"""Python outbound_calls extractor (HTTP, gRPC, Kafka, AMQP, Redis, and client SDKs)."""

from __future__ import annotations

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
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.outbound.bindings import ScopeBindings, bind_scope_vars
from codefacts.languages.python.outbound.sdk_calls import (
    try_dispatch_wrapper,
    try_module_sdk_call,
    try_sdk_var_call,
)
from codefacts.languages.python.outbound.url_resolver import resolve_url_candidates
from codefacts.registry import SdkSpec, get_sdk_specs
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


def _emit_resolved_http_calls(
    url_node: Node | None,
    method: str,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    consts: Mapping[str, str],
    config_names: set[str],
    sdk_url_consts: dict[str, str],
    index: RepoIndex,
    cls_name: str,
    calls: list[OutboundCall],
    unresolved: list[UnresolvedItem],
    *,
    fallback_base: str = "",
    base_prefix: str = "",
    require_relative_path: bool = False,
    unresolved_reason: str = "Dynamic URL expression could not be resolved statically",
) -> None:
    candidates = resolve_url_candidates(
        url_node,
        src,
        scope,
        consts,
        config_names,
        sdk_url_consts,
        index.class_string_attrs,
        cls_name,
    )
    if candidates:
        for base, path in candidates:
            if not base:
                if require_relative_path:
                    if fallback_base and path.startswith("/"):
                        base = fallback_base
                    elif base_prefix and path.startswith("/"):
                        path = base_prefix.rstrip("/") + path
                elif fallback_base and not path.startswith(("http://", "https://")):
                    base = fallback_base
            calls.append(
                OutboundCall(
                    file=rel_path,
                    line=line,
                    function=fn,
                    protocol="http",
                    method=method,
                    base=base,
                    path=path,
                )
            )
    else:
        unresolved.append(
            UnresolvedItem(
                file=rel_path,
                line=line,
                kind="outbound_call",
                reason=unresolved_reason,
            )
        )


def _try_standalone_call(
    node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    scope: FunctionScope,
    bindings: ScopeBindings,
    specs: dict[str, SdkSpec],
    consts: Mapping[str, str],
    config_names: set[str],
    sdk_url_consts: dict[str, str],
    cls_name: str,
    calls: list[OutboundCall],
    unresolved: list[UnresolvedItem],
) -> None:
    wrapped = try_dispatch_wrapper(
        node, rel_path, line, fn, src, imap, index, scope, bindings.sdk_vars, specs
    )
    if wrapped is not None:
        calls.append(wrapped)
        return
    fn_text = node_text(node.child_by_field_name("function"), src)
    fn_short = fn_text.split(".")[-1]
    if fn_short in index.http_wrappers:
        wrapper_spec = index.http_wrappers[fn_short]
        pos_args, kw_args = call_args(node)
        method = wrapper_spec.method
        if wrapper_spec.method_param_idx is not None:
            method_node = (
                pos_args[wrapper_spec.method_param_idx]
                if wrapper_spec.method_param_idx < len(pos_args)
                else kw_args.get("method")
            )
            if method_node is not None and method_node.type == "string":
                method = strip_quotes(node_text(method_node, src)).upper() or method
        url_node = (
            pos_args[wrapper_spec.url_param_idx]
            if wrapper_spec.url_param_idx < len(pos_args)
            else kw_args.get("url")
        )
        _emit_resolved_http_calls(
            url_node,
            method,
            rel_path,
            line,
            fn,
            src,
            scope,
            consts,
            config_names,
            sdk_url_consts,
            index,
            cls_name,
            calls,
            unresolved,
            fallback_base=wrapper_spec.base_config,
            unresolved_reason="Dynamic URL expression in HTTP wrapper could not be resolved",
        )
        return
    if fn_text in ("urlopen", "urllib.request.urlopen") and imap.has_package("urllib"):
        pos_args, kw_args = call_args(node)
        url_node = pos_args[0] if pos_args else kw_args.get("url")
        _emit_resolved_http_calls(
            url_node,
            "GET",
            rel_path,
            line,
            fn,
            src,
            scope,
            consts,
            config_names,
            sdk_url_consts,
            index,
            cls_name,
            calls,
            unresolved,
        )


def _try_class_http_wrapper(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    consts: Mapping[str, str],
    config_names: set[str],
    sdk_url_consts: dict[str, str],
    index: RepoIndex,
    cls_name: str,
    calls: list[OutboundCall],
    unresolved: list[UnresolvedItem],
) -> bool:
    if not (
        root_text == "self"
        and len(steps) >= 1
        and (cls_name, steps[0][0]) in index.class_http_wrappers
    ):
        return False
    wrapper_spec = index.class_http_wrappers[(cls_name, steps[0][0])]
    _, _, call_pos_args, call_kwargs = steps[0]
    method = wrapper_spec.method
    if wrapper_spec.method_param_idx is not None:
        method_node = (
            call_pos_args[wrapper_spec.method_param_idx]
            if wrapper_spec.method_param_idx < len(call_pos_args)
            else call_kwargs.get("method")
        )
        if method_node is not None and method_node.type == "string":
            raw_method = strip_quotes(node_text(method_node, src)).upper()
            method = raw_method or method
    url_node = (
        call_pos_args[wrapper_spec.url_param_idx]
        if wrapper_spec.url_param_idx < len(call_pos_args)
        else call_kwargs.get("url")
    )
    _emit_resolved_http_calls(
        url_node,
        method,
        rel_path,
        line,
        fn,
        src,
        scope,
        consts,
        config_names,
        sdk_url_consts,
        index,
        cls_name,
        calls,
        unresolved,
        fallback_base=wrapper_spec.base_config,
        unresolved_reason="Dynamic URL expression in class HTTP wrapper could not be resolved",
    )
    return True


def _try_http_client_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    bindings: ScopeBindings,
    consts: Mapping[str, str],
    config_names: set[str],
    sdk_url_consts: dict[str, str],
    index: RepoIndex,
    cls_name: str,
    has_locust: bool,
    calls: list[OutboundCall],
    unresolved: list[UnresolvedItem],
) -> bool:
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
    if not (is_http_receiver and http_step is not None):
        return False

    step_attr, _, step_pos_args, step_kwargs = http_step
    method = step_attr.upper()
    url_node = step_pos_args[0] if step_pos_args else step_kwargs.get("url")
    if method in ("REQUEST", "SEND_REQUEST"):
        method_node = step_pos_args[0] if step_pos_args else step_kwargs.get("method")
        if method_node is not None and method_node.type == "string":
            method = strip_quotes(node_text(method_node, src)).upper() or "GET"
        url_node = step_pos_args[1] if len(step_pos_args) >= 2 else step_kwargs.get("url")

    if is_self_http_client and self_client_key is not None:
        base_cfg, base_pfx = index.class_http_clients[self_client_key]
    else:
        base_cfg, base_pfx = bindings.local_http_clients.get(root_text, ("", ""))

    _emit_resolved_http_calls(
        url_node,
        method,
        rel_path,
        line,
        fn,
        src,
        scope,
        consts,
        config_names,
        sdk_url_consts,
        index,
        cls_name,
        calls,
        unresolved,
        fallback_base=base_cfg,
        base_prefix=base_pfx,
        require_relative_path=True,
    )
    return True


def _try_messaging_call(
    root_text: str,
    last_attr: str,
    last_pos: list[Node],
    last_kw: dict[str, Node],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    imap: ImportMap,
    scope: FunctionScope,
    bindings: ScopeBindings,
    calls: list[OutboundCall],
) -> None:
    if (
        imap.has_package("redis")
        and last_attr in _REDIS_CMDS
        and (
            root_text in bindings.redis_vars
            or "redis" in root_text.lower()
            or any(
                node_text(rhs, src).startswith(("redis.", "Redis(", "StrictRedis(", "from_url("))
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
        last_attr == "basic_publish" or (last_attr == "publish" and imap.has_package("aio_pika"))
    ):
        routing_key = (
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
                path=routing_key,
            )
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
        sdk_name: sdk_spec
        for sdk_name, sdk_spec in specs.items()
        if any(imap.has_package(imp) for imp in sdk_spec.imports)
    }
    sdk_url_consts: dict[str, str] = {
        k: v for sdk_spec in active_specs.values() for k, v in sdk_spec.url_constants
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
        scope_node = enclosing_scope_node(node) or tree.root_node
        scope_id = scope_node.start_byte
        if scope_id not in scope_cache:
            fn_scope = collect_scope(scope_node, src, consts)
            local_bindings = bind_scope_vars(
                scope_node,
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
                sdk_vars={**mod_bindings.sdk_vars, **local_bindings.sdk_vars},
                grpc_stubs={**mod_bindings.grpc_stubs, **local_bindings.grpc_stubs},
                local_http_clients={
                    **mod_bindings.local_http_clients,
                    **local_bindings.local_http_clients,
                },
                redis_vars={**mod_bindings.redis_vars, **local_bindings.redis_vars},
                kafka_vars={**mod_bindings.kafka_vars, **local_bindings.kafka_vars},
                amqp_vars={**mod_bindings.amqp_vars, **local_bindings.amqp_vars},
            )
            scope_cache[scope_id] = (fn_scope, merged)
        return scope_cache[scope_id]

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
            _try_standalone_call(
                node,
                rel_path,
                line,
                fn,
                src,
                imap,
                index,
                scope,
                bindings,
                specs,
                consts,
                config_names,
                sdk_url_consts,
                cls_name,
                calls,
                unresolved,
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

        if _try_class_http_wrapper(
            root_text,
            steps,
            rel_path,
            line,
            fn,
            src,
            scope,
            consts,
            config_names,
            sdk_url_consts,
            index,
            cls_name,
            calls,
            unresolved,
        ):
            continue

        if _try_http_client_call(
            root_text,
            steps,
            rel_path,
            line,
            fn,
            src,
            scope,
            bindings,
            consts,
            config_names,
            sdk_url_consts,
            index,
            cls_name,
            has_locust,
            calls,
            unresolved,
        ):
            continue

        _try_messaging_call(
            root_text,
            last_attr,
            last_pos,
            last_kw,
            rel_path,
            line,
            fn,
            src,
            imap,
            scope,
            bindings,
            calls,
        )

    return calls, unresolved
