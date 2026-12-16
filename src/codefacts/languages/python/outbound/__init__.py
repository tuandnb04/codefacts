"""Python outbound_calls extractor (HTTP, gRPC, Kafka, AMQP, Redis, and client SDKs)."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    camel_to_snake,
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
from codefacts.languages.python.indexing.models import HttpWrapperSpec
from codefacts.languages.python.outbound.bindings import (
    ScopeBindingContext,
    ScopeBindings,
    bind_scope_vars,
)
from codefacts.languages.python.outbound.sdk_calls import (
    SdkCallContext,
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


@dataclass(frozen=True)
class _OutboundFileCtx:
    rel_path: str
    src: bytes
    imap: ImportMap
    index: RepoIndex
    specs: dict[str, SdkSpec]
    consts: Mapping[str, str]
    config_names: set[str]
    sdk_url_consts: dict[str, str]
    has_locust: bool
    calls: list[OutboundCall]
    unresolved: list[UnresolvedItem]


@dataclass(frozen=True)
class _CallSite:
    line: int
    fn: str
    cls_name: str
    scope: FunctionScope
    bindings: ScopeBindings


def _emit_resolved_http_calls(
    url_node: Node | None,
    method: str,
    file_ctx: _OutboundFileCtx,
    site: _CallSite,
    *,
    fallback_base: str = "",
    base_prefix: str = "",
    require_relative_path: bool = False,
    unresolved_reason: str = "Dynamic URL expression could not be resolved statically",
) -> None:
    candidates = resolve_url_candidates(
        url_node,
        file_ctx.src,
        site.scope,
        file_ctx.consts,
        file_ctx.config_names,
        file_ctx.sdk_url_consts,
        file_ctx.index.class_string_attrs,
        site.cls_name,
    )
    if candidates:
        for cand_base, cand_path in candidates:
            resolved_base, resolved_path = cand_base, cand_path
            if not resolved_base:
                if require_relative_path:
                    if fallback_base and resolved_path.startswith("/"):
                        resolved_base = fallback_base
                    elif base_prefix and resolved_path.startswith("/"):
                        resolved_path = base_prefix.rstrip("/") + resolved_path
                elif fallback_base and not resolved_path.startswith(("http://", "https://")):
                    resolved_base = fallback_base
            file_ctx.calls.append(
                OutboundCall(
                    file=file_ctx.rel_path,
                    line=site.line,
                    function=site.fn,
                    protocol="http",
                    method=method,
                    base=resolved_base,
                    path=resolved_path,
                )
            )
    else:
        file_ctx.unresolved.append(
            UnresolvedItem(
                file=file_ctx.rel_path,
                line=site.line,
                kind="outbound_call",
                reason=unresolved_reason,
            )
        )


def _build_sdk_call_ctx(file_ctx: _OutboundFileCtx, site: _CallSite) -> SdkCallContext:
    return SdkCallContext(
        rel_path=file_ctx.rel_path,
        line=site.line,
        function=site.fn,
        src=file_ctx.src,
        imports=file_ctx.imap,
        index=file_ctx.index,
        scope=site.scope,
        sdk_vars=site.bindings.sdk_vars,
        specs=file_ctx.specs,
    )


def _emit_http_wrapper_call(
    wrapper_spec: HttpWrapperSpec,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    file_ctx: _OutboundFileCtx,
    site: _CallSite,
    *,
    unresolved_reason: str,
) -> None:
    method = wrapper_spec.method
    if wrapper_spec.method_param_idx is not None:
        method_node = (
            pos_args[wrapper_spec.method_param_idx]
            if wrapper_spec.method_param_idx < len(pos_args)
            else kw_args.get("method")
        )
        if method_node is not None and method_node.type == "string":
            method = strip_quotes(node_text(method_node, file_ctx.src)).upper() or method
    url_node = (
        pos_args[wrapper_spec.url_param_idx]
        if wrapper_spec.url_param_idx < len(pos_args)
        else kw_args.get("url")
    )
    _emit_resolved_http_calls(
        url_node,
        method,
        file_ctx,
        site,
        fallback_base=wrapper_spec.base_config,
        unresolved_reason=unresolved_reason,
    )


def _try_standalone_call(
    node: Node,
    file_ctx: _OutboundFileCtx,
    site: _CallSite,
) -> None:
    wrapped = try_dispatch_wrapper(node, _build_sdk_call_ctx(file_ctx, site))
    if wrapped is not None:
        file_ctx.calls.append(wrapped)
        return
    fn_text = node_text(node.child_by_field_name("function"), file_ctx.src)
    fn_short = fn_text.split(".")[-1]
    if fn_short in file_ctx.index.http_wrappers:
        pos_args, kw_args = call_args(node)
        _emit_http_wrapper_call(
            file_ctx.index.http_wrappers[fn_short],
            pos_args,
            kw_args,
            file_ctx,
            site,
            unresolved_reason="Dynamic URL expression in HTTP wrapper could not be resolved",
        )
        return
    if fn_text in ("urlopen", "urllib.request.urlopen") and file_ctx.imap.has_package("urllib"):
        pos_args, kw_args = call_args(node)
        url_node = pos_args[0] if pos_args else kw_args.get("url")
        _emit_resolved_http_calls(url_node, "GET", file_ctx, site)


def _try_class_http_wrapper(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    file_ctx: _OutboundFileCtx,
    site: _CallSite,
) -> bool:
    if not (
        root_text == "self"
        and len(steps) >= 1
        and (site.cls_name, steps[0][0]) in file_ctx.index.class_http_wrappers
    ):
        return False
    wrapper_spec = file_ctx.index.class_http_wrappers[(site.cls_name, steps[0][0])]
    _, _, call_pos_args, call_kwargs = steps[0]
    _emit_http_wrapper_call(
        wrapper_spec,
        call_pos_args,
        call_kwargs,
        file_ctx,
        site,
        unresolved_reason="Dynamic URL expression in class HTTP wrapper could not be resolved",
    )
    return True


def _try_http_client_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    file_ctx: _OutboundFileCtx,
    site: _CallSite,
) -> bool:
    self_client_key = (
        (site.cls_name, root_text.split(".", 1)[1]) if root_text.startswith("self.") else None
    )
    is_self_http_client = (
        self_client_key is not None and self_client_key in file_ctx.index.class_http_clients
    )
    is_http_receiver = (
        root_text in _HTTP_LIBS
        or root_text in file_ctx.index.http_client_symbols
        or root_text in site.bindings.local_http_clients
        or is_self_http_client
        or (file_ctx.has_locust and (root_text == "self.client" or root_text.endswith(".client")))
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
            method = strip_quotes(node_text(method_node, file_ctx.src)).upper() or "GET"
        url_node = step_pos_args[1] if len(step_pos_args) >= 2 else step_kwargs.get("url")

    if is_self_http_client and self_client_key is not None:
        base_cfg, base_pfx = file_ctx.index.class_http_clients[self_client_key]
    else:
        base_cfg, base_pfx = site.bindings.local_http_clients.get(root_text, ("", ""))

    _emit_resolved_http_calls(
        url_node,
        method,
        file_ctx,
        site,
        fallback_base=base_cfg,
        base_prefix=base_pfx,
        require_relative_path=True,
    )
    return True


def _has_ident_token(text: str, candidates: tuple[str, ...]) -> bool:
    tokens: set[str] = set()
    for seg in re.split(r"[._0-9]+", text):
        if seg:
            tokens.update(p for p in camel_to_snake(seg).split("_") if p)
    return any(cand in tokens for cand in candidates)


def _try_messaging_call(
    root_text: str,
    last_attr: str,
    last_pos: list[Node],
    last_kw: dict[str, Node],
    file_ctx: _OutboundFileCtx,
    site: _CallSite,
) -> None:
    if (
        file_ctx.imap.has_package("redis")
        and last_attr in _REDIS_CMDS
        and (
            root_text in site.bindings.redis_vars
            or _has_ident_token(root_text, ("redis",))
            or any(
                node_text(rhs, file_ctx.src).startswith(
                    ("redis.", "Redis(", "StrictRedis(", "from_url(")
                )
                for rhs in site.scope.var_exprs.get(root_text, [])
            )
        )
    ):
        key = strip_quotes(node_text(last_pos[0], file_ctx.src)) if last_pos else ""
        file_ctx.calls.append(
            OutboundCall(
                file=file_ctx.rel_path,
                line=site.line,
                function=site.fn,
                protocol="redis",
                method=last_attr.upper(),
                base=site.bindings.redis_vars.get(root_text, ""),
                path=key,
            )
        )
    elif (
        (
            file_ctx.imap.has_package("kafka")
            or file_ctx.imap.has_package("confluent_kafka")
            or file_ctx.imap.has_package("aiokafka")
        )
        and last_attr in ("send", "produce", "send_and_wait")
        and (
            root_text in site.bindings.kafka_vars
            or _has_ident_token(root_text, ("kafka", "producer"))
        )
    ):
        topic = strip_quotes(node_text(last_pos[0], file_ctx.src)) if last_pos else ""
        file_ctx.calls.append(
            OutboundCall(
                file=file_ctx.rel_path,
                line=site.line,
                function=site.fn,
                protocol="kafka",
                method="PRODUCE",
                base=site.bindings.kafka_vars.get(root_text, ""),
                path=topic,
            )
        )
    elif (file_ctx.imap.has_package("pika") or file_ctx.imap.has_package("aio_pika")) and (
        last_attr == "basic_publish"
        or (last_attr == "publish" and file_ctx.imap.has_package("aio_pika"))
    ):
        routing_key = (
            strip_quotes(node_text(last_kw["routing_key"], file_ctx.src))
            if "routing_key" in last_kw
            else (
                strip_quotes(node_text(last_pos[1], file_ctx.src))
                if (
                    last_attr == "publish"
                    and len(last_pos) >= 2
                    and last_pos[1].type == "string"
                )
                else ""
            )
        )
        file_ctx.calls.append(
            OutboundCall(
                file=file_ctx.rel_path,
                line=site.line,
                function=site.fn,
                protocol="amqp",
                method="PUBLISH",
                base=site.bindings.amqp_vars.get(root_text, ""),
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

    def _binding_ctx(fn_name: str) -> ScopeBindingContext:
        return ScopeBindingContext(
            rel_path=rel_path,
            fn_name=fn_name,
            src=src,
            imap=imap,
            index=index,
            specs=specs,
            config_names=config_names,
            consts=consts,
            sdk_url_consts=sdk_url_consts,
        )

    mod_bindings = bind_scope_vars(tree.root_node, _binding_ctx("<module>"))
    file_ctx = _OutboundFileCtx(
        rel_path=rel_path,
        src=src,
        imap=imap,
        index=index,
        specs=specs,
        consts=consts,
        config_names=config_names,
        sdk_url_consts=sdk_url_consts,
        has_locust=imap.has_package("locust"),
        calls=calls,
        unresolved=unresolved,
    )
    scope_cache: dict[int, tuple[FunctionScope, ScopeBindings]] = {}

    def get_ctx(node: Node, fn_name: str) -> tuple[FunctionScope, ScopeBindings]:
        scope_node = enclosing_scope_node(node) or tree.root_node
        scope_id = scope_node.start_byte
        if scope_id not in scope_cache:
            fn_scope = collect_scope(scope_node, src, consts)
            local_bindings = bind_scope_vars(scope_node, _binding_ctx(fn_name))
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
        site = _CallSite(line=line, fn=fn, cls_name=cls_name, scope=scope, bindings=bindings)
        root, steps = unwind_call_chain(node, src)

        if not steps:
            _try_standalone_call(node, file_ctx, site)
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

        sdk_ctx = _build_sdk_call_ctx(file_ctx, site)
        if try_sdk_var_call(
            root_text,
            steps,
            last_attr,
            fn_short_scope,
            sdk_ctx,
            calls,
        ):
            continue

        if try_module_sdk_call(
            root_text, steps, last_attr, sdk_ctx, active_specs, calls
        ):
            continue

        if _try_class_http_wrapper(root_text, steps, file_ctx, site):
            continue

        if _try_http_client_call(root_text, steps, file_ctx, site):
            continue

        _try_messaging_call(root_text, last_attr, last_pos, last_kw, file_ctx, site)

    return calls, unresolved
