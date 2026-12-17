"""Python outbound_calls extractor (HTTP, gRPC, Kafka, AMQP, Redis, and client SDKs)."""

from collections import ChainMap

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    CallStep,
    FunctionScope,
    ImportMap,
    ScopeCache,
    call_args,
    callee_text,
    describe_dynamic_expr,
    enclosing_class_name,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    ident_tokens,
    is_outermost_chain_call,
    node_text,
    quoted_text,
    unwind_call_chain,
    unwrap_parens,
    walk,
)
from codefacts.languages.python.client_specs import (
    active_sdk_specs,
    active_url_constants,
)
from codefacts.languages.python.constants import (
    AMQP_PACKAGES,
    HTTP_LIBS,
    KAFKA_PACKAGES,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.http_wrappers import resolve_receiver_class
from codefacts.languages.python.indexing.models import HttpWrapperSpec
from codefacts.languages.python.outbound.bindings import (
    _extract_grpc_channel_base,
    bind_scope_vars,
)
from codefacts.languages.python.outbound.context import CallSite, OutboundFileCtx, ScopeBindings
from codefacts.languages.python.outbound.sdk_calls import (
    try_dispatch_wrapper,
    try_module_sdk_call,
    try_sdk_var_call,
)
from codefacts.languages.python.outbound.url_resolver import resolve_url_candidates
from codefacts.languages.python.patterns import (
    HTTP_REQUEST_METHODS,
    direct_http_func_method,
    extract_grpc_stub_service,
    extract_http_client_base_node,
    extract_http_method_and_url,
    is_framework_http_client,
    is_http_client_ctor,
    is_http_lib_module,
    resolve_imported_module,
)
from codefacts.registry import get_sdk_specs
from codefacts.schema import OutboundCall, UnresolvedItem
from codefacts.ts_utils import HTTP_METHODS, join_url_paths

__all__ = ["extract_outbound_calls"]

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


def _effective_config_objects(file_ctx: OutboundFileCtx, site: CallSite) -> dict[str, set[str]]:
    merged = {
        **file_ctx.config_objects,
        **site.bindings.local_config_objects,
    }
    if site.cls_name:
        self_attrs: set[str] = set(merged.get("self", set()))
        for cls_key in file_ctx.index.iter_class_mro(file_ctx.rel_path, site.cls_name):
            self_attrs.update(file_ctx.index.config.classes_by_file.get(cls_key, ()))
        if self_attrs:
            merged["self"] = self_attrs
    return merged


def _describe_unresolved_url(
    url_node: Node | None,
    file_ctx: OutboundFileCtx,
    site: CallSite,
    *,
    context_label: str = "",
) -> str:
    if url_node is None:
        base_msg = "Missing URL argument"
    elif (
        url_node.type == "identifier" and node_text(url_node, file_ctx.src) in site.scope.var_exprs
    ):
        base_msg = f"URL built from dynamic variable '{node_text(url_node, file_ctx.src)}'"
    else:
        base_msg = describe_dynamic_expr(
            url_node,
            file_ctx.src,
            subject="URL",
            var_prefix="comes from parameter",
            attr_prefix="read from runtime attribute",
            call_prefix="returned by call",
            fallback="URL built from dynamic expression",
        )
        if url_node.type == "identifier":
            base_msg += " with no in-scope value"
    return f"{base_msg} ({context_label})" if context_label else base_msg


def _is_called_wrapper_url_param(
    url_node: Node | None, file_ctx: OutboundFileCtx, site: CallSite
) -> bool:
    if url_node is None or url_node.type != "identifier":
        return False
    param_name = node_text(url_node, file_ctx.src)
    if site.cls_name:
        cls_key = (file_ctx.rel_path, site.cls_name, site.fn_short)
        spec = file_ctx.index.outbound.class_http_wrappers_by_file.get(cls_key)
        if (
            spec is not None
            and spec.url_param_name == param_name
            and cls_key in file_ctx.index.outbound.called_class_http_wrappers
        ):
            return True
    mod_key = (file_ctx.rel_path, site.fn_short)
    spec = file_ctx.index.outbound.http_wrappers_by_file.get(mod_key)
    return (
        spec is not None
        and spec.url_param_name == param_name
        and mod_key in file_ctx.index.outbound.called_http_wrappers
    )


def _emit_resolved_http_calls(
    url_node: Node | None,
    method: str,
    file_ctx: OutboundFileCtx,
    site: CallSite,
    *,
    fallback_base: str = "",
    base_prefix: str = "",
    require_relative_path: bool = False,
    context_label: str = "",
) -> None:
    candidates = resolve_url_candidates(
        url_node,
        file_ctx,
        scope=site.scope,
        config_objects=_effective_config_objects(file_ctx, site),
        cls_name=site.cls_name,
    )
    if candidates:
        for cand_base, cand_path in candidates:
            resolved_base, resolved_path = cand_base, cand_path
            if not resolved_base:
                if require_relative_path:
                    if resolved_path.startswith("/"):
                        if base_prefix:
                            resolved_path = base_prefix.rstrip("/") + resolved_path
                        if fallback_base:
                            resolved_base = fallback_base
                elif not resolved_path.startswith(("http://", "https://")):
                    if base_prefix:
                        resolved_path = join_url_paths(base_prefix, resolved_path)
                    if fallback_base:
                        resolved_base = fallback_base
            file_ctx.add_call(site, "http", method, resolved_base, resolved_path)
    elif not _is_called_wrapper_url_param(url_node, file_ctx, site):
        file_ctx.add_unresolved(
            site.line,
            _describe_unresolved_url(url_node, file_ctx, site, context_label=context_label),
        )


def _emit_http_wrapper_call(
    wrapper_spec: HttpWrapperSpec,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    file_ctx: OutboundFileCtx,
    site: CallSite,
    *,
    context_label: str,
) -> None:
    method = wrapper_spec.method
    if wrapper_spec.method_param_idx is not None:
        method_node = (
            pos_args[wrapper_spec.method_param_idx]
            if wrapper_spec.method_param_idx < len(pos_args)
            else (
                (
                    kw_args.get(wrapper_spec.method_param_name)
                    if wrapper_spec.method_param_name
                    else None
                )
                or kw_args.get("method")
            )
        )
        if method_node is not None and method_node.type == "string":
            method = quoted_text(method_node, file_ctx.src).upper() or method
    url_node = (
        pos_args[wrapper_spec.url_param_idx]
        if wrapper_spec.url_param_idx < len(pos_args)
        else (
            (kw_args.get(wrapper_spec.url_param_name) if wrapper_spec.url_param_name else None)
            or kw_args.get("url")
        )
    )
    _emit_resolved_http_calls(
        url_node,
        method,
        file_ctx,
        site,
        fallback_base=wrapper_spec.base_config,
        base_prefix=wrapper_spec.base_prefix,
        context_label=context_label,
    )


def _unwrap_urllib_request(
    arg_node: Node | None, file_ctx: OutboundFileCtx, site: CallSite
) -> tuple[Node | None, str]:
    cur = unwrap_parens(arg_node)
    if cur is not None and cur.type == "identifier":
        rhs_list = site.scope.var_exprs.get(node_text(cur, file_ctx.src), ())
        if rhs_list:
            cur = unwrap_parens(rhs_list[-1])
    if cur is not None and cur.type == "call":
        fn_text = callee_text(cur, file_ctx.src)
        is_req = (
            (
                fn_text in ("Request", "urllib.request.Request")
                and file_ctx.imap.has_package("urllib")
            )
            or file_ctx.imap.symbols.get(fn_text) == ("urllib.request", "Request")
            or (
                "." in fn_text
                and resolve_imported_module(fn_text, file_ctx.imap) == "urllib.request.Request"
            )
        )
        if is_req:
            req_pos, req_kw = call_args(cur)
            url_node = req_pos[0] if req_pos else req_kw.get("url")
            method_node = req_kw.get("method")
            if method_node is not None and method_node.type == "string":
                method = quoted_text(method_node, file_ctx.src).upper() or "GET"
            elif (len(req_pos) >= 2 and req_pos[1].type != "none") or (
                "data" in req_kw and req_kw["data"].type != "none"
            ):
                method = "POST"
            else:
                method = "GET"
            return url_node, method
    return arg_node, "GET"


def _handle_urlopen_call(
    pos_args: list[Node], kw_args: dict[str, Node], file_ctx: OutboundFileCtx, site: CallSite
) -> None:
    raw_arg = pos_args[0] if pos_args else kw_args.get("url")
    url_node, method = _unwrap_urllib_request(raw_arg, file_ctx, site)
    _emit_resolved_http_calls(url_node, method, file_ctx, site)


def _handle_standalone_call(
    node: Node,
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> None:
    wrapped = try_dispatch_wrapper(node, file_ctx, site)
    if wrapped is not None:
        file_ctx.calls.append(wrapped)
        return
    fn_text = callee_text(node, file_ctx.src)
    wrapper_hit = file_ctx.index.resolve_from_map(
        file_ctx.rel_path, fn_text, file_ctx.index.outbound.http_wrappers_by_file, file_ctx.imap
    )
    if wrapper_hit is not None:
        pos_args, kw_args = call_args(node)
        _emit_http_wrapper_call(
            wrapper_hit[1],
            pos_args,
            kw_args,
            file_ctx,
            site,
            context_label="HTTP wrapper",
        )
        return
    direct_method = direct_http_func_method(fn_text, file_ctx.imap)
    if direct_method is not None:
        pos_args, kw_args = call_args(node)
        url_node, method, _ = extract_http_method_and_url(
            direct_method, pos_args, kw_args, file_ctx.src, request_attrs=HTTP_REQUEST_METHODS
        )
        _emit_resolved_http_calls(url_node, method, file_ctx, site)
        return
    is_urlopen = (
        (fn_text in ("urlopen", "urllib.request.urlopen") and file_ctx.imap.has_package("urllib"))
        or file_ctx.imap.symbols.get(fn_text) == ("urllib.request", "urlopen")
        or (
            "." in fn_text
            and resolve_imported_module(fn_text, file_ctx.imap) == "urllib.request.urlopen"
        )
    )
    if is_urlopen:
        pos_args, kw_args = call_args(node)
        _handle_urlopen_call(pos_args, kw_args, file_ctx, site)


def _handle_class_http_wrapper(
    root: Node,
    root_text: str,
    steps: list[CallStep],
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> bool:
    if not file_ctx.index.outbound.class_http_wrappers_by_file or not steps:
        return False
    cls_key = resolve_receiver_class(
        root,
        root_text,
        file_ctx.rel_path,
        site.cls_name,
        site.scope,
        file_ctx.imap,
        file_ctx.index,
        file_ctx.src,
    )
    if cls_key is None:
        return False
    wrapper_spec = file_ctx.index.resolve_class_member(
        cls_key[0],
        cls_key[1],
        steps[0][0],
        file_ctx.index.outbound.class_http_wrappers_by_file,
    )
    if wrapper_spec is None:
        return False
    _, _, call_pos_args, call_kwargs = steps[0]
    _emit_http_wrapper_call(
        wrapper_spec,
        call_pos_args,
        call_kwargs,
        file_ctx,
        site,
        context_label="class HTTP wrapper",
    )
    return True


def _extract_inline_http_client_base(
    root: Node,
    root_text: str,
    steps: list[CallStep],
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> tuple[str, str] | None:
    if root.type == "call":
        callee_name = callee_text(root, file_ctx.src)
        if not is_http_client_ctor(callee_name, file_ctx.imap):
            return None
        call_pos, call_kwargs = call_args(root)
        callee_short = callee_name.split(".")[-1]
    elif len(steps) >= 2 and is_http_client_ctor(f"{root_text}.{steps[0][0]}", file_ctx.imap):
        callee_short = steps[0][0]
        call_pos, call_kwargs = steps[0][2], steps[0][3]
    else:
        return None
    base_node = extract_http_client_base_node(callee_short, call_pos, call_kwargs)
    if base_node is None:
        return ("", "")
    cands = resolve_url_candidates(
        base_node,
        file_ctx,
        scope=site.scope,
        config_objects=_effective_config_objects(file_ctx, site),
        cls_name=site.cls_name,
    )
    return cands[0] if cands else ("", "")


def _handle_http_client_call(
    root: Node,
    root_text: str,
    steps: list[CallStep],
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> bool:
    self_attr = root_text.split(".", 1)[1] if root_text.startswith("self.") else ""
    self_client_pair = (
        file_ctx.index.resolve_class_member(
            file_ctx.rel_path,
            site.cls_name,
            self_attr,
            file_ctx.index.outbound.class_http_clients_by_file,
        )
        if self_attr and site.cls_name
        else None
    )
    inline_client_pair = _extract_inline_http_client_base(root, root_text, steps, file_ctx, site)
    is_http_receiver = (
        is_http_lib_module(root_text, file_ctx.imap, libs=HTTP_LIBS)
        or root_text in file_ctx.local_http_symbols
        or root_text in site.bindings.local_http_clients
        or self_client_pair is not None
        or inline_client_pair is not None
        or is_framework_http_client(root_text, file_ctx.imap)
    )
    http_step = next(
        (s for s in steps if s[0] in HTTP_METHODS or s[0] in HTTP_REQUEST_METHODS),
        None,
    )
    if not (is_http_receiver and http_step is not None):
        return False

    step_attr, _, step_pos_args, step_kwargs = http_step
    url_node, method, _ = extract_http_method_and_url(
        step_attr,
        step_pos_args,
        step_kwargs,
        file_ctx.src,
        request_attrs=HTTP_REQUEST_METHODS,
    )

    if self_client_pair is not None:
        base_cfg, base_pfx = self_client_pair
    elif inline_client_pair is not None:
        base_cfg, base_pfx = inline_client_pair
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
    tokens = ident_tokens(text)
    return any(cand in tokens for cand in candidates)


def _resolve_static_str(node: Node | None, file_ctx: OutboundFileCtx, site: CallSite) -> str:
    if node is None:
        return ""
    lookup = ChainMap(site.scope.var_strings, dict(file_ctx.consts))
    return eval_string_expr(node, file_ctx.src, lookup) or ""


def _handle_messaging_call(
    root_text: str,
    last_attr: str,
    last_pos: list[Node],
    last_kw: dict[str, Node],
    file_ctx: OutboundFileCtx,
    site: CallSite,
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
        key_node = (
            last_pos[0]
            if last_pos
            else (last_kw.get("name") or last_kw.get("key") or last_kw.get("channel"))
        )
        key = _resolve_static_str(key_node, file_ctx, site)
        file_ctx.add_call(
            site, "redis", last_attr.upper(), site.bindings.redis_vars.get(root_text, ""), key
        )
    elif (
        file_ctx.imap.has_any_package(KAFKA_PACKAGES)
        and last_attr in ("send", "produce", "send_and_wait")
        and (
            root_text in site.bindings.kafka_vars
            or _has_ident_token(root_text, ("kafka", "producer"))
        )
    ):
        topic_node = last_pos[0] if last_pos else last_kw.get("topic")
        topic = _resolve_static_str(topic_node, file_ctx, site)
        file_ctx.add_call(
            site, "kafka", "PRODUCE", site.bindings.kafka_vars.get(root_text, ""), topic
        )
    elif file_ctx.imap.has_any_package(AMQP_PACKAGES) and (
        last_attr == "basic_publish"
        or (
            last_attr == "publish"
            and file_ctx.imap.has_package("aio_pika")
            and (
                root_text in site.bindings.amqp_vars
                or root_text.split(".", 1)[0] in site.bindings.amqp_vars
                or _has_ident_token(
                    root_text,
                    ("amqp", "pika", "exchange", "channel", "broker", "rabbit", "rabbitmq"),
                )
            )
        )
    ):
        routing_key = (
            _resolve_static_str(last_kw["routing_key"], file_ctx, site)
            if "routing_key" in last_kw
            else (_resolve_static_str(last_pos[1], file_ctx, site) if len(last_pos) >= 2 else "")
        )
        root_head = root_text.split(".", 1)[0]
        amqp_base = site.bindings.amqp_vars.get(root_text) or site.bindings.amqp_vars.get(
            root_head, ""
        )
        file_ctx.add_call(site, "amqp", "PUBLISH", amqp_base, routing_key)


def _collect_local_http_symbols(rel_path: str, imap: ImportMap, index: RepoIndex) -> set[str]:
    syms = set(index.outbound.http_client_symbols_by_file.get(rel_path, ()))
    for local_name in imap.symbols:
        target = index.resolve_symbol_target(
            rel_path,
            local_name,
            imap,
            predicate=lambda f, s: s in index.outbound.http_client_symbols_by_file.get(f, ()),
        )
        if target is not None:
            syms.add(local_name)
    return syms


def _handle_grpc_chain_call(
    root: Node,
    root_text: str,
    steps: list[CallStep],
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> bool:
    if len(steps) > 2 or (len(steps) == 2 and steps[1][0] not in ("with_call", "future")):
        return False
    grpc_stub = site.bindings.grpc_stubs.get(root_text)
    grpc_method = steps[0][0]
    if grpc_stub is None and root_text.startswith("self.") and site.cls_name:
        grpc_stub = file_ctx.index.resolve_class_member(
            file_ctx.rel_path,
            site.cls_name,
            root_text.split(".", 1)[1],
            file_ctx.index.outbound.class_grpc_stubs_by_file,
        )
    if (
        grpc_stub is None
        and len(steps) == 1
        and steps[0][0] in ("with_call", "future")
        and "." in root_text
    ):
        stub_obj, grpc_method = root_text.rsplit(".", 1)
        grpc_stub = site.bindings.grpc_stubs.get(stub_obj)
        if grpc_stub is None and stub_obj.startswith("self.") and site.cls_name:
            grpc_stub = file_ctx.index.resolve_class_member(
                file_ctx.rel_path,
                site.cls_name,
                stub_obj.split(".", 1)[1],
                file_ctx.index.outbound.class_grpc_stubs_by_file,
            )
    if grpc_stub is None:
        stub_call = root if root.type == "call" else None
        if (
            stub_call is None
            and len(steps) == 1
            and steps[0][0] in ("with_call", "future")
            and root.type == "attribute"
        ):
            inner = root.child_by_field_name("object")
            if inner is not None and inner.type == "call":
                stub_call = inner
                attr_n = root.child_by_field_name("attribute")
                if attr_n is not None:
                    grpc_method = node_text(attr_n, file_ctx.src) or grpc_method
        if stub_call is not None:
            svc = extract_grpc_stub_service(callee_text(stub_call, file_ctx.src), file_ctx.imap)
            if svc is not None:
                stub_pos, _ = call_args(stub_call)
                base_addr = ""
                if stub_pos:
                    ch_arg = stub_pos[0]
                    if ch_arg.type == "call":
                        merged_cfg = {
                            **file_ctx.config_objects,
                            **site.bindings.local_config_objects,
                        }
                        base_addr = _extract_grpc_channel_base(ch_arg, file_ctx, merged_cfg)
                    elif ch_arg.type == "identifier":
                        ch_var = node_text(ch_arg, file_ctx.src)
                        base_addr = site.bindings.grpc_channels.get(
                            ch_var, ch_var if ch_var in file_ctx.config_names else ""
                        )
                grpc_stub = (svc, base_addr)
    if grpc_stub is None:
        return False
    svc, base_addr = grpc_stub
    file_ctx.add_call(site, "grpc", "CALL", base_addr, f"{svc}/{grpc_method}")
    return True


def _dispatch_chain_call(
    node: Node,
    file_ctx: OutboundFileCtx,
    site: CallSite,
) -> None:
    root, steps = unwind_call_chain(node, file_ctx.src)
    if not steps:
        _handle_standalone_call(node, file_ctx, site)
        return

    root_text = node_text(root, file_ctx.src)
    last_attr, _, last_pos, last_kw = steps[-1]

    # Precedence: gRPC -> SDK -> class HTTP wrapper -> HTTP -> urllib -> messaging.
    if _handle_grpc_chain_call(root, root_text, steps, file_ctx, site):
        return

    if try_sdk_var_call(root_text, steps, last_attr, file_ctx, site):
        return
    if try_module_sdk_call(root_text, steps, last_attr, file_ctx, site):
        return
    if _handle_class_http_wrapper(root, root_text, steps, file_ctx, site):
        return
    if _handle_http_client_call(root, root_text, steps, file_ctx, site):
        return
    if (
        len(steps) == 1
        and steps[0][0] == "urlopen"
        and file_ctx.imap.has_package("urllib")
        and resolve_imported_module(root_text, file_ctx.imap) == "urllib.request"
    ):
        pos_args, kw_args = steps[0][2], steps[0][3]
        _handle_urlopen_call(pos_args, kw_args, file_ctx, site)
        return
    _handle_messaging_call(root_text, last_attr, last_pos, last_kw, file_ctx, site)


def extract_outbound_calls(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    local_config_names: set[str],
    scopes: ScopeCache | None = None,
) -> tuple[list[OutboundCall], list[UnresolvedItem]]:
    calls: list[OutboundCall] = []
    unresolved: list[UnresolvedItem] = []

    specs = get_sdk_specs("python")
    active_specs = active_sdk_specs(specs, imap)
    sdk_url_consts = active_url_constants(imap)

    config_names, config_objects = index.resolve_config_scope(rel_path, imap, local_config_names)
    if imap.has_package("django.conf"):
        config_objects["django.conf.settings"] = set(index.config.django_settings_vars)
    consts = index.resolve_consts_for_file(rel_path, imap)
    local_http_symbols = _collect_local_http_symbols(rel_path, imap, index)

    file_ctx = OutboundFileCtx(
        rel_path=rel_path,
        src=src,
        imap=imap,
        index=index,
        specs=specs,
        active_specs=active_specs,
        consts=consts,
        config_names=config_names,
        config_objects=config_objects,
        local_http_symbols=local_http_symbols,
        sdk_url_consts=sdk_url_consts,
        calls=calls,
        unresolved=unresolved,
    )
    mod_bindings = bind_scope_vars(tree.root_node, "<module>", file_ctx)
    if scopes is None:
        scopes = ScopeCache(tree, src, consts)
    bindings_cache: dict[tuple[str, int], ScopeBindings] = {
        (tree.root_node.type, tree.root_node.start_byte): mod_bindings
    }

    def get_ctx(node: Node, fn_name: str) -> tuple[FunctionScope, ScopeBindings]:
        fn_scope = scopes.get(node)
        scope_node = enclosing_scope_node(node) or tree.root_node
        scope_id = (scope_node.type, scope_node.start_byte)
        if scope_id not in bindings_cache:
            local_bindings = bind_scope_vars(scope_node, fn_name, file_ctx)
            bindings_cache[scope_id] = mod_bindings.merge(local_bindings)
        return fn_scope, bindings_cache[scope_id]

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        cls_name = enclosing_class_name(node, src)
        scope, bindings = get_ctx(node, fn.split(".")[-1])
        site = CallSite(line=line, fn=fn, cls_name=cls_name, scope=scope, bindings=bindings)
        _dispatch_chain_call(node, file_ctx, site)

    return calls, unresolved
