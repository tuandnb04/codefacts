"""Scope-level client binding resolution for HTTP, gRPC, messaging, and SDKs."""

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    alias_target_name,
    call_args,
    callee_text,
    iter_dict_literal_entries,
    iter_params,
    unwrap_await,
    walk_scope,
)
from codefacts.languages.python.client_specs import (
    match_sdk_client_type,
    match_sdk_ctor,
    resolve_sdk_ctor_pair,
    sdk_is_subresource,
)
from codefacts.languages.python.constants import AMQP_PACKAGES, KAFKA_PACKAGES, REDIS_PACKAGES
from codefacts.languages.python.indexing.wrappers import (
    resolve_chained_sdk_factory,
    resolve_direct_sdk_factory,
)
from codefacts.languages.python.outbound.context import OutboundFileCtx, ScopeBindings
from codefacts.languages.python.outbound.url_resolver import resolve_url_candidates
from codefacts.languages.python.patterns import (
    extract_grpc_stub_base,
    extract_grpc_stub_service,
    extract_http_client_base_node,
    is_grpc_channel_ctor,
    is_http_client_ctor,
    resolve_imported_module,
)
from codefacts.ts_utils import (
    field_text,
    node_text,
)

_MAX_AMQP_CHAIN_DEPTH = 4


_REDIS_FULL_CTORS = frozenset(
    {
        "redis.Redis",
        "redis.StrictRedis",
        "redis.from_url",
        "Redis.from_url",
        "redis.Redis.from_url",
        "redis.StrictRedis.from_url",
        "redis.asyncio.from_url",
        "redis.asyncio.Redis",
        "redis.asyncio.StrictRedis",
        "redis.asyncio.Redis.from_url",
        "redis.asyncio.StrictRedis.from_url",
        "aioredis.from_url",
    }
)
_REDIS_SHORT_CTORS = frozenset({"Redis", "StrictRedis"})
_KAFKA_SHORT_CTORS = frozenset({"KafkaProducer", "AIOKafkaProducer", "Producer"})
_AMQP_FULL_CTORS = frozenset(
    {
        "pika.BlockingConnection",
        "pika.SelectConnection",
        "pika.URLParameters",
        "aio_pika.connect",
        "aio_pika.connect_robust",
    }
)


def _matches_ctor(
    callee_name: str,
    resolved_callee: str,
    callee_short: str,
    resolved_short: str,
    full_ctors: frozenset[str],
    short_ctors: frozenset[str] = frozenset(),
) -> bool:
    return (
        callee_name in full_ctors
        or resolved_callee in full_ctors
        or callee_short in short_ctors
        or resolved_short in short_ctors
    )


def _extract_grpc_channel_base(
    call_node: Node,
    file_ctx: OutboundFileCtx,
    config_objects: Mapping[str, set[str]],
) -> str:
    callee_name = callee_text(call_node, file_ctx.src)
    if not is_grpc_channel_ctor(callee_name, file_ctx.imap):
        return ""
    pos_args, kw_args = call_args(call_node)
    arg_node = pos_args[0] if pos_args else kw_args.get("target")
    return _extract_config_base_from_node(arg_node, file_ctx, config_objects)


def _extract_config_base_from_node(
    node: Node | None,
    file_ctx: OutboundFileCtx,
    config_objects: Mapping[str, set[str]],
) -> str:
    if node is None:
        return ""
    if node.type == "identifier":
        ident = node_text(node, file_ctx.src)
        return ident if ident in file_ctx.config_names else ""
    if node.type == "dictionary":
        for k, v in iter_dict_literal_entries(node, file_ctx.src):
            if k in ("bootstrap.servers", "metadata.broker.list", "url", "host"):
                cand = _extract_config_base_from_node(v, file_ctx, config_objects)
                if cand:
                    return cand
        return ""
    if node.type == "call":
        callee_name = callee_text(node, file_ctx.src)
        resolved = resolve_imported_module(callee_name, file_ctx.imap)
        short = callee_name.split(".")[-1]
        if resolved in ("pika.URLParameters", "pika.ConnectionParameters") or (
            short in ("URLParameters", "ConnectionParameters") and file_ctx.imap.has_package("pika")
        ):
            pos_args, kw_args = call_args(node)
            inner = pos_args[0] if pos_args else (kw_args.get("url") or kw_args.get("host"))
            return _extract_config_base_from_node(inner, file_ctx, config_objects)
    candidates = resolve_url_candidates(node, file_ctx, config_objects=config_objects)
    return candidates[0][0] if candidates and candidates[0][0] else ""


def _bind_http_or_grpc_ctor(
    target_name: str,
    call_node: Node,
    callee_name: str,
    file_ctx: OutboundFileCtx,
    bindings: ScopeBindings,
    grpc_channels: dict[str, str],
) -> bool:
    if is_http_client_ctor(callee_name, file_ctx.imap):
        call_pos, call_kwargs = call_args(call_node)
        base_node = extract_http_client_base_node(callee_name.split(".")[-1], call_pos, call_kwargs)
        base_pair = ("", "")
        if base_node is not None:
            merged_cfg = {**file_ctx.config_objects, **bindings.local_config_objects}
            base_candidates = resolve_url_candidates(base_node, file_ctx, config_objects=merged_cfg)
            if base_candidates:
                base_pair = base_candidates[0]
        bindings.local_http_clients[target_name] = base_pair
        return True
    if is_grpc_channel_ctor(callee_name, file_ctx.imap):
        merged_cfg = {**file_ctx.config_objects, **bindings.local_config_objects}
        grpc_channels[target_name] = _extract_grpc_channel_base(call_node, file_ctx, merged_cfg)
        return True
    return False


def _bind_param_clients(
    scope_node: Node, fn_name: str, file_ctx: OutboundFileCtx, bindings: ScopeBindings
) -> None:
    if scope_node.type != "function_definition":
        return
    for param_name, type_name in iter_params(scope_node, file_ctx.src):
        if type_name:
            matched_sdk_name = match_sdk_ctor(type_name, file_ctx.active_specs, file_ctx.imap)
            if matched_sdk_name is not None:
                bindings.sdk_vars[param_name] = (matched_sdk_name, "")
                matched_sdk = True
            else:
                sdk_name = match_sdk_client_type(type_name, file_ctx.specs, file_ctx.imap)
                matched_sdk = sdk_name is not None
                if sdk_name is not None:
                    bindings.sdk_vars[param_name] = (sdk_name, "")
            if not matched_sdk and is_http_client_ctor(type_name, file_ctx.imap):
                bindings.local_http_clients[param_name] = ("", "")
            cfg_hit = file_ctx.index.resolve_from_map(
                file_ctx.rel_path, type_name, file_ctx.index.config.classes_by_file, file_ctx.imap
            )
            if cfg_hit is not None:
                bindings.local_config_objects[param_name] = set(cfg_hit[1])
        if (file_ctx.rel_path, fn_name, param_name) in file_ctx.index.outbound.fn_param_sdks:
            bindings.sdk_vars.setdefault(
                param_name,
                file_ctx.index.outbound.fn_param_sdks[(file_ctx.rel_path, fn_name, param_name)],
            )


def _bind_sdk_subresource(
    target_name: str,
    obj_text: str,
    res_text: str,
    file_ctx: OutboundFileCtx,
    bindings: ScopeBindings,
) -> bool:
    if obj_text not in bindings.sdk_vars:
        return False
    sdk_name, svc_hint = bindings.sdk_vars[obj_text]
    cur_spec = file_ctx.specs.get(sdk_name)
    if cur_spec is not None and (
        cur_spec.chained_resource_style or sdk_is_subresource(cur_spec, res_text)
    ):
        new_hint = f"{svc_hint}.{res_text}" if svc_hint else res_text
        bindings.sdk_vars[target_name] = (sdk_name, new_hint)
        return True
    return False


def _resolve_amqp_expr_base(
    expr_node: Node | None,
    file_ctx: OutboundFileCtx,
    bindings: ScopeBindings,
    merged_cfg_objs: dict[str, set[str]],
    depth: int = 0,
) -> str | None:
    if expr_node is None or depth > _MAX_AMQP_CHAIN_DEPTH:
        return None
    cur = unwrap_await(expr_node)
    if cur is None:
        return None
    if cur.type == "identifier":
        ident = node_text(cur, file_ctx.src)
        return bindings.amqp_vars.get(ident)
    if cur.type == "attribute":
        attr = field_text(cur, "attribute", file_ctx.src)
        if attr in ("channel", "default_exchange"):
            return _resolve_amqp_expr_base(
                cur.child_by_field_name("object"), file_ctx, bindings, merged_cfg_objs, depth + 1
            )
        return None
    if cur.type != "call":
        return None
    callee_name = callee_text(cur, file_ctx.src)
    callee_short = callee_name.split(".")[-1]
    resolved_callee = resolve_imported_module(callee_name, file_ctx.imap)
    resolved_short = resolved_callee.split(".")[-1]
    if file_ctx.imap.has_any_package(AMQP_PACKAGES) and _matches_ctor(
        callee_name, resolved_callee, callee_short, resolved_short, _AMQP_FULL_CTORS
    ):
        pos_args, kw_args = call_args(cur)
        base_node = pos_args[0] if pos_args else kw_args.get("url")
        return _extract_config_base_from_node(base_node, file_ctx, merged_cfg_objs)
    fn_node = cur.child_by_field_name("function")
    if fn_node is not None and fn_node.type == "attribute":
        attr = field_text(fn_node, "attribute", file_ctx.src)
        if attr in ("channel", "default_exchange"):
            return _resolve_amqp_expr_base(
                fn_node.child_by_field_name("object"),
                file_ctx,
                bindings,
                merged_cfg_objs,
                depth + 1,
            )
    return None


def _bind_messaging_client(
    target_name: str,
    call_node: Node,
    file_ctx: OutboundFileCtx,
    bindings: ScopeBindings,
    merged_cfg_objs: dict[str, set[str]],
) -> bool:
    callee_name = callee_text(call_node, file_ctx.src)
    callee_short = callee_name.split(".")[-1]
    pos_args, right_kwargs = call_args(call_node)
    resolved_callee = resolve_imported_module(callee_name, file_ctx.imap)
    resolved_short = resolved_callee.split(".")[-1]
    if file_ctx.imap.has_any_package(REDIS_PACKAGES) and _matches_ctor(
        callee_name,
        resolved_callee,
        callee_short,
        resolved_short,
        _REDIS_FULL_CTORS,
        _REDIS_SHORT_CTORS,
    ):
        base_node = (
            pos_args[0]
            if pos_args
            else (right_kwargs.get("url") or right_kwargs.get("host"))
        )
        bindings.redis_vars[target_name] = _extract_config_base_from_node(
            base_node, file_ctx, merged_cfg_objs
        )
        return True
    if file_ctx.imap.has_any_package(KAFKA_PACKAGES) and _matches_ctor(
        callee_name, resolved_callee, callee_short, resolved_short, frozenset(), _KAFKA_SHORT_CTORS
    ):
        base_node = right_kwargs.get("bootstrap_servers") or (pos_args[0] if pos_args else None)
        bindings.kafka_vars[target_name] = _extract_config_base_from_node(
            base_node, file_ctx, merged_cfg_objs
        )
        return True
    if file_ctx.imap.has_any_package(AMQP_PACKAGES) and _matches_ctor(
        callee_name, resolved_callee, callee_short, resolved_short, _AMQP_FULL_CTORS
    ):
        base_node = pos_args[0] if pos_args else right_kwargs.get("url")
        bindings.amqp_vars[target_name] = _extract_config_base_from_node(
            base_node, file_ctx, merged_cfg_objs
        )
        return True

    if callee_name.endswith((".channel", ".default_exchange")):
        conn_obj = callee_name.rsplit(".", 1)[0]
        if conn_obj in bindings.amqp_vars:
            bindings.amqp_vars[target_name] = bindings.amqp_vars[conn_obj]
            return True
        fn_node = call_node.child_by_field_name("function")
        if fn_node is not None and fn_node.type == "attribute":
            base = _resolve_amqp_expr_base(
                fn_node.child_by_field_name("object"), file_ctx, bindings, merged_cfg_objs
            )
            if base is not None:
                bindings.amqp_vars[target_name] = base
                return True
    return False


def _bind_sdk_client(
    target_name: str,
    right: Node,
    callee_name: str,
    pos_args: list[Node],
    file_ctx: OutboundFileCtx,
    bindings: ScopeBindings,
) -> None:
    direct_factory = resolve_direct_sdk_factory(
        right, file_ctx.rel_path, file_ctx.imap, file_ctx.src, file_ctx.index
    )
    if direct_factory is not None:
        bindings.sdk_vars[target_name] = direct_factory
        return

    sdk_pair = resolve_sdk_ctor_pair(
        callee_name, pos_args, file_ctx.active_specs, file_ctx.src, file_ctx.imap
    )
    if sdk_pair is not None:
        bindings.sdk_vars[target_name] = sdk_pair

    fn_call = right.child_by_field_name("function")
    if fn_call is not None and fn_call.type == "attribute":
        chained_factory = resolve_chained_sdk_factory(
            right, file_ctx.rel_path, file_ctx.imap, file_ctx.src, file_ctx.index
        )
        if chained_factory is not None:
            bindings.sdk_vars[target_name] = chained_factory
            return
        _bind_sdk_subresource(
            target_name,
            field_text(fn_call, "object", file_ctx.src),
            field_text(fn_call, "attribute", file_ctx.src),
            file_ctx,
            bindings,
        )


def _bind_assignment_client(
    node: Node,
    file_ctx: OutboundFileCtx,
    bindings: ScopeBindings,
    grpc_channels: dict[str, str],
) -> None:
    left = node.child_by_field_name("left")
    right = node.child_by_field_name("right")
    if left is None or right is None:
        return
    right = unwrap_await(right)
    if right is None:
        return
    if left.type == "pattern_list" and left.named_children:
        target_name = node_text(left.named_children[0], file_ctx.src)
    else:
        target_name = node_text(left, file_ctx.src)

    if right.type == "attribute":
        obj_text = field_text(right, "object", file_ctx.src)
        attr_text = field_text(right, "attribute", file_ctx.src)
        if attr_text in ("channel", "default_exchange"):
            if obj_text in bindings.amqp_vars:
                bindings.amqp_vars[target_name] = bindings.amqp_vars[obj_text]
                return
            merged_cfg_objs = {**file_ctx.config_objects, **bindings.local_config_objects}
            base = _resolve_amqp_expr_base(
                right.child_by_field_name("object"), file_ctx, bindings, merged_cfg_objs
            )
            if base is not None:
                bindings.amqp_vars[target_name] = base
                return
        _bind_sdk_subresource(
            target_name,
            obj_text,
            attr_text,
            file_ctx,
            bindings,
        )
        return
    if right.type != "call":
        return

    callee_name = callee_text(right, file_ctx.src)
    pos_args, _ = call_args(right)
    merged_cfg_objs = {**file_ctx.config_objects, **bindings.local_config_objects}

    cfg_cls_hit = file_ctx.index.resolve_from_map(
        file_ctx.rel_path, callee_name, file_ctx.index.config.classes_by_file, file_ctx.imap
    )
    if cfg_cls_hit is not None:
        bindings.local_config_objects[target_name] = set(cfg_cls_hit[1])

    if _bind_http_or_grpc_ctor(target_name, right, callee_name, file_ctx, bindings, grpc_channels):
        return

    svc = extract_grpc_stub_service(callee_name, file_ctx.imap)
    if svc is not None:
        base_addr = extract_grpc_stub_base(
            right,
            file_ctx.src,
            file_ctx.imap,
            grpc_channels,
            file_ctx.config_names,
            lambda ch: _extract_grpc_channel_base(ch, file_ctx, merged_cfg_objs),
        )
        bindings.grpc_stubs[target_name] = (svc, base_addr)
        return

    if _bind_messaging_client(target_name, right, file_ctx, bindings, merged_cfg_objs):
        return

    _bind_sdk_client(target_name, right, callee_name, pos_args, file_ctx, bindings)


def bind_scope_vars(scope_node: Node, fn_name: str, file_ctx: OutboundFileCtx) -> ScopeBindings:
    """Bind outbound client variables and config objects within scope_node."""
    bindings = ScopeBindings()
    _bind_param_clients(scope_node, fn_name, file_ctx, bindings)

    for node in walk_scope(scope_node):
        if node.type == "as_pattern" and node.named_children:
            expr_node = unwrap_await(node.named_children[0])
            target_name = alias_target_name(node.child_by_field_name("alias"), file_ctx.src)
            if target_name and expr_node is not None and expr_node.type == "call":
                callee_name = callee_text(expr_node, file_ctx.src)
                if not _bind_http_or_grpc_ctor(
                    target_name,
                    expr_node,
                    callee_name,
                    file_ctx,
                    bindings,
                    bindings.grpc_channels,
                ):
                    merged_cfg_objs = {**file_ctx.config_objects, **bindings.local_config_objects}
                    _bind_messaging_client(
                        target_name, expr_node, file_ctx, bindings, merged_cfg_objs
                    )
        elif node.type == "assignment":
            _bind_assignment_client(node, file_ctx, bindings, bindings.grpc_channels)

    return bindings
