"""Scope-level client bindings (HTTP, gRPC, Redis, Kafka, AMQP, SDKs)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    clean_type_annotation,
    node_text,
    strip_quotes,
)
from codefacts.languages.python.client_specs import is_http_client_ctor
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.wrappers import (
    resolve_chained_sdk_factory,
    resolve_direct_sdk_factory,
)
from codefacts.languages.python.outbound.url_resolver import resolve_url_candidates
from codefacts.registry import SdkSpec


@dataclass(frozen=True)
class ScopeBindingContext:
    rel_path: str
    fn_name: str
    src: bytes
    imap: ImportMap
    index: RepoIndex
    specs: dict[str, SdkSpec]
    config_names: set[str]
    config_objects: dict[str, set[str]]
    consts: Mapping[str, str]
    sdk_url_consts: dict[str, str]


@dataclass
class ScopeBindings:
    sdk_vars: dict[str, tuple[str, str]] = field(default_factory=dict)
    grpc_stubs: dict[str, tuple[str, str]] = field(default_factory=dict)
    local_http_clients: dict[str, tuple[str, str]] = field(default_factory=dict)
    redis_vars: dict[str, str] = field(default_factory=dict)
    kafka_vars: dict[str, str] = field(default_factory=dict)
    amqp_vars: dict[str, str] = field(default_factory=dict)
    local_config_objects: dict[str, set[str]] = field(default_factory=dict)


_GRPC_CHANNEL_CTORS = (
    "grpc.insecure_channel",
    "grpc.secure_channel",
    "grpc.aio.insecure_channel",
    "grpc.aio.secure_channel",
)


def _extract_grpc_channel_base(call_node: Node, src: bytes, config_names: set[str]) -> str:
    callee_name = node_text(call_node.child_by_field_name("function"), src)
    if callee_name not in _GRPC_CHANNEL_CTORS:
        return ""
    pos_args, _ = call_args(call_node)
    if pos_args and pos_args[0].type == "identifier":
        arg0_text = node_text(pos_args[0], src)
        if arg0_text in config_names:
            return arg0_text
    return ""


def _extract_config_base_from_node(
    node: Node | None,
    src: bytes,
    config_names: set[str],
    config_objects: Mapping[str, set[str]],
    consts: Mapping[str, str],
    sdk_url_consts: dict[str, str],
) -> str:
    if node is None:
        return ""
    if node.type == "identifier":
        ident = node_text(node, src)
        return ident if ident in config_names else ""
    candidates = resolve_url_candidates(
        node,
        src,
        FunctionScope(),
        consts,
        config_names,
        sdk_url_consts,
        config_objects=config_objects,
    )
    return candidates[0][0] if candidates and candidates[0][0] else ""


def _walk_scope_nodes(scope_node: Node) -> list[Node]:
    """Walk scope_node without descending into nested function_definition or class_definition."""
    out: list[Node] = []
    stack: list[Node] = list(reversed(scope_node.children))
    while stack:
        cur = stack.pop()
        if cur != scope_node and cur.type in ("function_definition", "class_definition"):
            continue
        out.append(cur)
        for ch in reversed(cur.children):
            stack.append(ch)
    return out


def _bind_http_or_grpc_ctor(
    target_name: str,
    call_node: Node,
    callee_name: str,
    bctx: ScopeBindingContext,
    bindings: ScopeBindings,
    grpc_channels: dict[str, str],
) -> bool:
    if is_http_client_ctor(callee_name, bctx.imap):
        _, call_kwargs = call_args(call_node)
        base_node = call_kwargs.get("base_url")
        base_pair = ("", "")
        if base_node is not None:
            base_candidates = resolve_url_candidates(
                base_node,
                bctx.src,
                FunctionScope(),
                bctx.consts,
                bctx.config_names,
                bctx.sdk_url_consts,
                config_objects={**bctx.config_objects, **bindings.local_config_objects},
            )
            if base_candidates:
                base_pair = base_candidates[0]
        bindings.local_http_clients[target_name] = base_pair
        return True
    if callee_name in _GRPC_CHANNEL_CTORS:
        grpc_channels[target_name] = _extract_grpc_channel_base(
            call_node, bctx.src, bctx.config_names
        )
        return True
    return False


def _bind_param_clients(
    scope_node: Node, bctx: ScopeBindingContext, bindings: ScopeBindings
) -> None:
    if scope_node.type != "function_definition":
        return
    params = scope_node.child_by_field_name("parameters")
    if params is None:
        return
    for p in params.named_children:
        pname = ""
        if p.type == "identifier":
            pname = node_text(p, bctx.src)
        elif p.type in ("typed_parameter", "typed_default_parameter"):
            for ch in p.named_children:
                if ch.type == "identifier":
                    pname = node_text(ch, bctx.src)
                    break
            tname = clean_type_annotation(node_text(p.child_by_field_name("type"), bctx.src))
            if pname and tname:
                matched_sdk = False
                for sname, sp in bctx.specs.items():
                    if tname in sp.client_classes:
                        bindings.sdk_vars[pname] = (sname, "")
                        matched_sdk = True
                        break
                if not matched_sdk and is_http_client_ctor(tname, bctx.imap):
                    bindings.local_http_clients[pname] = ("", "")
                cfg_hit = bctx.index.resolve_from_map(
                    bctx.rel_path, tname, bctx.index.config_classes_by_file, bctx.imap
                )
                if cfg_hit is not None:
                    bindings.local_config_objects[pname] = set(cfg_hit[1])
        if pname and (bctx.rel_path, bctx.fn_name, pname) in bctx.index.fn_param_sdks:
            bindings.sdk_vars.setdefault(
                pname, bctx.index.fn_param_sdks[(bctx.rel_path, bctx.fn_name, pname)]
            )


def _bind_sdk_subresource(
    target_name: str,
    obj_text: str,
    res_text: str,
    bctx: ScopeBindingContext,
    bindings: ScopeBindings,
) -> bool:
    if obj_text not in bindings.sdk_vars:
        return False
    sdk_name, svc_hint = bindings.sdk_vars[obj_text]
    cur_spec = bctx.specs.get(sdk_name)
    if cur_spec is not None and (
        cur_spec.chained_resource_style or res_text in cur_spec.subresource_attrs
    ):
        new_hint = f"{svc_hint}.{res_text}" if svc_hint else res_text
        bindings.sdk_vars[target_name] = (sdk_name, new_hint)
        return True
    return False


def _bind_messaging_client(
    target_name: str,
    callee_name: str,
    callee_short: str,
    pos_args: list[Node],
    right_kwargs: dict[str, Node],
    bctx: ScopeBindingContext,
    bindings: ScopeBindings,
    merged_cfg_objs: dict[str, set[str]],
) -> bool:
    if bctx.imap.has_package("redis") and (
        callee_name
        in (
            "redis.Redis",
            "redis.StrictRedis",
            "redis.from_url",
            "Redis.from_url",
            "redis.asyncio.from_url",
            "aioredis.from_url",
        )
        or callee_short in ("Redis", "StrictRedis")
    ):
        base_node = (
            pos_args[0] if pos_args else (right_kwargs.get("url") or right_kwargs.get("host"))
        )
        bindings.redis_vars[target_name] = _extract_config_base_from_node(
            base_node,
            bctx.src,
            bctx.config_names,
            merged_cfg_objs,
            bctx.consts,
            bctx.sdk_url_consts,
        )
        return True

    if (
        bctx.imap.has_package("kafka")
        or bctx.imap.has_package("confluent_kafka")
        or bctx.imap.has_package("aiokafka")
    ) and callee_short in ("KafkaProducer", "AIOKafkaProducer", "Producer"):
        base_node = right_kwargs.get("bootstrap_servers") or (pos_args[0] if pos_args else None)
        bindings.kafka_vars[target_name] = _extract_config_base_from_node(
            base_node,
            bctx.src,
            bctx.config_names,
            merged_cfg_objs,
            bctx.consts,
            bctx.sdk_url_consts,
        )
        return True

    if (bctx.imap.has_package("pika") or bctx.imap.has_package("aio_pika")) and callee_name in (
        "pika.BlockingConnection",
        "pika.SelectConnection",
        "pika.URLParameters",
        "aio_pika.connect",
        "aio_pika.connect_robust",
    ):
        base_node = pos_args[0] if pos_args else right_kwargs.get("url")
        bindings.amqp_vars[target_name] = _extract_config_base_from_node(
            base_node,
            bctx.src,
            bctx.config_names,
            merged_cfg_objs,
            bctx.consts,
            bctx.sdk_url_consts,
        )
        return True

    if callee_name.endswith((".channel", ".default_exchange")):
        conn_obj = callee_name.rsplit(".", 1)[0]
        if conn_obj in bindings.amqp_vars:
            bindings.amqp_vars[target_name] = bindings.amqp_vars[conn_obj]
            return True
    return False


def _bind_sdk_client(
    target_name: str,
    right: Node,
    callee_name: str,
    callee_short: str,
    pos_args: list[Node],
    bctx: ScopeBindingContext,
    bindings: ScopeBindings,
) -> None:
    direct_factory = resolve_direct_sdk_factory(
        right, bctx.rel_path, bctx.imap, bctx.src, bctx.index
    )
    if direct_factory is not None:
        bindings.sdk_vars[target_name] = direct_factory
        return

    for sdk_name, sdk_spec in bctx.specs.items():
        if not any(bctx.imap.has_package(imp) for imp in sdk_spec.imports):
            continue
        if (
            callee_short in sdk_spec.client_classes
            or callee_name in sdk_spec.factory_funcs
            or callee_short in sdk_spec.factory_funcs
        ):
            svc_idx = sdk_spec.service_arg_idx
            svc_hint = (
                strip_quotes(node_text(pos_args[svc_idx], bctx.src))
                if svc_idx is not None
                and svc_idx < len(pos_args)
                and pos_args[svc_idx].type == "string"
                else ""
            )
            bindings.sdk_vars[target_name] = (sdk_name, svc_hint)
            break
        if sdk_spec.class_suffixes and any(
            callee_short.endswith(suf) for suf in sdk_spec.class_suffixes
        ):
            bindings.sdk_vars[target_name] = (sdk_name, callee_short)
            break

    fn_call = right.child_by_field_name("function")
    if fn_call is not None and fn_call.type == "attribute":
        chained_factory = resolve_chained_sdk_factory(
            right, bctx.rel_path, bctx.imap, bctx.src, bctx.index
        )
        if chained_factory is not None:
            bindings.sdk_vars[target_name] = chained_factory
            return
        _bind_sdk_subresource(
            target_name,
            node_text(fn_call.child_by_field_name("object"), bctx.src),
            node_text(fn_call.child_by_field_name("attribute"), bctx.src),
            bctx,
            bindings,
        )


def _bind_assignment_client(
    node: Node,
    bctx: ScopeBindingContext,
    bindings: ScopeBindings,
    grpc_channels: dict[str, str],
) -> None:
    left = node.child_by_field_name("left")
    right = node.child_by_field_name("right")
    if left is None or right is None:
        return
    if left.type == "pattern_list" and left.named_children:
        target_name = node_text(left.named_children[0], bctx.src)
    else:
        target_name = node_text(left, bctx.src)

    if right.type == "attribute":
        _bind_sdk_subresource(
            target_name,
            node_text(right.child_by_field_name("object"), bctx.src),
            node_text(right.child_by_field_name("attribute"), bctx.src),
            bctx,
            bindings,
        )
        return
    if right.type != "call":
        return

    callee_name = node_text(right.child_by_field_name("function"), bctx.src)
    callee_short = callee_name.split(".")[-1]
    pos_args, right_kwargs = call_args(right)
    merged_cfg_objs = {**bctx.config_objects, **bindings.local_config_objects}

    cfg_cls_hit = bctx.index.resolve_from_map(
        bctx.rel_path, callee_name, bctx.index.config_classes_by_file, bctx.imap
    )
    if cfg_cls_hit is not None:
        bindings.local_config_objects[target_name] = set(cfg_cls_hit[1])

    if _bind_http_or_grpc_ctor(target_name, right, callee_name, bctx, bindings, grpc_channels):
        return

    if callee_short.endswith("Stub") and len(callee_short) > 4:
        svc = callee_short[:-4]
        base_addr = ""
        if pos_args:
            if pos_args[0].type == "call":
                base_addr = _extract_grpc_channel_base(pos_args[0], bctx.src, bctx.config_names)
            elif pos_args[0].type == "identifier":
                ch_var = node_text(pos_args[0], bctx.src)
                base_addr = grpc_channels.get(
                    ch_var, ch_var if ch_var in bctx.config_names else ""
                )
        bindings.grpc_stubs[target_name] = (svc, base_addr)
        return

    if _bind_messaging_client(
        target_name,
        callee_name,
        callee_short,
        pos_args,
        right_kwargs,
        bctx,
        bindings,
        merged_cfg_objs,
    ):
        return

    _bind_sdk_client(target_name, right, callee_name, callee_short, pos_args, bctx, bindings)


def bind_scope_vars(scope_node: Node, bctx: ScopeBindingContext) -> ScopeBindings:
    """Bind SDK, gRPC, HTTP, Redis, Kafka, and AMQP client variables in scope_node."""
    bindings = ScopeBindings()
    grpc_channels: dict[str, str] = {}
    _bind_param_clients(scope_node, bctx, bindings)

    for node in _walk_scope_nodes(scope_node):
        if node.type == "as_pattern" and node.named_children:
            alias_node = node.child_by_field_name("alias")
            expr_node = node.named_children[0]
            if alias_node is not None and expr_node.type == "call":
                target_node = (
                    alias_node.named_children[0] if alias_node.named_children else alias_node
                )
                if target_node.type == "identifier":
                    callee_name = node_text(expr_node.child_by_field_name("function"), bctx.src)
                    _bind_http_or_grpc_ctor(
                        node_text(target_node, bctx.src),
                        expr_node,
                        callee_name,
                        bctx,
                        bindings,
                        grpc_channels,
                    )
        elif node.type == "assignment":
            _bind_assignment_client(node, bctx, bindings, grpc_channels)

    return bindings
