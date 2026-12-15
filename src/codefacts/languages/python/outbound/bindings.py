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
    unwind_call_chain,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.outbound.url_resolver import resolve_url_candidates
from codefacts.registry import SdkSpec


@dataclass
class ScopeBindings:
    sdk_vars: dict[str, tuple[str, str]] = field(
        default_factory=lambda: dict[str, tuple[str, str]]()
    )
    grpc_stubs: dict[str, tuple[str, str]] = field(
        default_factory=lambda: dict[str, tuple[str, str]]()
    )
    local_http_clients: dict[str, tuple[str, str]] = field(
        default_factory=lambda: dict[str, tuple[str, str]]()
    )
    redis_vars: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    kafka_vars: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    amqp_vars: dict[str, str] = field(default_factory=lambda: dict[str, str]())


def is_http_client_ctor(callee_name: str, imap: ImportMap) -> bool:
    """Return True if callee_name is an HTTP client constructor (not SQLAlchemy Session)."""
    if callee_name in (
        "requests.Session",
        "requests_hardened.Manager",
        "httpx.Client",
        "httpx.AsyncClient",
        "aiohttp.ClientSession",
        "urllib3.PoolManager",
    ):
        return True
    if callee_name == "Session":
        # Avoid colliding with sqlalchemy.orm.Session when bare `Session` is imported.
        return imap.has_package("requests") and not imap.symbols.get("Session", ("", ""))[
            0
        ].startswith("sqlalchemy")
    if callee_name in ("Client", "AsyncClient"):
        return imap.has_package("httpx") and imap.symbols.get(callee_name, ("", ""))[0] in (
            "",
            "httpx",
        )
    if callee_name == "ClientSession":
        return imap.has_package("aiohttp")
    if callee_name == "PoolManager":
        return imap.has_package("urllib3")
    return False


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
    consts: Mapping[str, str],
    sdk_url_consts: dict[str, str],
) -> str:
    if node is None:
        return ""
    if node.type == "identifier":
        ident = node_text(node, src)
        return ident if ident in config_names else ""
    candidates = resolve_url_candidates(
        node, src, FunctionScope(), consts, config_names, sdk_url_consts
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


def bind_scope_vars(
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
) -> ScopeBindings:
    """Bind SDK, gRPC, HTTP, Redis, Kafka, and AMQP client variables in scope_node."""
    sdk_vars: dict[str, tuple[str, str]] = {}
    grpc_channels: dict[str, str] = {}
    grpc_stubs: dict[str, tuple[str, str]] = {}
    local_http_clients: dict[str, tuple[str, str]] = {}
    redis_vars: dict[str, str] = {}
    kafka_vars: dict[str, str] = {}
    amqp_vars: dict[str, str] = {}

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
                    tname = clean_type_annotation(node_text(p.child_by_field_name("type"), src))
                    if pname and tname:
                        matched_sdk = False
                        for sname, sp in specs.items():
                            if tname in sp.client_classes:
                                sdk_vars[pname] = (sname, "")
                                matched_sdk = True
                                break
                        if not matched_sdk and tname in (
                            "Session",
                            "Client",
                            "AsyncClient",
                            "ClientSession",
                            "PoolManager",
                            "Manager",
                        ):
                            if (
                                (tname == "Session" and imap.has_package("requests"))
                                or (
                                    tname in ("Client", "AsyncClient") and imap.has_package("httpx")
                                )
                                or (tname == "ClientSession" and imap.has_package("aiohttp"))
                                or (tname == "PoolManager" and imap.has_package("urllib3"))
                                or (tname == "Manager" and imap.has_package("requests_hardened"))
                            ):
                                local_http_clients[pname] = ("", "")
                if pname and (rel_path, fn_name, pname) in index.fn_param_sdks:
                    sdk_vars.setdefault(pname, index.fn_param_sdks[(rel_path, fn_name, pname)])

    for node in _walk_scope_nodes(scope_node):
        if node.type == "as_pattern" and node.named_children:
            alias_node = node.child_by_field_name("alias")
            expr_node = node.named_children[0]
            if alias_node is not None and expr_node.type == "call":
                target_node = (
                    alias_node.named_children[0] if alias_node.named_children else alias_node
                )
                if target_node.type == "identifier":
                    target_name = node_text(target_node, src)
                    callee_name = node_text(expr_node.child_by_field_name("function"), src)
                    if is_http_client_ctor(callee_name, imap):
                        _, call_kwargs = call_args(expr_node)
                        base_node = call_kwargs.get("base_url")
                        base_pair = ("", "")
                        if base_node is not None:
                            base_candidates = resolve_url_candidates(
                                base_node,
                                src,
                                FunctionScope(),
                                consts,
                                config_names,
                                sdk_url_consts,
                            )
                            if base_candidates:
                                base_pair = base_candidates[0]
                        local_http_clients[target_name] = base_pair
                    elif callee_name in _GRPC_CHANNEL_CTORS:
                        grpc_channels[target_name] = _extract_grpc_channel_base(
                            expr_node, src, config_names
                        )
            continue
        if node.type != "assignment":
            continue
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is None or right is None or right.type != "call":
            continue
        if left.type == "pattern_list" and left.named_children:
            target_name = node_text(left.named_children[0], src)
        else:
            target_name = node_text(left, src)

        callee_name = node_text(right.child_by_field_name("function"), src)
        callee_short = callee_name.split(".")[-1]
        pos_args, right_kwargs = call_args(right)

        if is_http_client_ctor(callee_name, imap):
            base_node = right_kwargs.get("base_url")
            base_pair = ("", "")
            if base_node is not None:
                base_candidates = resolve_url_candidates(
                    base_node, src, FunctionScope(), consts, config_names, sdk_url_consts
                )
                if base_candidates:
                    base_pair = base_candidates[0]
            local_http_clients[target_name] = base_pair
            continue

        if callee_name in _GRPC_CHANNEL_CTORS and pos_args:
            grpc_channels[target_name] = _extract_grpc_channel_base(right, src, config_names)
            continue

        if callee_short.endswith("Stub") and len(callee_short) > 4:
            svc = callee_short[:-4]
            base_addr = ""
            if pos_args:
                if pos_args[0].type == "call":
                    base_addr = _extract_grpc_channel_base(pos_args[0], src, config_names)
                elif pos_args[0].type == "identifier":
                    ch_var = node_text(pos_args[0], src)
                    base_addr = grpc_channels.get(ch_var, ch_var if ch_var in config_names else "")
            grpc_stubs[target_name] = (svc, base_addr)
            continue

        if imap.has_package("redis") and (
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
            redis_vars[target_name] = _extract_config_base_from_node(
                base_node, src, config_names, consts, sdk_url_consts
            )
            continue

        if (
            imap.has_package("kafka")
            or imap.has_package("confluent_kafka")
            or imap.has_package("aiokafka")
        ) and callee_short in ("KafkaProducer", "AIOKafkaProducer", "Producer"):
            base_node = right_kwargs.get("bootstrap_servers") or (pos_args[0] if pos_args else None)
            kafka_vars[target_name] = _extract_config_base_from_node(
                base_node, src, config_names, consts, sdk_url_consts
            )
            continue

        if (imap.has_package("pika") or imap.has_package("aio_pika")) and callee_name in (
            "pika.BlockingConnection",
            "pika.SelectConnection",
            "pika.URLParameters",
            "aio_pika.connect",
            "aio_pika.connect_robust",
        ):
            base_node = pos_args[0] if pos_args else right_kwargs.get("url")
            amqp_vars[target_name] = _extract_config_base_from_node(
                base_node, src, config_names, consts, sdk_url_consts
            )
            continue

        if callee_name.endswith((".channel", ".default_exchange")):
            conn_obj = callee_name.rsplit(".", 1)[0]
            if conn_obj in amqp_vars:
                amqp_vars[target_name] = amqp_vars[conn_obj]
                continue

        if callee_short in index.sdk_factories:
            factory_spec = index.sdk_factories[callee_short]
            hint = factory_spec.service_hint
            if (
                not hint
                and factory_spec.service_param_idx is not None
                and factory_spec.service_param_idx < len(pos_args)
                and pos_args[factory_spec.service_param_idx].type == "string"
            ):
                hint = strip_quotes(node_text(pos_args[factory_spec.service_param_idx], src))
            sdk_vars[target_name] = (factory_spec.sdk_name, hint)
            continue

        for sdk_name, sdk_spec in specs.items():
            if not any(imap.has_package(imp) for imp in sdk_spec.imports):
                continue
            if (
                callee_short in sdk_spec.client_classes
                or callee_name in sdk_spec.factory_funcs
                or callee_short in sdk_spec.factory_funcs
            ):
                svc_hint = (
                    strip_quotes(node_text(pos_args[0], src))
                    if pos_args and sdk_name in ("boto3", "googleapiclient")
                    else ""
                )
                sdk_vars[target_name] = (sdk_name, svc_hint)
                break
            if sdk_spec.class_suffixes and any(
                callee_short.endswith(suf) for suf in sdk_spec.class_suffixes
            ):
                sdk_vars[target_name] = (sdk_name, callee_short)
                break

        fn_call = right.child_by_field_name("function")
        if fn_call is not None and fn_call.type == "attribute":
            root_expr, root_steps = unwind_call_chain(right, src)
            if root_expr.type == "call":
                root_fn_name = node_text(root_expr.child_by_field_name("function"), src).split(".")[
                    -1
                ]
                if root_fn_name in index.sdk_factories:
                    factory_spec = index.sdk_factories[root_fn_name]
                    root_pos_args, _ = call_args(root_expr)
                    hint = factory_spec.service_hint
                    if (
                        not hint
                        and factory_spec.service_param_idx is not None
                        and factory_spec.service_param_idx < len(root_pos_args)
                        and root_pos_args[factory_spec.service_param_idx].type == "string"
                    ):
                        hint = strip_quotes(
                            node_text(root_pos_args[factory_spec.service_param_idx], src)
                        )
                    step_str = ".".join(s[0] for s in root_steps)
                    sdk_vars[target_name] = (
                        factory_spec.sdk_name,
                        f"{hint}.{step_str}" if hint else step_str,
                    )
                    continue
            obj_text = node_text(fn_call.child_by_field_name("object"), src)
            res_text = node_text(fn_call.child_by_field_name("attribute"), src)
            if obj_text in sdk_vars:
                sdk_name, svc_hint = sdk_vars[obj_text]
                cur_spec = specs.get(sdk_name)
                if (cur_spec is not None and cur_spec.chained_resource_style) or (
                    sdk_name == "jira" and res_text == "issue"
                ):
                    new_hint = f"{svc_hint}.{res_text}" if svc_hint else res_text
                    sdk_vars[target_name] = (sdk_name, new_hint)

    return ScopeBindings(
        sdk_vars=sdk_vars,
        grpc_stubs=grpc_stubs,
        local_http_clients=local_http_clients,
        redis_vars=redis_vars,
        kafka_vars=kafka_vars,
        amqp_vars=amqp_vars,
    )
