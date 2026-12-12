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
    sdk_vars: dict[str, tuple[str, str]] = field(default_factory=dict)
    grpc_stubs: dict[str, tuple[str, str]] = field(default_factory=dict)
    local_http_clients: dict[str, tuple[str, str]] = field(default_factory=dict)
    redis_vars: dict[str, str] = field(default_factory=dict)
    kafka_vars: dict[str, str] = field(default_factory=dict)
    amqp_vars: dict[str, str] = field(default_factory=dict)


def is_http_client_ctor(rfn: str, imap: ImportMap) -> bool:
    """Return True if rfn is an HTTP client constructor (guarded against SQLAlchemy Session)."""
    if rfn in (
        "requests.Session",
        "requests_hardened.Manager",
        "httpx.Client",
        "httpx.AsyncClient",
        "aiohttp.ClientSession",
        "urllib3.PoolManager",
    ):
        return True
    if rfn == "Session":
        return imap.has_package("requests") and not imap.symbols.get("Session", ("", ""))[
            0
        ].startswith("sqlalchemy")
    if rfn in ("Client", "AsyncClient"):
        return imap.has_package("httpx") and imap.symbols.get(rfn, ("", ""))[0] in ("", "httpx")
    if rfn == "ClientSession":
        return imap.has_package("aiohttp")
    if rfn == "PoolManager":
        return imap.has_package("urllib3")
    return False


def _extract_grpc_channel_base(call_node: Node, src: bytes, config_names: set[str]) -> str:
    rfn = node_text(call_node.child_by_field_name("function"), src)
    if rfn not in (
        "grpc.insecure_channel",
        "grpc.secure_channel",
        "grpc.aio.insecure_channel",
        "grpc.aio.secure_channel",
    ):
        return ""
    pos, _ = call_args(call_node)
    if pos and pos[0].type == "identifier":
        arg0_t = node_text(pos[0], src)
        if arg0_t in config_names:
            return arg0_t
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
        t = node_text(node, src)
        return t if t in config_names else ""
    cands = resolve_url_candidates(
        node, src, FunctionScope(), consts, config_names, sdk_url_consts
    )
    return cands[0][0] if cands and cands[0][0] else ""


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
                                    tname in ("Client", "AsyncClient")
                                    and imap.has_package("httpx")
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
            alias_n = node.child_by_field_name("alias")
            expr_n = node.named_children[0]
            if alias_n is not None and expr_n.type == "call":
                t_n = alias_n.named_children[0] if alias_n.named_children else alias_n
                if t_n.type == "identifier":
                    lname = node_text(t_n, src)
                    rfn = node_text(expr_n.child_by_field_name("function"), src)
                    if is_http_client_ctor(rfn, imap):
                        _, ckw = call_args(expr_n)
                        b_node = ckw.get("base_url")
                        b_pair = ("", "")
                        if b_node is not None:
                            bcands = resolve_url_candidates(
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
        if left.type == "pattern_list" and left.named_children:
            lname = node_text(left.named_children[0], src)
        else:
            lname = node_text(left, src)

        rfn = node_text(right.child_by_field_name("function"), src)
        rfn_short = rfn.split(".")[-1]
        pos, rkw = call_args(right)

        if is_http_client_ctor(rfn, imap):
            b_node = rkw.get("base_url")
            b_pair = ("", "")
            if b_node is not None:
                bcands = resolve_url_candidates(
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
            grpc_channels[lname] = _extract_grpc_channel_base(right, src, config_names)
            continue

        if rfn_short.endswith("Stub") and len(rfn_short) > 4:
            svc = rfn_short[:-4]
            base_addr = ""
            if pos:
                if pos[0].type == "call":
                    base_addr = _extract_grpc_channel_base(pos[0], src, config_names)
                elif pos[0].type == "identifier":
                    ch_var = node_text(pos[0], src)
                    base_addr = grpc_channels.get(ch_var, ch_var if ch_var in config_names else "")
            grpc_stubs[lname] = (svc, base_addr)
            continue

        if imap.has_package("redis") and (
            rfn
            in (
                "redis.Redis",
                "redis.StrictRedis",
                "redis.from_url",
                "Redis.from_url",
                "redis.asyncio.from_url",
                "aioredis.from_url",
            )
            or rfn_short in ("Redis", "StrictRedis")
        ):
            b_n = pos[0] if pos else (rkw.get("url") or rkw.get("host"))
            redis_vars[lname] = _extract_config_base_from_node(
                b_n, src, config_names, consts, sdk_url_consts
            )
            continue

        if (
            imap.has_package("kafka")
            or imap.has_package("confluent_kafka")
            or imap.has_package("aiokafka")
        ) and rfn_short in ("KafkaProducer", "AIOKafkaProducer", "Producer"):
            b_n = rkw.get("bootstrap_servers") or (pos[0] if pos else None)
            kafka_vars[lname] = _extract_config_base_from_node(
                b_n, src, config_names, consts, sdk_url_consts
            )
            continue

        if (imap.has_package("pika") or imap.has_package("aio_pika")) and rfn in (
            "pika.BlockingConnection",
            "pika.SelectConnection",
            "pika.URLParameters",
            "aio_pika.connect",
            "aio_pika.connect_robust",
        ):
            b_n = pos[0] if pos else rkw.get("url")
            amqp_vars[lname] = _extract_config_base_from_node(
                b_n, src, config_names, consts, sdk_url_consts
            )
            continue

        if rfn.endswith((".channel", ".default_exchange")):
            conn_obj = rfn.rsplit(".", 1)[0]
            if conn_obj in amqp_vars:
                amqp_vars[lname] = amqp_vars[conn_obj]
                continue

        if rfn_short in index.sdk_factories:
            fspec = index.sdk_factories[rfn_short]
            hint = fspec.service_hint
            if (
                not hint
                and fspec.service_param_idx is not None
                and fspec.service_param_idx < len(pos)
                and pos[fspec.service_param_idx].type == "string"
            ):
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
                    sdk_vars[lname] = (fspec.sdk_name, f"{hint}.{step_str}" if hint else step_str)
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

    return ScopeBindings(
        sdk_vars=sdk_vars,
        grpc_stubs=grpc_stubs,
        local_http_clients=local_http_clients,
        redis_vars=redis_vars,
        kafka_vars=kafka_vars,
        amqp_vars=amqp_vars,
    )
