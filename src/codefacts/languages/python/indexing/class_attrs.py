"""Indexing of class attributes, __init__ client bindings, and log extra dicts."""

from collections import ChainMap
from dataclasses import dataclass

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    callee_text,
    clean_type_annotation,
    eval_string_expr,
    iter_params,
    unwrap_assignment,
    unwrap_decorated,
    walk_scope,
)
from codefacts.languages.python.client_specs import (
    active_sdk_specs,
    match_sdk_client_type,
    resolve_sdk_ctor_pair,
)
from codefacts.languages.python.indexing.models import RawClass, RepoIndex
from codefacts.languages.python.indexing.wrappers import (
    extract_dict_log_templates,
    resolve_chained_sdk_factory,
    resolve_direct_sdk_factory,
)
from codefacts.languages.python.patterns import (
    extract_client_base_expr,
    extract_grpc_stub_base,
    extract_grpc_stub_service,
    extract_http_client_base_node,
    is_grpc_channel_ctor,
    is_http_client_ctor,
)
from codefacts.registry import SdkSpec, get_sdk_specs
from codefacts.ts_utils import (
    field_text,
    node_text,
)


@dataclass(slots=True)
class _InitCtx:
    rel_path: str
    class_name: str
    imap: ImportMap
    src: bytes
    index: RepoIndex
    file_consts: ChainMap[str, str]
    init_consts: ChainMap[str, str]
    cfg_names: set[str]
    init_cfg_objects: dict[str, set[str]]
    all_specs: dict[str, SdkSpec]
    active_specs: dict[str, SdkSpec]
    param_types: dict[str, str]
    grpc_channels: dict[str, str]


def _extract_init_grpc_base(
    call_node: Node,
    src: bytes,
    consts: ChainMap[str, str],
    cfg_names: set[str],
    cfg_objects: dict[str, set[str]],
) -> str:
    pos_args, kw_args = call_args(call_node)
    arg_node = pos_args[0] if pos_args else kw_args.get("target")
    base_cfg, _ = extract_client_base_expr(arg_node, src, consts, cfg_names, cfg_objects)
    return base_cfg


def _build_init_cfg_objects(
    rel_path: str,
    param_types: dict[str, str],
    cfg_objects: dict[str, set[str]],
    imap: ImportMap,
    index: RepoIndex,
) -> dict[str, set[str]]:
    init_cfg_objects = {k: set(v) for k, v in cfg_objects.items()}
    for p_name, p_type in param_types.items():
        if p_type:
            cfg_hit = index.resolve_from_map(rel_path, p_type, index.config.classes_by_file, imap)
            if cfg_hit is not None:
                init_cfg_objects[p_name] = set(cfg_hit[1])
    return init_cfg_objects


def _index_init_self_call(ctx: _InitCtx, attr_name: str, assign_right: Node) -> None:
    callee_name = callee_text(assign_right, ctx.src)
    callee_short = callee_name.split(".")[-1]
    if is_grpc_channel_ctor(callee_name, ctx.imap):
        ctx.grpc_channels[f"self.{attr_name}"] = _extract_init_grpc_base(
            assign_right, ctx.src, ctx.init_consts, ctx.cfg_names, ctx.init_cfg_objects
        )
        return
    if is_http_client_ctor(callee_name, ctx.imap):
        call_pos, call_kwargs = call_args(assign_right)
        base_node = extract_http_client_base_node(callee_short, call_pos, call_kwargs)
        base_cfg, base_pfx = extract_client_base_expr(
            base_node, ctx.src, ctx.init_consts, ctx.cfg_names, ctx.init_cfg_objects
        )
        ctx.index.outbound.class_http_clients_by_file[(ctx.rel_path, ctx.class_name, attr_name)] = (
            base_cfg,
            base_pfx,
        )
        return
    grpc_svc = extract_grpc_stub_service(callee_name, ctx.imap)
    if grpc_svc is not None:
        base_addr = extract_grpc_stub_base(
            assign_right,
            ctx.src,
            ctx.imap,
            ctx.grpc_channels,
            ctx.cfg_names,
            lambda ch: _extract_init_grpc_base(
                ch, ctx.src, ctx.init_consts, ctx.cfg_names, ctx.init_cfg_objects
            ),
        )
        ctx.index.outbound.class_grpc_stubs_by_file[(ctx.rel_path, ctx.class_name, attr_name)] = (
            grpc_svc,
            base_addr,
        )
        return
    sdk_pair = resolve_direct_sdk_factory(
        assign_right, ctx.rel_path, ctx.imap, ctx.src, ctx.index
    ) or resolve_chained_sdk_factory(assign_right, ctx.rel_path, ctx.imap, ctx.src, ctx.index)
    if sdk_pair is None and ctx.active_specs:
        call_pos, _ = call_args(assign_right)
        sdk_pair = resolve_sdk_ctor_pair(callee_name, call_pos, ctx.active_specs, ctx.src, ctx.imap)
    if sdk_pair is not None:
        ctx.index.outbound.class_sdk_clients_by_file[(ctx.rel_path, ctx.class_name, attr_name)] = (
            sdk_pair
        )
    elif callee_short and callee_short[0].isupper():
        ctx.index.class_attr_types_by_file[(ctx.rel_path, ctx.class_name, attr_name)] = callee_short


def _index_init_self_ident(ctx: _InitCtx, attr_name: str, assign_right: Node) -> None:
    ident = node_text(assign_right, ctx.src)
    if ident in ctx.param_types:
        sdk_name = match_sdk_client_type(ctx.param_types[ident], ctx.all_specs, ctx.imap)
        if sdk_name is not None:
            ctx.index.outbound.class_sdk_clients_by_file[
                (ctx.rel_path, ctx.class_name, attr_name)
            ] = (sdk_name, "")
    str_val = eval_string_expr(assign_right, ctx.src, ctx.file_consts)
    if str_val is not None:
        ctx.index.class_string_attrs_by_file[(ctx.rel_path, ctx.class_name, attr_name)] = str_val
    elif ident in ctx.cfg_names:
        ctx.index.class_string_attrs_by_file[(ctx.rel_path, ctx.class_name, attr_name)] = ident


def _index_init_assignments(
    rel_path: str,
    class_name: str,
    init_fn_node: Node,
    method_body: Node,
    imap: ImportMap,
    src: bytes,
    index: RepoIndex,
) -> None:
    file_consts = index.resolve_consts_for_file(rel_path, imap)
    cfg_names, cfg_objects = index.resolve_config_scope(rel_path, imap, set())
    all_specs = get_sdk_specs("python")
    active_specs = active_sdk_specs(all_specs, imap)
    param_types = dict(iter_params(init_fn_node, src))
    init_cfg_objects = _build_init_cfg_objects(rel_path, param_types, cfg_objects, imap, index)
    local_init_consts: dict[str, str] = {}
    init_consts = ChainMap(local_init_consts, file_consts)
    # Track local channel vars in order so self.stub = FooStub(ch) resolves its target.
    grpc_channels: dict[str, str] = {}
    ctx = _InitCtx(
        rel_path=rel_path,
        class_name=class_name,
        imap=imap,
        src=src,
        index=index,
        file_consts=file_consts,
        init_consts=init_consts,
        cfg_names=cfg_names,
        init_cfg_objects=init_cfg_objects,
        all_specs=all_specs,
        active_specs=active_specs,
        param_types=param_types,
        grpc_channels=grpc_channels,
    )
    for sub in walk_scope(method_body):
        if sub.type != "assignment":
            continue
        assign_left = sub.child_by_field_name("left")
        assign_right = sub.child_by_field_name("right")
        if assign_left is None or assign_right is None:
            continue
        if assign_left.type == "identifier":
            l_name = node_text(assign_left, src)
            if assign_right.type == "call" and is_grpc_channel_ctor(
                callee_text(assign_right, src), imap
            ):
                grpc_channels[l_name] = _extract_init_grpc_base(
                    assign_right, src, init_consts, cfg_names, init_cfg_objects
                )
            elif assign_right.type != "call":
                str_val = eval_string_expr(assign_right, src, init_consts)
                if str_val is not None:
                    local_init_consts[l_name] = str_val
            continue
        if assign_left.type != "attribute" or field_text(assign_left, "object", src) != "self":
            continue
        attr_name = field_text(assign_left, "attribute", src)
        if attr_name == "extra" and assign_right.type == "dictionary":
            templates = extract_dict_log_templates(assign_right, src)
            if templates:
                index.logs.class_extra_fields_by_file[(rel_path, class_name)] = templates
        elif assign_right.type == "call":
            _index_init_self_call(ctx, attr_name, assign_right)
        elif assign_right.type == "identifier":
            _index_init_self_ident(ctx, attr_name, assign_right)
        else:
            str_val = eval_string_expr(assign_right, src, file_consts)
            if str_val is not None:
                index.class_string_attrs_by_file[(rel_path, class_name, attr_name)] = str_val


def _index_class_field(
    expr: Node,
    rel_path: str,
    class_name: str,
    src: bytes,
    file_consts: ChainMap[str, str],
    index: RepoIndex,
) -> None:
    left = expr.child_by_field_name("left")
    if left is None or left.type != "identifier":
        return
    attr_name = node_text(left, src)
    type_node = expr.child_by_field_name("type")
    if type_node is not None:
        type_clean = clean_type_annotation(node_text(type_node, src))
        if type_clean:
            index.class_attr_types_by_file[(rel_path, class_name, attr_name)] = type_clean
    right = expr.child_by_field_name("right")
    if right is not None:
        str_val = eval_string_expr(right, src, file_consts)
        if str_val is not None:
            index.class_string_attrs_by_file[(rel_path, class_name, attr_name)] = str_val


def _index_class_extra(
    method_body: Node, rel_path: str, class_name: str, src: bytes, index: RepoIndex
) -> None:
    for sub in walk_scope(method_body):
        if sub.type == "return_statement" and sub.named_children:
            ret_val = sub.named_children[0]
            if ret_val.type == "dictionary":
                templates = extract_dict_log_templates(ret_val, src)
                if templates:
                    index.logs.class_extra_fields_by_file[(rel_path, class_name)] = templates
                return


def index_class_attributes(raw_classes: list[RawClass], index: RepoIndex) -> None:
    """Index class attribute types, string constants, log extras, and HTTP clients."""
    for raw_cls in raw_classes:
        imap = index.imports_by_file.get(raw_cls.rel_path) or ImportMap()
        file_consts = index.resolve_consts_for_file(raw_cls.rel_path, imap)
        class_name = field_text(raw_cls.node, "name", raw_cls.src)
        body = raw_cls.node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            expr = unwrap_assignment(stmt)
            if expr is not None:
                _index_class_field(
                    expr, raw_cls.rel_path, class_name, raw_cls.src, file_consts, index
                )
                continue
            target = unwrap_decorated(stmt)
            if target.type != "function_definition":
                continue
            method_name = field_text(target, "name", raw_cls.src)
            method_body = target.child_by_field_name("body")
            if method_body is None:
                continue
            if method_name == "__init__":
                _index_init_assignments(
                    raw_cls.rel_path, class_name, target, method_body, imap, raw_cls.src, index
                )
            elif method_name == "extra":
                _index_class_extra(method_body, raw_cls.rel_path, class_name, raw_cls.src, index)
