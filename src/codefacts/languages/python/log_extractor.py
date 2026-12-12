"""Python log_writes and log_formats extractor."""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    call_args,
    collect_scope,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    node_text,
    strip_quotes,
    walk,
)
from codefacts.languages.python.index import RepoIndex
from codefacts.schema import LogField, LogFormat, LogWrite

_LOG_LEVELS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)


def _resolve_column_lineage(
    obj_hint: str,
    attr_name: str,
    scope: FunctionScope,
    index: RepoIndex,
) -> str:
    """Resolve `obj.attr` to `schema.table.column` if obj maps to a known ORM model."""
    if not obj_hint or not attr_name:
        return ""
    model_name = scope.param_types.get(obj_hint, "")
    if not model_name:
        low = obj_hint.replace("_", "").lower()
        for mname in index.django_models:
            if mname.lower() == low:
                model_name = mname
                break
    if not model_name:
        low = obj_hint.replace("_", "").lower()
        for mname in index.sa_models:
            if mname.lower() == low:
                model_name = mname
                break

    if model_name in index.django_models:
        dm = index.django_models[model_name]
        if dm.abstract:
            return ""
        col = dm.pk_column if attr_name == "pk" else dm.fk_columns.get(attr_name, attr_name)
        if col in dm.fields or col == dm.pk_column or attr_name in dm.fields:
            return f"{dm.table}.{col}"
    elif model_name in index.sa_models:
        sm = index.sa_models[model_name]
        if attr_name in sm.columns or attr_name == sm.pk_column:
            return f"{sm.table}.{attr_name}"
    return ""


def _extract_dict_fields(
    dict_node: Node,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    prefix: str = "",
    *,
    splat_vars: list[str] | None = None,
) -> list[LogField]:
    fields: list[LogField] = []
    for pair in dict_node.named_children:
        if pair.type == "dictionary_splat" and splat_vars is not None:
            for ch in pair.named_children:
                if ch.type == "identifier":
                    splat_vars.append(node_text(ch, src))
            continue
        if pair.type != "pair":
            continue
        k = strip_quotes(node_text(pair.child_by_field_name("key"), src))
        v = pair.child_by_field_name("value")
        if not k or v is None:
            continue
        full_k = f"{prefix}.{k}" if prefix else k
        if v.type == "dictionary":
            fields.extend(
                _extract_dict_fields(v, src, scope, index, prefix=full_k, splat_vars=splat_vars)
            )
        elif v.type == "attribute":
            obj_h = node_text(v.child_by_field_name("object"), src).split(".")[-1]
            attr_h = node_text(v.child_by_field_name("attribute"), src)
            lineage = _resolve_column_lineage(obj_h, attr_h, scope, index)
            fields.append(LogField(name=full_k, from_=lineage))
        else:
            fields.append(LogField(name=full_k))
    return fields


def _extract_dict_config_formats(
    rel_path: str, tree: Tree, src: bytes, consts: Mapping[str, str], log_formats: list[LogFormat]
) -> None:
    for node in walk(tree.root_node):
        if node.type != "pair":
            continue
        k = strip_quotes(node_text(node.child_by_field_name("key"), src))
        v = node.child_by_field_name("value")
        if k != "formatters" or v is None or v.type != "dictionary":
            continue
        for fpair in v.named_children:
            if fpair.type != "pair":
                continue
            fdict = fpair.child_by_field_name("value")
            if fdict is None or fdict.type != "dictionary":
                continue
            for subp in fdict.named_children:
                if subp.type != "pair":
                    continue
                sk = strip_quotes(node_text(subp.child_by_field_name("key"), src))
                sv = subp.child_by_field_name("value")
                if sk == "format" and sv is not None:
                    fmt_str = eval_string_expr(sv, src, consts)
                    if fmt_str:
                        log_formats.append(
                            LogFormat(file=rel_path, line=subp.start_point[0] + 1, format=fmt_str)
                        )


def _extract_extra_var_fields(
    vname: str,
    node: Node,
    tree: Tree,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    fields: list[LogField],
) -> None:
    for rhs in scope.var_exprs.get(vname, []):
        if rhs.type == "dictionary":
            fields.extend(_extract_dict_fields(rhs, src, scope, index))
        elif rhs.type == "call":
            h_name = node_text(rhs.child_by_field_name("function"), src).split(".")[-1]
            for tmpl in index.log_helpers.get(h_name, []):
                lin = _resolve_column_lineage(tmpl.obj_hint, tmpl.attr_name, scope, index)
                fields.append(LogField(name=tmpl.name, from_=lin))
    snode = enclosing_scope_node(node) or tree.root_node
    for sub in walk(snode):
        if sub.type == "assignment":
            sl = sub.child_by_field_name("left")
            if sl is not None and sl.type == "subscript":
                sub_val = node_text(sl.child_by_field_name("value"), src)
                ss = sl.child_by_field_name("subscript")
                if sub_val == vname and ss is not None and ss.type == "string":
                    kname = strip_quotes(node_text(ss, src))
                    if kname and not any(f.name == kname for f in fields):
                        fields.append(LogField(name=kname))


def extract_logs(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
) -> tuple[list[LogWrite], list[LogFormat]]:
    """Extract log_writes and log_formats from a Python file."""
    log_writes: list[LogWrite] = []
    log_formats: list[LogFormat] = []

    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = ChainMap(mod_consts, index.global_constants)
    scope_cache: dict[int, FunctionScope] = {}

    def get_scope(node: Node) -> FunctionScope:
        snode = enclosing_scope_node(node) or tree.root_node
        sid = snode.start_byte
        if sid not in scope_cache:
            scope_cache[sid] = collect_scope(snode, src, consts)
        return scope_cache[sid]

    _extract_dict_config_formats(rel_path, tree, src, consts, log_formats)

    for node in walk(tree.root_node):
        if node.type != "call":
            continue
        line = node.start_point[0] + 1
        func_node = node.child_by_field_name("function")
        func_text = node_text(func_node, src)
        short_fn = func_text.split(".")[-1]
        pos, kw = call_args(node)
        scope = get_scope(node)

        if (
            func_text in ("logging.Formatter", "Formatter")
            or short_fn in index.formatter_classes
            or short_fn.endswith("Formatter")
        ):
            fmt_node = pos[0] if pos else kw.get("fmt")
            if fmt_node is not None:
                fmt_str = eval_string_expr(fmt_node, src, ChainMap(scope.var_strings, consts))
                if fmt_str:
                    log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
            continue

        if func_text == "logging.basicConfig" and "format" in kw:
            fmt_str = eval_string_expr(kw["format"], src, ChainMap(scope.var_strings, consts))
            if fmt_str:
                log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
            continue

        if func_node is None or func_node.type != "attribute":
            continue
        attr = node_text(func_node.child_by_field_name("attribute"), src)
        obj_text = node_text(func_node.child_by_field_name("object"), src)
        if attr not in _LOG_LEVELS or ("log" not in obj_text.lower() and obj_text != "logging"):
            continue

        fields: list[LogField] = []
        if "extra" in kw:
            ex_node = kw["extra"]
            if ex_node.type == "dictionary":
                splat_vars: list[str] = []
                fields.extend(
                    _extract_dict_fields(ex_node, src, scope, index, splat_vars=splat_vars)
                )
                for sv in splat_vars:
                    _extract_extra_var_fields(sv, node, tree, src, scope, index, fields)
            elif ex_node.type == "identifier":
                _extract_extra_var_fields(
                    node_text(ex_node, src), node, tree, src, scope, index, fields
                )
            elif ex_node.type == "attribute":
                ex_obj = node_text(ex_node.child_by_field_name("object"), src).split(".")[-1]
                ex_cls = scope.except_types.get(ex_obj) or scope.param_types.get(ex_obj, "")
                if ex_cls and ex_cls in index.class_extra_fields:
                    for tmpl in index.class_extra_fields[ex_cls]:
                        lin = _resolve_column_lineage(tmpl.obj_hint, tmpl.attr_name, scope, index)
                        fields.append(LogField(name=tmpl.name, from_=lin))
            elif ex_node.type == "call":
                h_name = node_text(ex_node.child_by_field_name("function"), src).split(".")[-1]
                for tmpl in index.log_helpers.get(h_name, []):
                    lin = _resolve_column_lineage(tmpl.obj_hint, tmpl.attr_name, scope, index)
                    fields.append(LogField(name=tmpl.name, from_=lin))

        # Support JSON log lines: logger.info(json.dumps({...}))
        if not fields and pos:
            p0 = pos[0]
            if p0.type == "call" and node_text(p0.child_by_field_name("function"), src).endswith(
                "dumps"
            ):
                jpos, _ = call_args(p0)
                if jpos:
                    jarg = jpos[0]
                    if jarg.type == "dictionary":
                        fields.extend(_extract_dict_fields(jarg, src, scope, index))
                    elif jarg.type == "identifier":
                        _extract_extra_var_fields(
                            node_text(jarg, src), node, tree, src, scope, index, fields
                        )

        # Support structlog bound logger: bound = logger.bind(k=v)
        if obj_text in scope.var_exprs:
            for rhs in scope.var_exprs[obj_text]:
                if rhs.type == "call":
                    rfn = rhs.child_by_field_name("function")
                    if (
                        rfn is not None
                        and rfn.type == "attribute"
                        and node_text(rfn.child_by_field_name("attribute"), src) == "bind"
                    ):
                        _, bkw = call_args(rhs)
                        for bk, bv in bkw.items():
                            lin = ""
                            if bv.type == "attribute":
                                lin = _resolve_column_lineage(
                                    node_text(bv.child_by_field_name("object"), src).split(".")[-1],
                                    node_text(bv.child_by_field_name("attribute"), src),
                                    scope,
                                    index,
                                )
                            fields.append(LogField(name=bk, from_=lin))

        for k_name, k_val in kw.items():
            if k_name not in ("extra", "exc_info", "stack_info", "stacklevel", "msg", "args"):
                lin = ""
                if k_val.type == "attribute":
                    lin = _resolve_column_lineage(
                        node_text(k_val.child_by_field_name("object"), src).split(".")[-1],
                        node_text(k_val.child_by_field_name("attribute"), src),
                        scope,
                        index,
                    )
                fields.append(LogField(name=k_name, from_=lin))
        if fields:
            fn = enclosing_function(node, src)
            log_writes.append(LogWrite(file=rel_path, line=line, function=fn, fields=fields))

    return log_writes, log_formats
