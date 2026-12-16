"""Python log_writes and log_formats extractor."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    collect_scope,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    iter_dict_literal_entries,
    node_text,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.schema import LogField, LogFormat, LogWrite, UnresolvedItem

_LOG_LEVELS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
_LOGGER_NAME_TOKENS = frozenset({"log", "logger", "slog", "loguru", "logging"})
_LOGGER_FACTORIES = frozenset({"getLogger", "get_logger", "get_task_logger"})
_LOGGER_IMPORT_MODS = ("logging", "structlog", "loguru")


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
        normalized_hint = obj_hint.replace("_", "").lower()
        for candidate_model in index.django_models:
            if candidate_model.lower() == normalized_hint:
                model_name = candidate_model
                break
    if not model_name:
        normalized_hint = obj_hint.replace("_", "").lower()
        for candidate_model in index.sa_models:
            if candidate_model.lower() == normalized_hint:
                model_name = candidate_model
                break

    if model_name in index.django_models:
        django_model = index.django_models[model_name]
        if django_model.abstract:
            return ""
        column = (
            django_model.pk_column
            if attr_name == "pk"
            else django_model.fk_columns.get(attr_name, attr_name)
        )
        if (
            column in django_model.fields
            or column == django_model.pk_column
            or attr_name in django_model.fields
        ):
            return f"{django_model.table}.{column}"
    elif model_name in index.sa_models:
        sa_model = index.sa_models[model_name]
        if attr_name in sa_model.columns or attr_name == sa_model.pk_column:
            return f"{sa_model.table}.{attr_name}"
    return ""


def _resolve_attr_node_lineage(
    attr_node: Node, src: bytes, scope: FunctionScope, index: RepoIndex
) -> str:
    obj_hint = node_text(attr_node.child_by_field_name("object"), src).split(".")[-1]
    attr_name = node_text(attr_node.child_by_field_name("attribute"), src)
    return _resolve_column_lineage(obj_hint, attr_name, scope, index)


def _resolve_value_lineage(
    value_node: Node, src: bytes, scope: FunctionScope, index: RepoIndex
) -> str:
    if value_node.type == "attribute":
        return _resolve_attr_node_lineage(value_node, src, scope, index)
    if value_node.type == "identifier":
        var_name = node_text(value_node, src)
        for rhs in reversed(scope.var_exprs.get(var_name, [])):
            if rhs.type == "attribute":
                lineage = _resolve_attr_node_lineage(rhs, src, scope, index)
                if lineage:
                    return lineage
    return ""


def _is_logger_receiver(
    obj_text: str,
    is_bound_logger: bool,
    imap: ImportMap,
    scope: FunctionScope,
    src: bytes,
) -> bool:
    if is_bound_logger or obj_text == "logging":
        return True
    mod, _orig = imap.symbols.get(obj_text.split(".")[0], ("", ""))
    if any(mod == m or mod.startswith(m + ".") for m in _LOGGER_IMPORT_MODS):
        return True
    for rhs in scope.var_exprs.get(obj_text, []):
        if rhs.type == "call":
            callee_short = node_text(rhs.child_by_field_name("function"), src).split(".")[-1]
            if callee_short in _LOGGER_FACTORIES:
                return True
    tokens = [tok for tok in re.split(r"[._0-9]+", obj_text.lower()) if tok]
    return any(tok in _LOGGER_NAME_TOKENS or tok.endswith("logger") for tok in tokens)


def _get_bound_log_fields(
    obj_text: str, scope: FunctionScope, src: bytes, index: RepoIndex
) -> tuple[bool, list[LogField]]:
    bound_fields: list[LogField] = []
    is_bound = False
    for rhs in scope.var_exprs.get(obj_text, []):
        if rhs.type == "call":
            callee = rhs.child_by_field_name("function")
            if (
                callee is not None
                and callee.type == "attribute"
                and node_text(callee.child_by_field_name("attribute"), src) == "bind"
            ):
                is_bound = True
                _, bind_kwargs = call_args(rhs)
                for field_name, field_value in bind_kwargs.items():
                    lineage = _resolve_value_lineage(field_value, src, scope, index)
                    bound_fields.append(LogField(name=field_name, from_=lineage))
    return is_bound, bound_fields


def _extract_inline_bind_fields(
    obj_node: Node | None, scope: FunctionScope, src: bytes, index: RepoIndex
) -> tuple[bool, list[LogField]]:
    bound_fields: list[LogField] = []
    is_bound = False
    cur = obj_node
    while cur is not None and cur.type == "call":
        callee = cur.child_by_field_name("function")
        if (
            callee is not None
            and callee.type == "attribute"
            and node_text(callee.child_by_field_name("attribute"), src) == "bind"
        ):
            is_bound = True
            _, bind_kwargs = call_args(cur)
            for field_name, field_value in bind_kwargs.items():
                lineage = _resolve_value_lineage(field_value, src, scope, index)
                bound_fields.append(LogField(name=field_name, from_=lineage))
            cur = callee.child_by_field_name("object")
            continue
        break
    if cur is not None:
        var_bound, var_fields = _get_bound_log_fields(node_text(cur, src), scope, src, index)
        is_bound = is_bound or var_bound
        bound_fields = var_fields + bound_fields
    return is_bound, bound_fields


def _extract_dict_fields(
    dict_node: Node,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    *,
    splat_vars: list[str] | None = None,
) -> list[LogField]:
    fields: list[LogField] = []
    for full_key, value_node in iter_dict_literal_entries(
        dict_node, src, splat_vars=splat_vars
    ):
        if value_node.type in ("attribute", "identifier"):
            lineage = _resolve_value_lineage(value_node, src, scope, index)
            fields.append(LogField(name=full_key, from_=lineage))
        else:
            fields.append(LogField(name=full_key))
    return fields


def _extract_dict_config_formats(
    rel_path: str, tree: Tree, src: bytes, consts: Mapping[str, str], log_formats: list[LogFormat]
) -> None:
    for node in walk(tree.root_node):
        if node.type != "pair":
            continue
        key = strip_quotes(node_text(node.child_by_field_name("key"), src))
        value_node = node.child_by_field_name("value")
        if key != "formatters" or value_node is None or value_node.type != "dictionary":
            continue
        for formatter_pair in value_node.named_children:
            if formatter_pair.type != "pair":
                continue
            formatter_dict = formatter_pair.child_by_field_name("value")
            if formatter_dict is None or formatter_dict.type != "dictionary":
                continue
            for sub_pair in formatter_dict.named_children:
                if sub_pair.type != "pair":
                    continue
                sub_key = strip_quotes(node_text(sub_pair.child_by_field_name("key"), src))
                sub_value = sub_pair.child_by_field_name("value")
                if sub_key == "format" and sub_value is not None:
                    fmt_str = eval_string_expr(sub_value, src, consts)
                    if fmt_str:
                        log_formats.append(
                            LogFormat(
                                file=rel_path, line=sub_pair.start_point[0] + 1, format=fmt_str
                            )
                        )


def _extract_extra_var_fields(
    var_name: str,
    node: Node,
    tree: Tree,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    fields: list[LogField],
) -> None:
    for rhs in scope.var_exprs.get(var_name, []):
        if rhs.type == "dictionary":
            fields.extend(_extract_dict_fields(rhs, src, scope, index))
        elif rhs.type == "call":
            helper_name = node_text(rhs.child_by_field_name("function"), src).split(".")[-1]
            for field_template in index.log_helpers.get(helper_name, []):
                lineage = _resolve_column_lineage(
                    field_template.obj_hint, field_template.attr_name, scope, index
                )
                fields.append(LogField(name=field_template.name, from_=lineage))
    scope_node = enclosing_scope_node(node) or tree.root_node
    for sub_node in walk(scope_node):
        if sub_node.type == "assignment":
            left_node = sub_node.child_by_field_name("left")
            if left_node is not None and left_node.type == "subscript":
                sub_val = node_text(left_node.child_by_field_name("value"), src)
                subscript_node = left_node.child_by_field_name("subscript")
                if (
                    sub_val == var_name
                    and subscript_node is not None
                    and subscript_node.type == "string"
                ):
                    key_name = strip_quotes(node_text(subscript_node, src))
                    if key_name and not any(f.name == key_name for f in fields):
                        fields.append(LogField(name=key_name))


def extract_logs(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
) -> tuple[list[LogWrite], list[LogFormat], list[UnresolvedItem]]:
    """Extract log_writes, log_formats, and log_write unresolved items from a Python file."""
    log_writes: list[LogWrite] = []
    log_formats: list[LogFormat] = []
    unresolved: list[UnresolvedItem] = []

    imap = index.imports_by_file.get(rel_path) or ImportMap()
    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = ChainMap(mod_consts, index.global_constants)
    scope_cache: dict[int, FunctionScope] = {}

    def get_scope(node: Node) -> FunctionScope:
        scope_node = enclosing_scope_node(node) or tree.root_node
        scope_id = scope_node.start_byte
        if scope_id not in scope_cache:
            scope_cache[scope_id] = collect_scope(scope_node, src, consts)
        return scope_cache[scope_id]

    _extract_dict_config_formats(rel_path, tree, src, consts, log_formats)

    for node in walk(tree.root_node):
        if node.type != "call":
            continue
        line = node.start_point[0] + 1
        func_node = node.child_by_field_name("function")
        func_text = node_text(func_node, src)
        short_fn = func_text.split(".")[-1]
        pos_args, kw_args = call_args(node)
        scope = get_scope(node)

        if (
            func_text in ("logging.Formatter", "Formatter")
            or short_fn in index.formatter_classes
            or short_fn.endswith("Formatter")
        ):
            fmt_node = pos_args[0] if pos_args else kw_args.get("fmt")
            if fmt_node is not None:
                fmt_str = eval_string_expr(fmt_node, src, ChainMap(scope.var_strings, consts))
                if fmt_str:
                    log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
            continue

        if func_text == "logging.basicConfig" and "format" in kw_args:
            fmt_str = eval_string_expr(kw_args["format"], src, ChainMap(scope.var_strings, consts))
            if fmt_str:
                log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
            continue

        if func_node is None or func_node.type != "attribute":
            continue
        attr = node_text(func_node.child_by_field_name("attribute"), src)
        obj_node = func_node.child_by_field_name("object")
        obj_text = node_text(obj_node, src)
        if obj_node is not None and obj_node.type == "call":
            is_bound_logger, bound_fields = _extract_inline_bind_fields(
                obj_node, scope, src, index
            )
        else:
            is_bound_logger, bound_fields = _get_bound_log_fields(obj_text, scope, src, index)
        if attr not in _LOG_LEVELS or not _is_logger_receiver(
            obj_text, is_bound_logger, imap, scope, src
        ):
            continue

        fields: list[LogField] = list(bound_fields)
        has_dynamic_extra = False
        if "extra" in kw_args:
            extra_node = kw_args["extra"]
            if extra_node.type != "none" and not (
                extra_node.type == "dictionary" and not extra_node.named_children
            ):
                has_dynamic_extra = True
            if extra_node.type == "dictionary":
                splat_vars: list[str] = []
                fields.extend(
                    _extract_dict_fields(extra_node, src, scope, index, splat_vars=splat_vars)
                )
                for splat_var in splat_vars:
                    _extract_extra_var_fields(splat_var, node, tree, src, scope, index, fields)
            elif extra_node.type == "identifier":
                _extract_extra_var_fields(
                    node_text(extra_node, src), node, tree, src, scope, index, fields
                )
            elif extra_node.type == "attribute":
                extra_obj = node_text(extra_node.child_by_field_name("object"), src).split(".")[-1]
                extra_cls = (
                    scope.except_types.get(extra_obj) or scope.param_types.get(extra_obj, "")
                )
                if extra_cls and extra_cls in index.class_extra_fields:
                    for field_template in index.class_extra_fields[extra_cls]:
                        lineage = _resolve_column_lineage(
                            field_template.obj_hint, field_template.attr_name, scope, index
                        )
                        fields.append(LogField(name=field_template.name, from_=lineage))
            elif extra_node.type == "call":
                helper_name = node_text(extra_node.child_by_field_name("function"), src).split(
                    "."
                )[-1]
                for field_template in index.log_helpers.get(helper_name, []):
                    lineage = _resolve_column_lineage(
                        field_template.obj_hint, field_template.attr_name, scope, index
                    )
                    fields.append(LogField(name=field_template.name, from_=lineage))

        # Support JSON log lines: logger.info(json.dumps({...}))
        has_dynamic_json = False
        if not fields and pos_args:
            first_arg = pos_args[0]
            if first_arg.type == "call" and node_text(
                first_arg.child_by_field_name("function"), src
            ).endswith("dumps"):
                json_pos_args, _ = call_args(first_arg)
                if json_pos_args:
                    json_arg = json_pos_args[0]
                    if json_arg.type != "none" and not (
                        json_arg.type == "dictionary" and not json_arg.named_children
                    ):
                        has_dynamic_json = True
                    if json_arg.type == "dictionary":
                        fields.extend(_extract_dict_fields(json_arg, src, scope, index))
                    elif json_arg.type == "identifier":
                        _extract_extra_var_fields(
                            node_text(json_arg, src), node, tree, src, scope, index, fields
                        )

        for kw_name, kw_val in kw_args.items():
            if kw_name not in ("extra", "exc_info", "stack_info", "stacklevel", "msg", "args"):
                lineage = _resolve_value_lineage(kw_val, src, scope, index)
                fields.append(LogField(name=kw_name, from_=lineage))
        if fields:
            func_name = enclosing_function(node, src)
            log_writes.append(LogWrite(file=rel_path, line=line, function=func_name, fields=fields))
        elif has_dynamic_extra:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="log_write",
                    reason="Dynamic log extra argument could not be resolved statically",
                )
            )
        elif has_dynamic_json:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="log_write",
                    reason="Dynamic json.dumps log payload could not be resolved statically",
                )
            )

    return log_writes, log_formats, unresolved
