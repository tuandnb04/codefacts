"""Python log_writes and log_formats extractor."""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    ScopeCache,
    call_args,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    ident_tokens,
    iter_dict_literal_entries,
    node_text,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.models import (
    DjangoModelInfo,
    LogFieldTemplate,
    SqlAlchemyModelInfo,
)
from codefacts.schema import LogField, LogFormat, LogWrite, UnresolvedItem

_LOG_LEVELS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
_LOGGER_NAME_TOKENS = frozenset({"log", "logger", "slog", "loguru", "logging"})
_LOGGER_FACTORIES = frozenset({"getLogger", "get_logger", "get_task_logger"})
_LOGGER_IMPORT_MODS = ("logging", "structlog", "loguru")
_LOGGER_PARAM_TYPES = frozenset({"Logger", "BoundLogger", "FilteringBoundLogger", "LoggerAdapter"})


def _resolve_model_for_hint(
    obj_hint: str,
    rel_path: str,
    imap: ImportMap,
    scope: FunctionScope,
    index: RepoIndex,
) -> tuple[DjangoModelInfo | None, SqlAlchemyModelInfo | None]:
    model_name = scope.param_types.get(obj_hint, "")
    if model_name:
        dj = index.resolve_django_model(model_name, rel_path, imap)
        if dj is not None:
            return dj, None
        sa = index.resolve_sa_model(model_name, rel_path, imap)
        if sa is not None:
            return None, sa

    normalized_hint = obj_hint.replace("_", "").lower()
    scoped_dj = index.get_scoped_django_models(rel_path, imap)
    for cand_name, dj_info in scoped_dj.items():
        if cand_name.lower() == normalized_hint:
            return dj_info, None
    scoped_sa = index.get_scoped_sa_models(rel_path, imap)
    for cand_name, sa_info in scoped_sa.items():
        if cand_name.lower() == normalized_hint:
            return None, sa_info

    for cand_name, dj_cands in index.django_models_by_name.items():
        if cand_name.lower() == normalized_hint and len(dj_cands) == 1:
            return dj_cands[0], None
    for cand_name, sa_cands in index.sa_models_by_name.items():
        if cand_name.lower() == normalized_hint and len(sa_cands) == 1:
            return None, sa_cands[0]
    return None, None


def _resolve_column_lineage(
    obj_hint: str,
    attr_name: str,
    rel_path: str,
    imap: ImportMap,
    scope: FunctionScope,
    index: RepoIndex,
) -> str:
    """Resolve `obj.attr` to `schema.table.column` if obj maps to a known ORM model."""
    if not obj_hint or not attr_name:
        return ""
    django_model, sa_model = _resolve_model_for_hint(obj_hint, rel_path, imap, scope, index)
    if django_model is not None and not django_model.abstract:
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
    elif sa_model is not None:
        if attr_name in sa_model.columns or attr_name == sa_model.pk_column:
            return f"{sa_model.table}.{attr_name}"
    return ""


def _resolve_attr_node_lineage(
    attr_node: Node,
    rel_path: str,
    imap: ImportMap,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
) -> str:
    obj_hint = node_text(attr_node.child_by_field_name("object"), src).split(".")[-1]
    attr_name = node_text(attr_node.child_by_field_name("attribute"), src)
    return _resolve_column_lineage(obj_hint, attr_name, rel_path, imap, scope, index)


def _resolve_value_lineage(
    value_node: Node,
    rel_path: str,
    imap: ImportMap,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
) -> str:
    if value_node.type == "attribute":
        return _resolve_attr_node_lineage(value_node, rel_path, imap, src, scope, index)
    if value_node.type == "identifier":
        var_name = node_text(value_node, src)
        for rhs in reversed(scope.var_exprs.get(var_name, [])):
            if rhs.type == "attribute":
                lineage = _resolve_attr_node_lineage(rhs, rel_path, imap, src, scope, index)
                if lineage:
                    return lineage
    return ""


def _has_logging_context(imap: ImportMap, rel_path: str, index: RepoIndex) -> bool:
    if any(imap.has_package(m) for m in _LOGGER_IMPORT_MODS):
        return True
    if index.logger_vars_by_file.get(rel_path):
        return True
    if index.logger_factories_by_file:
        for local_name in imap.symbols:
            if (
                index.resolve_from_map(rel_path, local_name, index.logger_factories_by_file, imap)
                is not None
            ):
                return True
    return False


def _is_logger_receiver(
    obj_text: str,
    is_bound_logger: bool,
    rel_path: str,
    imap: ImportMap,
    scope: FunctionScope,
    index: RepoIndex,
    src: bytes,
    *,
    has_log_ctx: bool,
) -> bool:
    if is_bound_logger:
        return True
    if obj_text == "logging":
        return imap.has_package("logging")
    if obj_text in index.logger_vars_by_file.get(rel_path, ()):
        return True
    base_ident = obj_text.split(".")[0]
    mod, _orig = imap.symbols.get(base_ident, ("", ""))
    if any(mod == m or mod.startswith(m + ".") for m in _LOGGER_IMPORT_MODS):
        return True
    if scope.param_types.get(base_ident, "") in _LOGGER_PARAM_TYPES:
        return True
    for rhs in scope.var_exprs.get(obj_text, []):
        if rhs.type == "call":
            callee_ref = node_text(rhs.child_by_field_name("function"), src)
            callee_short = callee_ref.split(".")[-1]
            if callee_short in _LOGGER_FACTORIES:
                return True
            if (
                index.logger_factories_by_file
                and index.resolve_from_map(
                    rel_path, callee_ref, index.logger_factories_by_file, imap
                )
                is not None
            ):
                return True
    if obj_text in ("logger", "slog", "loguru", "self.logger", "self.log"):
        return True
    if not has_log_ctx:
        return False
    # Split identifier segments so unrelated words like `catalog` don't match `log`.
    tokens = ident_tokens(obj_text)
    return any(tok in _LOGGER_NAME_TOKENS or tok.endswith("logger") for tok in tokens)


def _get_bound_log_fields(
    obj_text: str,
    rel_path: str,
    imap: ImportMap,
    scope: FunctionScope,
    src: bytes,
    index: RepoIndex,
    *,
    has_log_ctx: bool,
) -> tuple[bool, list[LogField]]:
    bound_fields: list[LogField] = []
    is_bound = False
    allow_bind = (
        has_log_ctx or imap.has_package("structlog") or imap.has_package("loguru")
    )
    for rhs in scope.var_exprs.get(obj_text, []):
        if rhs.type == "call":
            callee = rhs.child_by_field_name("function")
            if (
                callee is not None
                and callee.type == "attribute"
                and node_text(callee.child_by_field_name("attribute"), src) == "bind"
                and allow_bind
            ):
                is_bound = True
                _, bind_kwargs = call_args(rhs)
                for field_name, field_value in bind_kwargs.items():
                    lineage = _resolve_value_lineage(
                        field_value, rel_path, imap, src, scope, index
                    )
                    bound_fields.append(LogField(name=field_name, from_=lineage))
    return is_bound, bound_fields


def _extract_inline_bind_fields(
    obj_node: Node | None,
    rel_path: str,
    imap: ImportMap,
    scope: FunctionScope,
    src: bytes,
    index: RepoIndex,
    *,
    has_log_ctx: bool,
) -> tuple[bool, list[LogField]]:
    bound_fields: list[LogField] = []
    is_bound = False
    cur = obj_node
    allow_bind = (
        has_log_ctx or imap.has_package("structlog") or imap.has_package("loguru")
    )
    while cur is not None and cur.type == "call":
        callee = cur.child_by_field_name("function")
        if (
            callee is not None
            and callee.type == "attribute"
            and node_text(callee.child_by_field_name("attribute"), src) == "bind"
            and allow_bind
        ):
            is_bound = True
            _, bind_kwargs = call_args(cur)
            for field_name, field_value in bind_kwargs.items():
                lineage = _resolve_value_lineage(field_value, rel_path, imap, src, scope, index)
                bound_fields.append(LogField(name=field_name, from_=lineage))
            cur = callee.child_by_field_name("object")
            continue
        break
    if cur is not None:
        var_bound, var_fields = _get_bound_log_fields(
            node_text(cur, src), rel_path, imap, scope, src, index, has_log_ctx=has_log_ctx
        )
        is_bound = is_bound or var_bound
        bound_fields = var_fields + bound_fields
    return is_bound, bound_fields


def _extract_dict_fields(
    dict_node: Node,
    rel_path: str,
    imap: ImportMap,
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
            lineage = _resolve_value_lineage(value_node, rel_path, imap, src, scope, index)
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
    rel_path: str,
    imap: ImportMap,
    tree: Tree,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    fields: list[LogField],
) -> None:
    for rhs in scope.var_exprs.get(var_name, []):
        if rhs.type == "dictionary":
            fields.extend(_extract_dict_fields(rhs, rel_path, imap, src, scope, index))
        elif rhs.type == "call":
            helper_ref = node_text(rhs.child_by_field_name("function"), src)
            helper_hit = index.resolve_from_map(
                rel_path, helper_ref, index.log_helpers_by_file, imap
            )
            if helper_hit is not None:
                for field_template in helper_hit[1]:
                    lineage = _resolve_column_lineage(
                        field_template.obj_hint,
                        field_template.attr_name,
                        rel_path,
                        imap,
                        scope,
                        index,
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


def _is_log_formatter_call(
    func_text: str, rel_path: str, imap: ImportMap, index: RepoIndex
) -> bool:
    if func_text == "logging.Formatter" and imap.has_package("logging"):
        return True
    if func_text == "Formatter" and imap.symbols.get("Formatter", ("", ""))[0] == "logging":
        return True
    if func_text.split(".")[-1] in index.formatter_classes_by_file.get(rel_path, ()):
        return True
    target = index.resolve_dotted_target(
        rel_path,
        func_text,
        imap,
        predicate=lambda f, s: s in index.formatter_classes_by_file.get(f, ()),
    )
    return target is not None


_STDLIB_LOG_KWARGS = frozenset({"extra", "exc_info", "stack_info", "stacklevel", "msg", "args"})


def _try_extract_formatter_call(
    node: Node,
    func_text: str,
    rel_path: str,
    line: int,
    src: bytes,
    imap: ImportMap,
    consts: ChainMap[str, str],
    scopes: ScopeCache,
    index: RepoIndex,
    log_formats: list[LogFormat],
) -> bool:
    if _is_log_formatter_call(func_text, rel_path, imap, index):
        pos_args, kw_args = call_args(node)
        scope = scopes.get(node)
        fmt_node = pos_args[0] if pos_args else kw_args.get("fmt")
        if fmt_node is not None:
            fmt_str = eval_string_expr(fmt_node, src, ChainMap(scope.var_strings, consts))
            if fmt_str:
                log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
        return True
    if func_text == "logging.basicConfig" and imap.has_package("logging"):
        _pos_args, kw_args = call_args(node)
        if "format" in kw_args:
            scope = scopes.get(node)
            fmt_str = eval_string_expr(
                kw_args["format"], src, ChainMap(scope.var_strings, consts)
            )
            if fmt_str:
                log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
        return True
    return False


def _append_template_fields(
    templates: list[LogFieldTemplate],
    rel_path: str,
    imap: ImportMap,
    scope: FunctionScope,
    index: RepoIndex,
    fields: list[LogField],
) -> None:
    for field_template in templates:
        lineage = _resolve_column_lineage(
            field_template.obj_hint,
            field_template.attr_name,
            rel_path,
            imap,
            scope,
            index,
        )
        fields.append(LogField(name=field_template.name, from_=lineage))


def _collect_extra_fields(
    extra_node: Node,
    node: Node,
    rel_path: str,
    imap: ImportMap,
    tree: Tree,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    fields: list[LogField],
) -> bool:
    has_dynamic_extra = extra_node.type != "none" and not (
        extra_node.type == "dictionary" and not extra_node.named_children
    )
    if extra_node.type == "dictionary":
        splat_vars: list[str] = []
        fields.extend(
            _extract_dict_fields(
                extra_node, rel_path, imap, src, scope, index, splat_vars=splat_vars
            )
        )
        for splat_var in splat_vars:
            _extract_extra_var_fields(
                splat_var, node, rel_path, imap, tree, src, scope, index, fields
            )
    elif extra_node.type == "identifier":
        _extract_extra_var_fields(
            node_text(extra_node, src), node, rel_path, imap, tree, src, scope, index, fields
        )
    elif extra_node.type == "attribute":
        extra_obj = node_text(extra_node.child_by_field_name("object"), src).split(".")[-1]
        extra_cls = scope.except_types.get(extra_obj) or scope.param_types.get(extra_obj, "")
        if extra_cls:
            cls_hit = index.resolve_from_map(
                rel_path, extra_cls, index.class_extra_fields_by_file, imap
            )
            if cls_hit is not None:
                _append_template_fields(cls_hit[1], rel_path, imap, scope, index, fields)
    elif extra_node.type == "call":
        helper_ref = node_text(extra_node.child_by_field_name("function"), src)
        helper_hit = index.resolve_from_map(
            rel_path, helper_ref, index.log_helpers_by_file, imap
        )
        if helper_hit is not None:
            _append_template_fields(helper_hit[1], rel_path, imap, scope, index, fields)
    return has_dynamic_extra


def _collect_json_dump_fields(
    pos_args: list[Node],
    node: Node,
    rel_path: str,
    imap: ImportMap,
    tree: Tree,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    fields: list[LogField],
) -> bool:
    if not pos_args:
        return False
    first_arg = pos_args[0]
    if first_arg.type != "call" or not node_text(
        first_arg.child_by_field_name("function"), src
    ).endswith("dumps"):
        return False
    json_pos_args, _ = call_args(first_arg)
    if not json_pos_args:
        return False
    json_arg = json_pos_args[0]
    has_dynamic_json = json_arg.type != "none" and not (
        json_arg.type == "dictionary" and not json_arg.named_children
    )
    if json_arg.type == "dictionary":
        fields.extend(_extract_dict_fields(json_arg, rel_path, imap, src, scope, index))
    elif json_arg.type == "identifier":
        _extract_extra_var_fields(
            node_text(json_arg, src), node, rel_path, imap, tree, src, scope, index, fields
        )
    return has_dynamic_json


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
    consts = index.resolve_consts_for_file(rel_path, imap)
    scopes = ScopeCache(tree, src, consts)
    has_log_ctx = _has_logging_context(imap, rel_path, index)

    _extract_dict_config_formats(rel_path, tree, src, consts, log_formats)

    for node in walk(tree.root_node):
        if node.type != "call":
            continue
        line = node.start_point[0] + 1
        func_node = node.child_by_field_name("function")
        func_text = node_text(func_node, src)

        if _try_extract_formatter_call(
            node, func_text, rel_path, line, src, imap, consts, scopes, index, log_formats
        ):
            continue

        if func_node is None or func_node.type != "attribute":
            continue
        attr = node_text(func_node.child_by_field_name("attribute"), src)
        if attr not in _LOG_LEVELS:
            continue
        obj_node = func_node.child_by_field_name("object")
        obj_text = node_text(obj_node, src)
        scope = scopes.get(node)
        pos_args, kw_args = call_args(node)
        if obj_node is not None and obj_node.type == "call":
            is_bound_logger, bound_fields = _extract_inline_bind_fields(
                obj_node, rel_path, imap, scope, src, index, has_log_ctx=has_log_ctx
            )
        else:
            is_bound_logger, bound_fields = _get_bound_log_fields(
                obj_text, rel_path, imap, scope, src, index, has_log_ctx=has_log_ctx
            )
        if not _is_logger_receiver(
            obj_text, is_bound_logger, rel_path, imap, scope, index, src, has_log_ctx=has_log_ctx
        ):
            continue

        fields: list[LogField] = list(bound_fields)
        has_dynamic_extra = (
            _collect_extra_fields(
                kw_args["extra"], node, rel_path, imap, tree, src, scope, index, fields
            )
            if "extra" in kw_args
            else False
        )
        has_dynamic_json = (
            _collect_json_dump_fields(
                pos_args, node, rel_path, imap, tree, src, scope, index, fields
            )
            if not fields
            else False
        )

        # Structured loggers (structlog, loguru) accept arbitrary event fields as kwargs.
        for kw_name, kw_val in kw_args.items():
            if kw_name not in _STDLIB_LOG_KWARGS:
                lineage = _resolve_value_lineage(kw_val, rel_path, imap, src, scope, index)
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
