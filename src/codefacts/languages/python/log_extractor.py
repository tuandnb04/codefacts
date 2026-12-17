"""Extract structured log writes and log format strings from Python ASTs."""

from collections import ChainMap
from dataclasses import dataclass

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    ScopeCache,
    call_args,
    callee_text,
    describe_dynamic_expr,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    field_text,
    ident_tokens,
    iter_dict_literal_entries,
    node_text,
    quoted_field_text,
    quoted_text,
    unwrap_parens,
    walk,
    walk_scope,
)
from codefacts.languages.python.constants import LOGGER_FACTORY_NAMES, LOGGER_IMPORT_MODULES
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.models import (
    DjangoModelInfo,
    LogFieldTemplate,
    SqlAlchemyModelInfo,
)
from codefacts.languages.python.patterns import resolve_imported_module
from codefacts.schema import LogField, LogFormat, LogWrite, UnresolvedItem

_LOG_LEVELS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
_LOGGER_NAME_TOKENS = frozenset({"log", "logger", "slog", "loguru", "logging"})
_LOGGER_PARAM_TYPES = frozenset({"Logger", "BoundLogger", "FilteringBoundLogger", "LoggerAdapter"})
_STDLIB_LOG_KWARGS = frozenset({"extra", "exc_info", "stack_info", "stacklevel", "msg", "args"})


@dataclass(slots=True)
class _LogFileCtx:
    rel_path: str
    tree: Tree
    src: bytes
    imap: ImportMap
    index: RepoIndex
    consts: ChainMap[str, str]
    scopes: ScopeCache
    has_log_ctx: bool


def _has_logging_context(rel_path: str, imap: ImportMap, index: RepoIndex) -> bool:
    if imap.has_any_package(LOGGER_IMPORT_MODULES):
        return True
    if index.logs.logger_vars_by_file.get(rel_path):
        return True
    if index.logs.logger_factories_by_file:
        for local_name in imap.symbols:
            if (
                index.resolve_in_keys(
                    rel_path, local_name, index.logs.logger_factories_by_file, imap
                )
                is not None
            ):
                return True
    return False


def _resolve_model_for_hint(
    obj_hint: str,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> tuple[DjangoModelInfo | None, SqlAlchemyModelInfo | None]:
    model_name = scope.param_types.get(obj_hint, "")
    if model_name:
        dj = ctx.index.resolve_django_model(model_name, ctx.rel_path, ctx.imap)
        if dj is not None:
            return dj, None
        sa = ctx.index.resolve_sa_model(model_name, ctx.rel_path, ctx.imap)
        if sa is not None:
            return None, sa

    dj_guess = ctx.index.guess_django_model(obj_hint, ctx.rel_path, ctx.imap)
    if dj_guess is not None:
        return dj_guess, None
    sa_guess = ctx.index.guess_sa_model(obj_hint, ctx.rel_path, ctx.imap)
    if sa_guess is not None:
        return None, sa_guess
    return None, None


def _resolve_column_lineage(
    obj_hint: str,
    attr_name: str,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> str:
    if not obj_hint or not attr_name:
        return ""
    django_model, sa_model = _resolve_model_for_hint(obj_hint, ctx, scope)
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


def _resolve_value_lineage(
    value_node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> str:
    if value_node.type == "attribute":
        obj_hint = field_text(value_node, "object", ctx.src).split(".")[-1]
        attr_name = field_text(value_node, "attribute", ctx.src)
        return _resolve_column_lineage(obj_hint, attr_name, ctx, scope)
    if value_node.type == "identifier":
        var_name = node_text(value_node, ctx.src)
        for rhs in reversed(scope.var_exprs.get(var_name, [])):
            if rhs.type == "attribute":
                obj_hint = field_text(rhs, "object", ctx.src).split(".")[-1]
                attr_name = field_text(rhs, "attribute", ctx.src)
                lineage = _resolve_column_lineage(obj_hint, attr_name, ctx, scope)
                if lineage:
                    return lineage
    return ""


def _is_logger_receiver(
    obj_text: str,
    is_bound_logger: bool,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> bool:
    if is_bound_logger:
        return True
    resolved_obj = resolve_imported_module(obj_text, ctx.imap)
    if resolved_obj in LOGGER_IMPORT_MODULES:
        return ctx.imap.has_package(resolved_obj)
    if obj_text in ctx.index.logs.logger_vars_by_file.get(ctx.rel_path, ()):
        return True
    base_ident = obj_text.split(".")[0]
    mod, _orig = ctx.imap.symbols.get(base_ident, ("", ""))
    if any(mod == m or mod.startswith(m + ".") for m in LOGGER_IMPORT_MODULES):
        return True
    if scope.param_types.get(base_ident, "") in _LOGGER_PARAM_TYPES:
        return True
    for rhs in scope.var_exprs.get(obj_text, []):
        if rhs.type == "call":
            callee_ref = callee_text(rhs, ctx.src)
            callee_short = callee_ref.split(".")[-1]
            if callee_short in LOGGER_FACTORY_NAMES:
                return True
            if (
                ctx.index.logs.logger_factories_by_file
                and ctx.index.resolve_in_keys(
                    ctx.rel_path, callee_ref, ctx.index.logs.logger_factories_by_file, ctx.imap
                )
                is not None
            ):
                return True
    if obj_text in ("logger", "slog", "loguru", "self.logger", "self.log"):
        return True
    if not ctx.has_log_ctx:
        return False
    # Word-token matching prevents false positives such as "catalog" matching "log".
    tokens = ident_tokens(obj_text)
    return any(tok in _LOGGER_NAME_TOKENS or tok.endswith("logger") for tok in tokens)


def _extract_bind_call(
    call_node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> tuple[Node | None, list[LogField]] | None:
    if call_node.type != "call" or not ctx.has_log_ctx:
        return None
    callee = call_node.child_by_field_name("function")
    if (
        callee is None
        or callee.type != "attribute"
        or field_text(callee, "attribute", ctx.src) != "bind"
    ):
        return None
    _, bind_kwargs = call_args(call_node)
    fields = [
        LogField(
            name=field_name,
            from_=_resolve_value_lineage(field_value, ctx, scope),
        )
        for field_name, field_value in bind_kwargs.items()
    ]
    return callee.child_by_field_name("object"), fields


def _is_logger_adapter_call(call_node: Node, ctx: _LogFileCtx) -> bool:
    if call_node.type != "call":
        return False
    callee_name = callee_text(call_node, ctx.src)
    if (
        resolve_imported_module(callee_name, ctx.imap) == "logging.LoggerAdapter"
        and ctx.imap.has_package("logging")
    ):
        return True
    return ctx.has_log_ctx and callee_name.split(".")[-1] == "LoggerAdapter"


def _extract_logger_adapter_fields(
    call_node: Node,
    node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> list[LogField] | None:
    if not _is_logger_adapter_call(call_node, ctx):
        return None
    pos_args, kw_args = call_args(call_node)
    extra_node = pos_args[1] if len(pos_args) >= 2 else kw_args.get("extra")
    fields: list[LogField] = []
    if extra_node is not None:
        _collect_extra_fields(extra_node, node, ctx, scope, fields)
    return fields


def _get_bound_log_fields(
    obj_text: str,
    node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> tuple[bool, list[LogField]]:
    bound_fields: list[LogField] = []
    is_bound = False
    for rhs in scope.var_exprs.get(obj_text, []):
        extracted = _extract_bind_call(rhs, ctx, scope)
        if extracted is not None:
            is_bound = True
            bound_fields.extend(extracted[1])
            continue
        adapter_fields = _extract_logger_adapter_fields(rhs, node, ctx, scope)
        if adapter_fields is not None:
            is_bound = True
            bound_fields.extend(adapter_fields)
    return is_bound, bound_fields


def _extract_inline_bind_fields(
    obj_node: Node | None,
    node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
) -> tuple[bool, list[LogField]]:
    bound_fields: list[LogField] = []
    is_bound = False
    cur = obj_node
    for _ in range(32):
        if cur is None:
            break
        extracted = _extract_bind_call(cur, ctx, scope)
        if extracted is not None:
            is_bound = True
            next_obj, fields = extracted
            bound_fields.extend(fields)
            cur = next_obj
            continue
        if cur.type == "call" and ctx.has_log_ctx:
            callee = cur.child_by_field_name("function")
            if (
                callee is not None
                and callee.type == "attribute"
                and field_text(callee, "attribute", ctx.src) in ("opt", "patch")
            ):
                cur = callee.child_by_field_name("object")
                continue
        break
    if cur is not None:
        adapter_fields = _extract_logger_adapter_fields(cur, node, ctx, scope)
        if adapter_fields is not None:
            is_bound = True
            bound_fields = adapter_fields + bound_fields
        var_bound, var_fields = _get_bound_log_fields(node_text(cur, ctx.src), node, ctx, scope)
        is_bound = is_bound or var_bound
        bound_fields = var_fields + bound_fields
    return is_bound, bound_fields


def _extract_dict_fields(
    dict_node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
    *,
    splat_vars: list[str] | None = None,
) -> list[LogField]:
    fields: list[LogField] = []
    for full_key, value_node in iter_dict_literal_entries(
        dict_node, ctx.src, splat_vars=splat_vars
    ):
        if value_node.type in ("attribute", "identifier"):
            lineage = _resolve_value_lineage(value_node, ctx, scope)
            fields.append(LogField(name=full_key, from_=lineage))
        else:
            fields.append(LogField(name=full_key))
    return fields


_LOGGING_DICT_KEYS = frozenset(
    {"version", "handlers", "loggers", "root", "disable_existing_loggers"}
)


def _is_logging_dict_config(pair_node: Node, src: bytes) -> bool:
    parent_dict = pair_node.parent
    if parent_dict is not None and parent_dict.type == "dictionary":
        for sibling in parent_dict.named_children:
            if (
                sibling.type == "pair"
                and quoted_field_text(sibling, "key", src) in _LOGGING_DICT_KEYS
            ):
                return True
    cur: Node | None = pair_node.parent
    while cur is not None:
        if cur.type == "assignment":
            target = field_text(cur, "left", src).lower()
            if "log" in target:
                return True
        elif cur.type == "pair":
            key_txt = quoted_field_text(cur, "key", src).lower()
            if "log" in key_txt:
                return True
        elif cur.type == "call":
            if callee_text(cur, src).split(".")[-1] == "dictConfig":
                return True
        cur = cur.parent
    return False


def _extract_dict_config_formats(
    ctx: _LogFileCtx,
    log_formats: list[LogFormat],
) -> None:
    for node in walk(ctx.tree.root_node):
        if node.type != "pair":
            continue
        key = quoted_field_text(node, "key", ctx.src)
        value_node = node.child_by_field_name("value")
        if key != "formatters" or value_node is None or value_node.type != "dictionary":
            continue
        if not _is_logging_dict_config(node, ctx.src):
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
                sub_key = quoted_field_text(sub_pair, "key", ctx.src)
                sub_value = sub_pair.child_by_field_name("value")
                if sub_key == "format" and sub_value is not None:
                    fmt_str = eval_string_expr(sub_value, ctx.src, ctx.consts)
                    if fmt_str:
                        log_formats.append(
                            LogFormat(
                                file=ctx.rel_path,
                                line=sub_pair.start_point[0] + 1,
                                format=fmt_str,
                            )
                        )


def _extract_dict_call_fields(
    call_node: Node, ctx: _LogFileCtx, scope: FunctionScope
) -> list[LogField] | None:
    if call_node.type != "call" or callee_text(call_node, ctx.src) != "dict":
        return None
    pos_args, kw_args = call_args(call_node)
    fields: list[LogField] = []
    if pos_args and pos_args[0].type == "dictionary":
        fields.extend(_extract_dict_fields(pos_args[0], ctx, scope))
    for kw_name, kw_val in kw_args.items():
        lineage = (
            _resolve_value_lineage(kw_val, ctx, scope)
            if kw_val.type in ("attribute", "identifier")
            else ""
        )
        fields.append(LogField(name=kw_name, from_=lineage))
    return fields


def _collect_dict_merge_operands(node: Node, src: bytes) -> list[Node] | None:
    cur = unwrap_parens(node)
    if cur is None or cur.type != "binary_operator":
        return None
    op = cur.child_by_field_name("operator")
    if op is None or node_text(op, src) != "|":
        return None
    operands: list[Node] = []
    stack: list[Node] = [cur]
    while stack:
        item = unwrap_parens(stack.pop())
        if item is None:
            continue
        if item.type == "binary_operator":
            item_op = item.child_by_field_name("operator")
            if item_op is not None and node_text(item_op, src) == "|":
                right_n = item.child_by_field_name("right")
                left_n = item.child_by_field_name("left")
                if right_n is not None:
                    stack.append(right_n)
                if left_n is not None:
                    stack.append(left_n)
                continue
        operands.append(item)
    return operands


def _extract_extra_var_fields(
    var_name: str,
    node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
    fields: list[LogField],
) -> None:
    for rhs in scope.var_exprs.get(var_name, []):
        if rhs.type == "dictionary":
            fields.extend(_extract_dict_fields(rhs, ctx, scope))
        elif (
            rhs.type == "binary_operator"
            and _collect_dict_merge_operands(rhs, ctx.src) is not None
        ):
            _collect_dict_or_var_fields(rhs, node, ctx, scope, fields)
        elif rhs.type == "call":
            dict_call_fields = _extract_dict_call_fields(rhs, ctx, scope)
            if dict_call_fields is not None:
                fields.extend(dict_call_fields)
                continue
            helper_ref = callee_text(rhs, ctx.src)
            helper_hit = ctx.index.resolve_from_map(
                ctx.rel_path, helper_ref, ctx.index.logs.helpers_by_file, ctx.imap
            )
            if helper_hit is not None:
                for tmpl in helper_hit[1]:
                    lineage = _resolve_column_lineage(tmpl.obj_hint, tmpl.attr_name, ctx, scope)
                    fields.append(LogField(name=tmpl.name, from_=lineage))
    scope_node = enclosing_scope_node(node) or ctx.tree.root_node
    for sub_node in walk_scope(scope_node):
        if sub_node.type == "assignment":
            left_node = sub_node.child_by_field_name("left")
            if left_node is not None and left_node.type == "subscript":
                sub_val = field_text(left_node, "value", ctx.src)
                subscript_node = left_node.child_by_field_name("subscript")
                if (
                    sub_val == var_name
                    and subscript_node is not None
                    and subscript_node.type == "string"
                ):
                    key_name = quoted_text(subscript_node, ctx.src)
                    if key_name and not any(f.name == key_name for f in fields):
                        right_node = sub_node.child_by_field_name("right")
                        lineage = (
                            _resolve_value_lineage(right_node, ctx, scope)
                            if right_node is not None
                            and right_node.type in ("attribute", "identifier")
                            else ""
                        )
                        fields.append(LogField(name=key_name, from_=lineage))


def _is_log_formatter_call(func_text: str, ctx: _LogFileCtx) -> bool:
    if resolve_imported_module(func_text, ctx.imap) == "logging.Formatter" and ctx.imap.has_package(
        "logging"
    ):
        return True
    if func_text == "Formatter" and ctx.imap.symbols.get("Formatter", ("", ""))[0] == "logging":
        return True
    if func_text.split(".")[-1] in ctx.index.logs.formatter_classes_by_file.get(ctx.rel_path, ()):
        return True
    target = ctx.index.resolve_dotted_target(
        ctx.rel_path,
        func_text,
        ctx.imap,
        predicate=lambda f, s: s in ctx.index.logs.formatter_classes_by_file.get(f, ()),
    )
    return target is not None


def _collect_dict_or_var_fields(
    arg_node: Node,
    node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
    fields: list[LogField],
    *,
    follow_splat: bool = False,
) -> bool:
    is_dynamic = arg_node.type != "none" and not (
        arg_node.type == "dictionary" and not arg_node.named_children
    )
    if arg_node.type == "dictionary":
        splat_vars: list[str] | None = [] if follow_splat else None
        fields.extend(_extract_dict_fields(arg_node, ctx, scope, splat_vars=splat_vars))
        if splat_vars:
            for splat_var in splat_vars:
                _extract_extra_var_fields(splat_var, node, ctx, scope, fields)
    elif arg_node.type == "call":
        dict_call_fields = _extract_dict_call_fields(arg_node, ctx, scope)
        if dict_call_fields is not None:
            fields.extend(dict_call_fields)
            if not dict_call_fields:
                is_dynamic = False
    elif arg_node.type == "binary_operator":
        operands = _collect_dict_merge_operands(arg_node, ctx.src)
        if operands is not None:
            any_dyn = False
            for op_node in operands:
                if _collect_dict_or_var_fields(
                    op_node, node, ctx, scope, fields, follow_splat=follow_splat
                ):
                    any_dyn = True
            is_dynamic = any_dyn
    elif arg_node.type == "identifier":
        _extract_extra_var_fields(node_text(arg_node, ctx.src), node, ctx, scope, fields)
    return is_dynamic


def _collect_extra_fields(
    extra_node: Node,
    node: Node,
    ctx: _LogFileCtx,
    scope: FunctionScope,
    fields: list[LogField],
) -> bool:
    has_dynamic_extra = _collect_dict_or_var_fields(
        extra_node, node, ctx, scope, fields, follow_splat=True
    )
    templates: list[LogFieldTemplate] | None = None
    if extra_node.type == "attribute":
        extra_obj = field_text(extra_node, "object", ctx.src).split(".")[-1]
        extra_cls = scope.except_types.get(extra_obj) or scope.param_types.get(extra_obj, "")
        if extra_cls:
            cls_hit = ctx.index.resolve_from_map(
                ctx.rel_path, extra_cls, ctx.index.logs.class_extra_fields_by_file, ctx.imap
            )
            if cls_hit is not None:
                templates = cls_hit[1]
    elif extra_node.type == "call":
        helper_ref = callee_text(extra_node, ctx.src)
        helper_hit = ctx.index.resolve_from_map(
            ctx.rel_path, helper_ref, ctx.index.logs.helpers_by_file, ctx.imap
        )
        if helper_hit is not None:
            templates = helper_hit[1]
    if templates:
        for tmpl in templates:
            lineage = _resolve_column_lineage(tmpl.obj_hint, tmpl.attr_name, ctx, scope)
            fields.append(LogField(name=tmpl.name, from_=lineage))
    return has_dynamic_extra


def _handle_formatter_call(
    node: Node,
    line: int,
    func_text: str,
    ctx: _LogFileCtx,
    log_formats: list[LogFormat],
) -> bool:
    if _is_log_formatter_call(func_text, ctx):
        pos_args, kw_args = call_args(node)
        fmt_node = pos_args[0] if pos_args else kw_args.get("fmt")
    elif (
        resolve_imported_module(func_text, ctx.imap) == "logging.basicConfig"
        and ctx.imap.has_package("logging")
    ):
        _, kw_args = call_args(node)
        fmt_node = kw_args.get("format")
    else:
        return False

    if fmt_node is not None:
        scope = ctx.scopes.get(node)
        fmt_str = eval_string_expr(fmt_node, ctx.src, ChainMap(scope.var_strings, ctx.consts))
        if fmt_str:
            log_formats.append(LogFormat(file=ctx.rel_path, line=line, format=fmt_str))
    return True


def _describe_dynamic_extra(extra_node: Node, src: bytes) -> str:
    return describe_dynamic_expr(
        extra_node,
        src,
        subject="Log extra dict",
        var_prefix="comes from dynamic variable",
        attr_prefix="read from attribute",
        fallback="Log extra dict is dynamic",
    )


def _handle_log_call(
    node: Node,
    line: int,
    func_node: Node,
    ctx: _LogFileCtx,
    log_writes: list[LogWrite],
    unresolved: list[UnresolvedItem],
) -> None:
    attr = field_text(func_node, "attribute", ctx.src)
    if attr not in _LOG_LEVELS:
        return
    obj_node = func_node.child_by_field_name("object")
    obj_text = node_text(obj_node, ctx.src)
    scope = ctx.scopes.get(node)
    pos_args, kw_args = call_args(node)
    if obj_node is not None and obj_node.type == "call":
        is_bound_logger, bound_fields = _extract_inline_bind_fields(obj_node, node, ctx, scope)
    else:
        is_bound_logger, bound_fields = _get_bound_log_fields(obj_text, node, ctx, scope)
    if not _is_logger_receiver(obj_text, is_bound_logger, ctx, scope):
        return

    fields: list[LogField] = list(bound_fields)
    has_dynamic_extra = (
        _collect_extra_fields(kw_args["extra"], node, ctx, scope, fields)
        if "extra" in kw_args
        else False
    )
    has_dynamic_json = False
    json_payload_node: Node | None = None
    msg_arg = (
        (pos_args[1] if len(pos_args) >= 2 else kw_args.get("msg"))
        if attr == "log"
        else (pos_args[0] if pos_args else kw_args.get("msg"))
    )
    if msg_arg is not None:
        if msg_arg.type == "call" and callee_text(msg_arg, ctx.src).endswith("dumps"):
            json_pos_args, _ = call_args(msg_arg)
            if json_pos_args:
                json_payload_node = json_pos_args[0]
                json_fields: list[LogField] = []
                has_dynamic_json = _collect_dict_or_var_fields(
                    json_payload_node, node, ctx, scope, json_fields
                )
                seen_names = {f.name for f in fields}
                fields.extend(f for f in json_fields if f.name not in seen_names)

    # Structured loggers (structlog, loguru) accept arbitrary event fields as kwargs
    for kw_name, kw_val in kw_args.items():
        if kw_name not in _STDLIB_LOG_KWARGS and not (attr == "log" and kw_name == "level"):
            lineage = _resolve_value_lineage(kw_val, ctx, scope)
            fields.append(LogField(name=kw_name, from_=lineage))

    if fields:
        deduped: list[LogField] = []
        idx_by_name: dict[str, int] = {}
        for f in fields:
            if f.name not in idx_by_name:
                idx_by_name[f.name] = len(deduped)
                deduped.append(f)
            elif not deduped[idx_by_name[f.name]].from_ and f.from_:
                deduped[idx_by_name[f.name]] = f
        func_name = enclosing_function(node, ctx.src)
        log_writes.append(
            LogWrite(file=ctx.rel_path, line=line, function=func_name, fields=deduped)
        )
    elif has_dynamic_extra:
        unresolved.append(
            UnresolvedItem(
                file=ctx.rel_path,
                line=line,
                kind="log_write",
                reason=_describe_dynamic_extra(kw_args["extra"], ctx.src),
            )
        )
    elif has_dynamic_json:
        payload_expr = node_text(json_payload_node, ctx.src) if json_payload_node else ""
        unresolved.append(
            UnresolvedItem(
                file=ctx.rel_path,
                line=line,
                kind="log_write",
                reason=f"JSON log payload comes from dynamic expression '{payload_expr}'",
            )
        )


def extract_logs(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
    *,
    imap: ImportMap | None = None,
    scopes: ScopeCache | None = None,
) -> tuple[list[LogWrite], list[LogFormat], list[UnresolvedItem]]:
    resolved_imap: ImportMap = imap or index.imports_by_file.get(rel_path) or ImportMap()
    consts: ChainMap[str, str] = index.resolve_consts_for_file(rel_path, resolved_imap)
    resolved_scopes = scopes if scopes is not None else ScopeCache(tree, src, consts)
    ctx = _LogFileCtx(
        rel_path=rel_path,
        tree=tree,
        src=src,
        imap=resolved_imap,
        index=index,
        consts=consts,
        scopes=resolved_scopes,
        has_log_ctx=_has_logging_context(rel_path, resolved_imap, index),
    )

    log_writes: list[LogWrite] = []
    log_formats: list[LogFormat] = []
    unresolved: list[UnresolvedItem] = []

    _extract_dict_config_formats(ctx, log_formats)

    for node in walk(tree.root_node):
        if node.type != "call":
            continue
        line = node.start_point[0] + 1
        func_node = node.child_by_field_name("function")
        func_text = node_text(func_node, src)
        if _handle_formatter_call(node, line, func_text, ctx, log_formats):
            continue
        if func_node is not None and func_node.type == "attribute":
            _handle_log_call(node, line, func_node, ctx, log_writes, unresolved)

    return log_writes, log_formats, unresolved
