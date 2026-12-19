"""Extract structured log writes and log format strings from Python ASTs."""

from collections import ChainMap
from dataclasses import dataclass, field

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    ScopeCache,
    call_args,
    callee_text,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    iter_dict_literal_entries,
    quoted_field_text,
    quoted_text,
    unwrap_parens,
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
from codefacts.schema import LogField, LogFormat, LogWrite, UnresolvedItem, dedupe_log_fields
from codefacts.ts_utils import (
    field_text,
    ident_tokens,
    node_text,
    walk,
)

_MAX_BIND_CHAIN_DEPTH = 32
_LOG_LEVELS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
_LOGGER_NAME_TOKENS = frozenset({"log", "logger", "slog", "loguru", "logging"})
_LOGGER_PARAM_TYPES = frozenset({"Logger", "BoundLogger", "FilteringBoundLogger", "LoggerAdapter"})
_STDLIB_LOG_KWARGS = frozenset({"extra", "exc_info", "stack_info", "stacklevel", "msg", "args"})
_LOGGING_DICT_KEYS = frozenset(
    {"version", "handlers", "loggers", "root", "disable_existing_loggers"}
)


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


def _describe_dynamic_extra(extra_node: Node, src: bytes) -> str:
    if extra_node.type == "identifier":
        return f"Log extra dict comes from dynamic variable '{node_text(extra_node, src)}'"
    if extra_node.type == "attribute":
        return f"Log extra dict read from attribute '{node_text(extra_node, src)}'"
    if extra_node.type == "call":
        return f"Log extra dict returned by '{callee_text(extra_node, src)}(...)'"
    return "Log extra dict is dynamic"


@dataclass(slots=True)
class _LogExtractor:
    rel_path: str
    tree: Tree
    src: bytes
    imap: ImportMap
    index: RepoIndex
    consts: ChainMap[str, str]
    scopes: ScopeCache
    has_log_ctx: bool
    log_writes: list[LogWrite] = field(default_factory=list)
    log_formats: list[LogFormat] = field(default_factory=list)
    unresolved: list[UnresolvedItem] = field(default_factory=list)

    def extract(self) -> tuple[list[LogWrite], list[LogFormat], list[UnresolvedItem]]:
        self._extract_dict_config_formats()
        for node in walk(self.tree.root_node):
            if node.type != "call":
                continue
            line = node.start_point[0] + 1
            func_node = node.child_by_field_name("function")
            func_text = node_text(func_node, self.src)
            if self._handle_formatter_call(node, line, func_text):
                continue
            if func_node is not None and func_node.type == "attribute":
                self._handle_log_call(node, line, func_node)
        return self.log_writes, self.log_formats, self.unresolved

    def _resolve_model_for_hint(
        self, obj_hint: str, scope: FunctionScope
    ) -> tuple[DjangoModelInfo | None, SqlAlchemyModelInfo | None]:
        model_name = scope.param_types.get(obj_hint, "")
        if model_name:
            dj = self.index.resolve_django_model(model_name, self.rel_path, self.imap)
            if dj is not None:
                return dj, None
            sa = self.index.resolve_sa_model(model_name, self.rel_path, self.imap)
            if sa is not None:
                return None, sa

        dj_guess = self.index.guess_django_model(obj_hint, self.rel_path, self.imap)
        if dj_guess is not None:
            return dj_guess, None
        sa_guess = self.index.guess_sa_model(obj_hint, self.rel_path, self.imap)
        if sa_guess is not None:
            return None, sa_guess
        return None, None

    def _resolve_column_lineage(
        self, obj_hint: str, attr_name: str, scope: FunctionScope
    ) -> str:
        if not obj_hint or not attr_name:
            return ""
        django_model, sa_model = self._resolve_model_for_hint(obj_hint, scope)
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

    def _resolve_value_lineage(self, value_node: Node, scope: FunctionScope) -> str:
        if value_node.type == "attribute":
            obj_hint = field_text(value_node, "object", self.src).split(".")[-1]
            attr_name = field_text(value_node, "attribute", self.src)
            return self._resolve_column_lineage(obj_hint, attr_name, scope)
        if value_node.type == "identifier":
            var_name = node_text(value_node, self.src)
            for rhs in reversed(scope.var_exprs.get(var_name, [])):
                if rhs.type == "attribute":
                    obj_hint = field_text(rhs, "object", self.src).split(".")[-1]
                    attr_name = field_text(rhs, "attribute", self.src)
                    lineage = self._resolve_column_lineage(obj_hint, attr_name, scope)
                    if lineage:
                        return lineage
        return ""

    def _is_logger_receiver(
        self, obj_text: str, is_bound_logger: bool, scope: FunctionScope
    ) -> bool:
        if is_bound_logger:
            return True
        resolved_obj = resolve_imported_module(obj_text, self.imap)
        if resolved_obj in LOGGER_IMPORT_MODULES:
            return self.imap.has_package(resolved_obj)
        if obj_text in self.index.logs.logger_vars_by_file.get(self.rel_path, ()):
            return True
        base_ident = obj_text.split(".")[0]
        mod, _orig = self.imap.symbols.get(base_ident, ("", ""))
        if any(mod == m or mod.startswith(m + ".") for m in LOGGER_IMPORT_MODULES):
            return True
        if scope.param_types.get(base_ident, "") in _LOGGER_PARAM_TYPES:
            return True
        for rhs in scope.var_exprs.get(obj_text, []):
            if rhs.type == "call":
                callee_ref = callee_text(rhs, self.src)
                callee_short = callee_ref.split(".")[-1]
                if callee_short in LOGGER_FACTORY_NAMES:
                    return True
                if (
                    self.index.logs.logger_factories_by_file
                    and self.index.resolve_in_keys(
                        self.rel_path,
                        callee_ref,
                        self.index.logs.logger_factories_by_file,
                        self.imap,
                    )
                    is not None
                ):
                    return True
        if obj_text in ("logger", "slog", "loguru", "self.logger", "self.log"):
            return True
        if not self.has_log_ctx:
            return False
        # Split into identifier words so unrelated names like "catalog" do not match "log".
        tokens = ident_tokens(obj_text)
        return any(tok in _LOGGER_NAME_TOKENS or tok.endswith("logger") for tok in tokens)

    def _extract_bind_call(
        self, call_node: Node, scope: FunctionScope
    ) -> tuple[Node | None, list[LogField]] | None:
        if call_node.type != "call" or not self.has_log_ctx:
            return None
        callee = call_node.child_by_field_name("function")
        if (
            callee is None
            or callee.type != "attribute"
            or field_text(callee, "attribute", self.src) != "bind"
        ):
            return None
        _, bind_kwargs = call_args(call_node)
        fields = [
            LogField(
                name=field_name,
                from_=self._resolve_value_lineage(field_value, scope),
            )
            for field_name, field_value in bind_kwargs.items()
        ]
        return callee.child_by_field_name("object"), fields

    def _is_logger_adapter_call(self, call_node: Node) -> bool:
        if call_node.type != "call":
            return False
        callee_name = callee_text(call_node, self.src)
        if resolve_imported_module(
            callee_name, self.imap
        ) == "logging.LoggerAdapter" and self.imap.has_package("logging"):
            return True
        return self.has_log_ctx and callee_name.split(".")[-1] == "LoggerAdapter"

    def _extract_logger_adapter_fields(
        self, call_node: Node, node: Node, scope: FunctionScope
    ) -> list[LogField] | None:
        if not self._is_logger_adapter_call(call_node):
            return None
        pos_args, kw_args = call_args(call_node)
        extra_node = pos_args[1] if len(pos_args) >= 2 else kw_args.get("extra")
        fields: list[LogField] = []
        if extra_node is not None:
            self._collect_extra_fields(extra_node, node, scope, fields)
        return fields

    def _get_bound_log_fields(
        self, obj_text: str, node: Node, scope: FunctionScope
    ) -> tuple[bool, list[LogField]]:
        bound_fields: list[LogField] = []
        is_bound = False
        for rhs in scope.var_exprs.get(obj_text, []):
            extracted = self._extract_bind_call(rhs, scope)
            if extracted is not None:
                is_bound = True
                bound_fields.extend(extracted[1])
                continue
            adapter_fields = self._extract_logger_adapter_fields(rhs, node, scope)
            if adapter_fields is not None:
                is_bound = True
                bound_fields.extend(adapter_fields)
        return is_bound, bound_fields

    def _extract_inline_bind_fields(
        self, obj_node: Node | None, node: Node, scope: FunctionScope
    ) -> tuple[bool, list[LogField]]:
        bound_fields: list[LogField] = []
        is_bound = False
        cur = obj_node
        for _ in range(_MAX_BIND_CHAIN_DEPTH):
            if cur is None:
                break
            extracted = self._extract_bind_call(cur, scope)
            if extracted is not None:
                is_bound = True
                next_obj, fields = extracted
                bound_fields.extend(fields)
                cur = next_obj
                continue
            if cur.type == "call" and self.has_log_ctx:
                callee = cur.child_by_field_name("function")
                if (
                    callee is not None
                    and callee.type == "attribute"
                    and field_text(callee, "attribute", self.src) in ("opt", "patch")
                ):
                    cur = callee.child_by_field_name("object")
                    continue
            break
        if cur is not None:
            adapter_fields = self._extract_logger_adapter_fields(cur, node, scope)
            if adapter_fields is not None:
                is_bound = True
                bound_fields = adapter_fields + bound_fields
            var_bound, var_fields = self._get_bound_log_fields(
                node_text(cur, self.src), node, scope
            )
            is_bound = is_bound or var_bound
            bound_fields = var_fields + bound_fields
        return is_bound, bound_fields

    def _extract_dict_fields(
        self,
        dict_node: Node,
        scope: FunctionScope,
        *,
        splat_vars: list[str] | None = None,
    ) -> list[LogField]:
        fields: list[LogField] = []
        for full_key, value_node in iter_dict_literal_entries(
            dict_node, self.src, splat_vars=splat_vars
        ):
            if value_node.type in ("attribute", "identifier"):
                lineage = self._resolve_value_lineage(value_node, scope)
                fields.append(LogField(name=full_key, from_=lineage))
            else:
                fields.append(LogField(name=full_key))
        return fields

    def _extract_dict_config_formats(self) -> None:
        for node in walk(self.tree.root_node):
            if node.type != "pair":
                continue
            key = quoted_field_text(node, "key", self.src)
            value_node = node.child_by_field_name("value")
            if key != "formatters" or value_node is None or value_node.type != "dictionary":
                continue
            if not _is_logging_dict_config(node, self.src):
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
                    sub_key = quoted_field_text(sub_pair, "key", self.src)
                    sub_value = sub_pair.child_by_field_name("value")
                    if sub_key == "format" and sub_value is not None:
                        fmt_str = eval_string_expr(sub_value, self.src, self.consts)
                        if fmt_str:
                            self.log_formats.append(
                                LogFormat(
                                    file=self.rel_path,
                                    line=sub_pair.start_point[0] + 1,
                                    format=fmt_str,
                                )
                            )

    def _extract_dict_call_fields(
        self, call_node: Node, scope: FunctionScope
    ) -> list[LogField] | None:
        if call_node.type != "call" or callee_text(call_node, self.src) != "dict":
            return None
        pos_args, kw_args = call_args(call_node)
        fields: list[LogField] = []
        if pos_args and pos_args[0].type == "dictionary":
            fields.extend(self._extract_dict_fields(pos_args[0], scope))
        for kw_name, kw_val in kw_args.items():
            lineage = (
                self._resolve_value_lineage(kw_val, scope)
                if kw_val.type in ("attribute", "identifier")
                else ""
            )
            fields.append(LogField(name=kw_name, from_=lineage))
        return fields

    def _extract_extra_var_fields(
        self, var_name: str, node: Node, scope: FunctionScope, fields: list[LogField]
    ) -> None:
        for rhs in scope.var_exprs.get(var_name, []):
            if rhs.type == "dictionary":
                fields.extend(self._extract_dict_fields(rhs, scope))
            elif (
                rhs.type == "binary_operator"
                and _collect_dict_merge_operands(rhs, self.src) is not None
            ):
                self._collect_dict_or_var_fields(rhs, node, scope, fields)
            elif rhs.type == "call":
                dict_call_fields = self._extract_dict_call_fields(rhs, scope)
                if dict_call_fields is not None:
                    fields.extend(dict_call_fields)
                    continue
                helper_ref = callee_text(rhs, self.src)
                helper_hit = self.index.resolve_from_map(
                    self.rel_path, helper_ref, self.index.logs.helpers_by_file, self.imap
                )
                if helper_hit is not None:
                    for tmpl in helper_hit[1]:
                        lineage = self._resolve_column_lineage(
                            tmpl.obj_hint, tmpl.attr_name, scope
                        )
                        fields.append(LogField(name=tmpl.name, from_=lineage))
        scope_node = enclosing_scope_node(node) or self.tree.root_node
        for sub_node in walk_scope(scope_node):
            if sub_node.type == "assignment":
                left_node = sub_node.child_by_field_name("left")
                if left_node is not None and left_node.type == "subscript":
                    sub_val = field_text(left_node, "value", self.src)
                    subscript_node = left_node.child_by_field_name("subscript")
                    if (
                        sub_val == var_name
                        and subscript_node is not None
                        and subscript_node.type == "string"
                    ):
                        key_name = quoted_text(subscript_node, self.src)
                        if key_name and not any(f.name == key_name for f in fields):
                            right_node = sub_node.child_by_field_name("right")
                            lineage = (
                                self._resolve_value_lineage(right_node, scope)
                                if right_node is not None
                                and right_node.type in ("attribute", "identifier")
                                else ""
                            )
                            fields.append(LogField(name=key_name, from_=lineage))

    def _is_log_formatter_call(self, func_text: str) -> bool:
        if resolve_imported_module(
            func_text, self.imap
        ) == "logging.Formatter" and self.imap.has_package("logging"):
            return True
        if func_text == "Formatter" and self.imap.symbols.get("Formatter", ("", ""))[0] == (
            "logging"
        ):
            return True
        if func_text.split(".")[-1] in self.index.logs.formatter_classes_by_file.get(
            self.rel_path, ()
        ):
            return True
        target = self.index.resolve_dotted_target(
            self.rel_path,
            func_text,
            self.imap,
            predicate=lambda f, s: s in self.index.logs.formatter_classes_by_file.get(f, ()),
        )
        return target is not None

    def _collect_dict_or_var_fields(
        self,
        arg_node: Node,
        node: Node,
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
            fields.extend(self._extract_dict_fields(arg_node, scope, splat_vars=splat_vars))
            if splat_vars:
                for splat_var in splat_vars:
                    self._extract_extra_var_fields(splat_var, node, scope, fields)
        elif arg_node.type == "call":
            dict_call_fields = self._extract_dict_call_fields(arg_node, scope)
            if dict_call_fields is not None:
                fields.extend(dict_call_fields)
                if not dict_call_fields:
                    is_dynamic = False
        elif arg_node.type == "binary_operator":
            operands = _collect_dict_merge_operands(arg_node, self.src)
            if operands is not None:
                any_dyn = False
                for op_node in operands:
                    if self._collect_dict_or_var_fields(
                        op_node, node, scope, fields, follow_splat=follow_splat
                    ):
                        any_dyn = True
                is_dynamic = any_dyn
        elif arg_node.type == "identifier":
            self._extract_extra_var_fields(node_text(arg_node, self.src), node, scope, fields)
        return is_dynamic

    def _collect_extra_fields(
        self, extra_node: Node, node: Node, scope: FunctionScope, fields: list[LogField]
    ) -> bool:
        has_dynamic_extra = self._collect_dict_or_var_fields(
            extra_node, node, scope, fields, follow_splat=True
        )
        templates: list[LogFieldTemplate] | None = None
        if extra_node.type == "attribute":
            extra_obj = field_text(extra_node, "object", self.src).split(".")[-1]
            extra_cls = scope.except_types.get(extra_obj) or scope.param_types.get(extra_obj, "")
            if extra_cls:
                cls_hit = self.index.resolve_from_map(
                    self.rel_path,
                    extra_cls,
                    self.index.logs.class_extra_fields_by_file,
                    self.imap,
                )
                if cls_hit is not None:
                    templates = cls_hit[1]
        elif extra_node.type == "call":
            helper_ref = callee_text(extra_node, self.src)
            helper_hit = self.index.resolve_from_map(
                self.rel_path, helper_ref, self.index.logs.helpers_by_file, self.imap
            )
            if helper_hit is not None:
                templates = helper_hit[1]
        if templates:
            for tmpl in templates:
                lineage = self._resolve_column_lineage(tmpl.obj_hint, tmpl.attr_name, scope)
                fields.append(LogField(name=tmpl.name, from_=lineage))
        return has_dynamic_extra

    def _handle_formatter_call(self, node: Node, line: int, func_text: str) -> bool:
        if self._is_log_formatter_call(func_text):
            pos_args, kw_args = call_args(node)
            fmt_node = pos_args[0] if pos_args else kw_args.get("fmt")
        elif resolve_imported_module(
            func_text, self.imap
        ) == "logging.basicConfig" and self.imap.has_package("logging"):
            _, kw_args = call_args(node)
            fmt_node = kw_args.get("format")
        else:
            return False

        if fmt_node is not None:
            scope = self.scopes.get(node)
            fmt_str = eval_string_expr(fmt_node, self.src, self.consts.new_child(scope.var_strings))
            if fmt_str:
                self.log_formats.append(LogFormat(file=self.rel_path, line=line, format=fmt_str))
        return True

    def _handle_log_call(self, node: Node, line: int, func_node: Node) -> None:
        attr = field_text(func_node, "attribute", self.src)
        if attr not in _LOG_LEVELS:
            return
        obj_node = func_node.child_by_field_name("object")
        obj_text = node_text(obj_node, self.src)
        scope = self.scopes.get(node)
        pos_args, kw_args = call_args(node)
        if obj_node is not None and obj_node.type == "call":
            is_bound_logger, bound_fields = self._extract_inline_bind_fields(obj_node, node, scope)
        else:
            is_bound_logger, bound_fields = self._get_bound_log_fields(obj_text, node, scope)
        if not self._is_logger_receiver(obj_text, is_bound_logger, scope):
            return

        fields: list[LogField] = list(bound_fields)
        has_dynamic_extra = (
            self._collect_extra_fields(kw_args["extra"], node, scope, fields)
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
            if msg_arg.type == "call" and callee_text(msg_arg, self.src).endswith("dumps"):
                json_pos_args, _ = call_args(msg_arg)
                if json_pos_args:
                    json_payload_node = json_pos_args[0]
                    json_fields: list[LogField] = []
                    has_dynamic_json = self._collect_dict_or_var_fields(
                        json_payload_node, node, scope, json_fields
                    )
                    seen_names = {f.name for f in fields}
                    fields.extend(f for f in json_fields if f.name not in seen_names)

        # Structured loggers (structlog, loguru) accept arbitrary event fields as kwargs
        for kw_name, kw_val in kw_args.items():
            if kw_name not in _STDLIB_LOG_KWARGS and not (attr == "log" and kw_name == "level"):
                lineage = self._resolve_value_lineage(kw_val, scope)
                fields.append(LogField(name=kw_name, from_=lineage))

        if fields:
            deduped = dedupe_log_fields(fields)
            func_name = enclosing_function(node, self.src)
            self.log_writes.append(
                LogWrite(file=self.rel_path, line=line, function=func_name, fields=deduped)
            )
        elif has_dynamic_extra:
            self.unresolved.append(
                UnresolvedItem(
                    file=self.rel_path,
                    line=line,
                    kind="log_write",
                    reason=_describe_dynamic_extra(kw_args["extra"], self.src),
                )
            )
        elif has_dynamic_json:
            payload_expr = node_text(json_payload_node, self.src) if json_payload_node else ""
            self.unresolved.append(
                UnresolvedItem(
                    file=self.rel_path,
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
    extractor = _LogExtractor(
        rel_path=rel_path,
        tree=tree,
        src=src,
        imap=resolved_imap,
        index=index,
        consts=consts,
        scopes=resolved_scopes,
        has_log_ctx=_has_logging_context(rel_path, resolved_imap, index),
    )
    return extractor.extract()
