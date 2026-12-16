"""Python log_writes and log_formats extractor."""

from __future__ import annotations

from collections import ChainMap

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
_STDLIB_LOG_KWARGS = frozenset({"extra", "exc_info", "stack_info", "stacklevel", "msg", "args"})


class _LogExtractor:
    def __init__(self, rel_path: str, tree: Tree, src: bytes, index: RepoIndex) -> None:
        self.rel_path = rel_path
        self.tree = tree
        self.src = src
        self.index = index
        self.imap: ImportMap = index.imports_by_file.get(rel_path) or ImportMap()
        self.consts: ChainMap[str, str] = index.resolve_consts_for_file(rel_path, self.imap)
        self.scopes = ScopeCache(tree, src, self.consts)
        self.has_log_ctx = self._has_logging_context()
        self.log_writes: list[LogWrite] = []
        self.log_formats: list[LogFormat] = []
        self.unresolved: list[UnresolvedItem] = []

    def run(self) -> tuple[list[LogWrite], list[LogFormat], list[UnresolvedItem]]:
        self._extract_dict_config_formats()

        for node in walk(self.tree.root_node):
            if node.type != "call":
                continue
            line = node.start_point[0] + 1
            func_node = node.child_by_field_name("function")
            func_text = node_text(func_node, self.src)

            if self._extract_formatter_call(node, func_text, line):
                continue

            if func_node is None or func_node.type != "attribute":
                continue
            attr = node_text(func_node.child_by_field_name("attribute"), self.src)
            if attr not in _LOG_LEVELS:
                continue
            obj_node = func_node.child_by_field_name("object")
            obj_text = node_text(obj_node, self.src)
            scope = self.scopes.get(node)
            pos_args, kw_args = call_args(node)
            if obj_node is not None and obj_node.type == "call":
                is_bound_logger, bound_fields = self._extract_inline_bind_fields(obj_node, scope)
            else:
                is_bound_logger, bound_fields = self._get_bound_log_fields(obj_text, scope)
            if not self._is_logger_receiver(obj_text, is_bound_logger, scope):
                continue

            fields: list[LogField] = list(bound_fields)
            has_dynamic_extra = (
                self._collect_extra_fields(kw_args["extra"], node, scope, fields)
                if "extra" in kw_args
                else False
            )
            has_dynamic_json = (
                self._collect_json_dump_fields(pos_args, node, scope, fields)
                if not fields
                else False
            )

            # Structured loggers (structlog, loguru) accept arbitrary event fields as kwargs.
            for kw_name, kw_val in kw_args.items():
                if kw_name not in _STDLIB_LOG_KWARGS:
                    lineage = self._resolve_value_lineage(kw_val, scope)
                    fields.append(LogField(name=kw_name, from_=lineage))
            if fields:
                func_name = enclosing_function(node, self.src)
                self.log_writes.append(
                    LogWrite(file=self.rel_path, line=line, function=func_name, fields=fields)
                )
            elif has_dynamic_extra:
                self.unresolved.append(
                    UnresolvedItem(
                        file=self.rel_path,
                        line=line,
                        kind="log_write",
                        reason="Dynamic log extra argument could not be resolved statically",
                    )
                )
            elif has_dynamic_json:
                self.unresolved.append(
                    UnresolvedItem(
                        file=self.rel_path,
                        line=line,
                        kind="log_write",
                        reason="Dynamic json.dumps log payload could not be resolved statically",
                    )
                )

        return self.log_writes, self.log_formats, self.unresolved

    def _has_logging_context(self) -> bool:
        if any(self.imap.has_package(m) for m in _LOGGER_IMPORT_MODS):
            return True
        if self.index.logger_vars_by_file.get(self.rel_path):
            return True
        if self.index.logger_factories_by_file:
            for local_name in self.imap.symbols:
                if (
                    self.index.resolve_from_map(
                        self.rel_path, local_name, self.index.logger_factories_by_file, self.imap
                    )
                    is not None
                ):
                    return True
        return False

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

        normalized_hint = obj_hint.replace("_", "").lower()
        scoped_dj = self.index.get_scoped_django_models(self.rel_path, self.imap)
        for cand_name, dj_info in scoped_dj.items():
            if cand_name.lower() == normalized_hint:
                return dj_info, None
        scoped_sa = self.index.get_scoped_sa_models(self.rel_path, self.imap)
        for cand_name, sa_info in scoped_sa.items():
            if cand_name.lower() == normalized_hint:
                return None, sa_info

        for cand_name, dj_cands in self.index.django_models_by_name.items():
            if cand_name.lower() == normalized_hint and len(dj_cands) == 1:
                return dj_cands[0], None
        for cand_name, sa_cands in self.index.sa_models_by_name.items():
            if cand_name.lower() == normalized_hint and len(sa_cands) == 1:
                return None, sa_cands[0]
        return None, None

    def _resolve_column_lineage(
        self, obj_hint: str, attr_name: str, scope: FunctionScope
    ) -> str:
        """Resolve `obj.attr` to `schema.table.column` if obj maps to a known ORM model."""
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

    def _resolve_attr_node_lineage(self, attr_node: Node, scope: FunctionScope) -> str:
        obj_hint = node_text(attr_node.child_by_field_name("object"), self.src).split(".")[-1]
        attr_name = node_text(attr_node.child_by_field_name("attribute"), self.src)
        return self._resolve_column_lineage(obj_hint, attr_name, scope)

    def _resolve_value_lineage(self, value_node: Node, scope: FunctionScope) -> str:
        if value_node.type == "attribute":
            return self._resolve_attr_node_lineage(value_node, scope)
        if value_node.type == "identifier":
            var_name = node_text(value_node, self.src)
            for rhs in reversed(scope.var_exprs.get(var_name, [])):
                if rhs.type == "attribute":
                    lineage = self._resolve_attr_node_lineage(rhs, scope)
                    if lineage:
                        return lineage
        return ""

    def _is_logger_receiver(
        self, obj_text: str, is_bound_logger: bool, scope: FunctionScope
    ) -> bool:
        if is_bound_logger:
            return True
        if obj_text == "logging":
            return self.imap.has_package("logging")
        if obj_text in self.index.logger_vars_by_file.get(self.rel_path, ()):
            return True
        base_ident = obj_text.split(".")[0]
        mod, _orig = self.imap.symbols.get(base_ident, ("", ""))
        if any(mod == m or mod.startswith(m + ".") for m in _LOGGER_IMPORT_MODS):
            return True
        if scope.param_types.get(base_ident, "") in _LOGGER_PARAM_TYPES:
            return True
        for rhs in scope.var_exprs.get(obj_text, []):
            if rhs.type == "call":
                callee_ref = node_text(rhs.child_by_field_name("function"), self.src)
                callee_short = callee_ref.split(".")[-1]
                if callee_short in _LOGGER_FACTORIES:
                    return True
                if (
                    self.index.logger_factories_by_file
                    and self.index.resolve_from_map(
                        self.rel_path, callee_ref, self.index.logger_factories_by_file, self.imap
                    )
                    is not None
                ):
                    return True
        if obj_text in ("logger", "slog", "loguru", "self.logger", "self.log"):
            return True
        if not self.has_log_ctx:
            return False
        # match whole tokens so words like "catalog" or "dialog" aren't treated as loggers
        tokens = ident_tokens(obj_text)
        return any(tok in _LOGGER_NAME_TOKENS or tok.endswith("logger") for tok in tokens)

    def _get_bound_log_fields(
        self, obj_text: str, scope: FunctionScope
    ) -> tuple[bool, list[LogField]]:
        bound_fields: list[LogField] = []
        is_bound = False
        allow_bind = (
            self.has_log_ctx
            or self.imap.has_package("structlog")
            or self.imap.has_package("loguru")
        )
        for rhs in scope.var_exprs.get(obj_text, []):
            if rhs.type == "call":
                callee = rhs.child_by_field_name("function")
                if (
                    callee is not None
                    and callee.type == "attribute"
                    and node_text(callee.child_by_field_name("attribute"), self.src) == "bind"
                    and allow_bind
                ):
                    is_bound = True
                    _, bind_kwargs = call_args(rhs)
                    for field_name, field_value in bind_kwargs.items():
                        lineage = self._resolve_value_lineage(field_value, scope)
                        bound_fields.append(LogField(name=field_name, from_=lineage))
        return is_bound, bound_fields

    def _extract_inline_bind_fields(
        self, obj_node: Node | None, scope: FunctionScope
    ) -> tuple[bool, list[LogField]]:
        bound_fields: list[LogField] = []
        is_bound = False
        cur = obj_node
        allow_bind = (
            self.has_log_ctx
            or self.imap.has_package("structlog")
            or self.imap.has_package("loguru")
        )
        while cur is not None and cur.type == "call":
            callee = cur.child_by_field_name("function")
            if (
                callee is not None
                and callee.type == "attribute"
                and node_text(callee.child_by_field_name("attribute"), self.src) == "bind"
                and allow_bind
            ):
                is_bound = True
                _, bind_kwargs = call_args(cur)
                for field_name, field_value in bind_kwargs.items():
                    lineage = self._resolve_value_lineage(field_value, scope)
                    bound_fields.append(LogField(name=field_name, from_=lineage))
                cur = callee.child_by_field_name("object")
                continue
            break
        if cur is not None:
            var_bound, var_fields = self._get_bound_log_fields(node_text(cur, self.src), scope)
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
            key = strip_quotes(node_text(node.child_by_field_name("key"), self.src))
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
                    sub_key = strip_quotes(node_text(sub_pair.child_by_field_name("key"), self.src))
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

    def _extract_extra_var_fields(
        self,
        var_name: str,
        node: Node,
        scope: FunctionScope,
        fields: list[LogField],
    ) -> None:
        for rhs in scope.var_exprs.get(var_name, []):
            if rhs.type == "dictionary":
                fields.extend(self._extract_dict_fields(rhs, scope))
            elif rhs.type == "call":
                helper_ref = node_text(rhs.child_by_field_name("function"), self.src)
                helper_hit = self.index.resolve_from_map(
                    self.rel_path, helper_ref, self.index.log_helpers_by_file, self.imap
                )
                if helper_hit is not None:
                    self._append_template_fields(helper_hit[1], scope, fields)
        scope_node = enclosing_scope_node(node) or self.tree.root_node
        for sub_node in walk(scope_node):
            if sub_node.type == "assignment":
                left_node = sub_node.child_by_field_name("left")
                if left_node is not None and left_node.type == "subscript":
                    sub_val = node_text(left_node.child_by_field_name("value"), self.src)
                    subscript_node = left_node.child_by_field_name("subscript")
                    if (
                        sub_val == var_name
                        and subscript_node is not None
                        and subscript_node.type == "string"
                    ):
                        key_name = strip_quotes(node_text(subscript_node, self.src))
                        if key_name and not any(f.name == key_name for f in fields):
                            fields.append(LogField(name=key_name))

    def _is_log_formatter_call(self, func_text: str) -> bool:
        if func_text == "logging.Formatter" and self.imap.has_package("logging"):
            return True
        if (
            func_text == "Formatter"
            and self.imap.symbols.get("Formatter", ("", ""))[0] == "logging"
        ):
            return True
        if func_text.split(".")[-1] in self.index.formatter_classes_by_file.get(self.rel_path, ()):
            return True
        target = self.index.resolve_dotted_target(
            self.rel_path,
            func_text,
            self.imap,
            predicate=lambda f, s: s in self.index.formatter_classes_by_file.get(f, ()),
        )
        return target is not None

    def _extract_formatter_call(self, node: Node, func_text: str, line: int) -> bool:
        if self._is_log_formatter_call(func_text):
            pos_args, kw_args = call_args(node)
            scope = self.scopes.get(node)
            fmt_node = pos_args[0] if pos_args else kw_args.get("fmt")
            if fmt_node is not None:
                fmt_str = eval_string_expr(
                    fmt_node, self.src, ChainMap(scope.var_strings, self.consts)
                )
                if fmt_str:
                    self.log_formats.append(
                        LogFormat(file=self.rel_path, line=line, format=fmt_str)
                    )
            return True
        if func_text == "logging.basicConfig" and self.imap.has_package("logging"):
            _pos_args, kw_args = call_args(node)
            if "format" in kw_args:
                scope = self.scopes.get(node)
                fmt_str = eval_string_expr(
                    kw_args["format"], self.src, ChainMap(scope.var_strings, self.consts)
                )
                if fmt_str:
                    self.log_formats.append(
                        LogFormat(file=self.rel_path, line=line, format=fmt_str)
                    )
            return True
        return False

    def _append_template_fields(
        self,
        templates: list[LogFieldTemplate],
        scope: FunctionScope,
        fields: list[LogField],
    ) -> None:
        for field_template in templates:
            lineage = self._resolve_column_lineage(
                field_template.obj_hint, field_template.attr_name, scope
            )
            fields.append(LogField(name=field_template.name, from_=lineage))

    def _collect_extra_fields(
        self,
        extra_node: Node,
        node: Node,
        scope: FunctionScope,
        fields: list[LogField],
    ) -> bool:
        has_dynamic_extra = extra_node.type != "none" and not (
            extra_node.type == "dictionary" and not extra_node.named_children
        )
        if extra_node.type == "dictionary":
            splat_vars: list[str] = []
            fields.extend(self._extract_dict_fields(extra_node, scope, splat_vars=splat_vars))
            for splat_var in splat_vars:
                self._extract_extra_var_fields(splat_var, node, scope, fields)
        elif extra_node.type == "identifier":
            self._extract_extra_var_fields(node_text(extra_node, self.src), node, scope, fields)
        elif extra_node.type == "attribute":
            extra_obj = node_text(extra_node.child_by_field_name("object"), self.src).split(".")[-1]
            extra_cls = scope.except_types.get(extra_obj) or scope.param_types.get(extra_obj, "")
            if extra_cls:
                cls_hit = self.index.resolve_from_map(
                    self.rel_path, extra_cls, self.index.class_extra_fields_by_file, self.imap
                )
                if cls_hit is not None:
                    self._append_template_fields(cls_hit[1], scope, fields)
        elif extra_node.type == "call":
            helper_ref = node_text(extra_node.child_by_field_name("function"), self.src)
            helper_hit = self.index.resolve_from_map(
                self.rel_path, helper_ref, self.index.log_helpers_by_file, self.imap
            )
            if helper_hit is not None:
                self._append_template_fields(helper_hit[1], scope, fields)
        return has_dynamic_extra

    def _collect_json_dump_fields(
        self,
        pos_args: list[Node],
        node: Node,
        scope: FunctionScope,
        fields: list[LogField],
    ) -> bool:
        if not pos_args:
            return False
        first_arg = pos_args[0]
        if first_arg.type != "call" or not node_text(
            first_arg.child_by_field_name("function"), self.src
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
            fields.extend(self._extract_dict_fields(json_arg, scope))
        elif json_arg.type == "identifier":
            self._extract_extra_var_fields(node_text(json_arg, self.src), node, scope, fields)
        return has_dynamic_json


def extract_logs(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
) -> tuple[list[LogWrite], list[LogFormat], list[UnresolvedItem]]:
    """Extract log_writes, log_formats, and log_write unresolved items from a Python file."""
    return _LogExtractor(rel_path, tree, src, index).run()
