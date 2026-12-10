"""Deterministic Python static analyzer using Tree-sitter and sqlglot."""
from __future__ import annotations

import re
from pathlib import Path

import sqlglot
import tree_sitter_python as tspython
from sqlglot import exp as sql_exp
from tree_sitter import Language, Node, Parser

from codefacts.analyzer import AnalyzerContext, FileFacts
from codefacts.schema import (
    ConfigRead,
    DbAccess,
    LogField,
    LogFormat,
    LogWrite,
    OutboundCall,
    UnresolvedItem,
)

PY_LANGUAGE = Language(tspython.language())

_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "request"})
_HTTP_CLIENTS = frozenset({"requests", "httpx", "aiohttp"})
_LOG_LEVELS = frozenset({"debug", "info", "warning", "warn", "error", "critical", "exception"})
_DJANGO_READ_OPS = frozenset({
    "get", "filter", "exclude", "all", "first", "last", "exists", "count",
    "values", "values_list", "only", "defer", "select_related", "prefetch_related",
    "aggregate", "annotate", "in_bulk",
})
_DJANGO_WRITE_OPS = frozenset({
    "create", "bulk_create", "update", "bulk_update", "delete", "save",
})
_DJANGO_BOTH_OPS = frozenset({"get_or_create", "update_or_create"})
_SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", re.IGNORECASE)


def _node_text(node: Node | None, src: bytes) -> str:
    if node is None:
        return ""
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def _strip_quotes(text: str) -> str:
    s = text.strip()
    for prefix in ("f", "r", "b", "u", "fr", "rf", "br", "rb"):
        if s.lower().startswith(prefix) and len(s) > len(prefix) and s[len(prefix)] in ('"', "'"):
            s = s[len(prefix) :]
            break
    if (s.startswith('"""') and s.endswith('"""')) or (s.startswith("'''") and s.endswith("'''")):
        return s[3:-3]
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _enclosing_function(node: Node, src: bytes) -> str:
    parts: list[str] = []
    cur: Node | None = node.parent
    while cur is not None:
        if cur.type == "function_definition":
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                parts.append(_node_text(name_node, src))
        elif cur.type == "class_definition":
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                parts.append(_node_text(name_node, src))
        cur = cur.parent
    if not parts:
        return "<module>"
    parts.reverse()
    return ".".join(parts)


def _walk(node: Node) -> list[Node]:
    out: list[Node] = []
    stack: list[Node] = [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        for child in reversed(cur.children):
            stack.append(child)
    return out


def _call_args(call_node: Node) -> tuple[list[Node], dict[str, Node]]:
    args_node = call_node.child_by_field_name("arguments")
    pos: list[Node] = []
    kw: dict[str, Node] = {}
    if args_node is None:
        return pos, kw
    for child in args_node.named_children:
        if child.type == "keyword_argument":
            k = child.child_by_field_name("name")
            v = child.child_by_field_name("value")
            if k is not None and v is not None:
                kw[k.text.decode("utf-8", errors="ignore") if k.text else ""] = v
        elif child.type != "comment":
            pos.append(child)
    return pos, kw


def _split_url(raw: str, config_names: set[str]) -> tuple[str, str]:
    cleaned = raw.split("?", 1)[0].strip()
    if not cleaned:
        return "", ""
    # Check if URL starts with {VAR} or VAR
    m = re.match(r"^\{([A-Za-z_][A-Za-z0-9_]*)\}(.*)$", cleaned)
    if m and m.group(1) in config_names:
        return m.group(1), m.group(2) or "/"
    if cleaned in config_names:
        return cleaned, "/"
    return "", cleaned


def _resolve_expr(
    node: Node | None,
    src: bytes,
    local_vars: dict[str, str],
    config_names: set[str],
) -> tuple[str, str] | None:
    """Resolve an expression to (base, path), or None if dynamic/unresolved."""
    if node is None:
        return None
    if node.type == "string":
        # Handle f-string with interpolations or plain string
        has_interp = any(c.type == "interpolation" for c in node.children)
        if not has_interp:
            return _split_url(_strip_quotes(_node_text(node, src)), config_names)
        parts: list[str] = []
        base_found = ""
        for child in node.children:
            if child.type == "string_content":
                parts.append(_node_text(child, src))
            elif child.type == "interpolation":
                expr = child.child_by_field_name("expression")
                if expr is not None and expr.type == "identifier":
                    ident = _node_text(expr, src)
                    if ident in config_names and not parts:
                        base_found = ident
                    elif ident in local_vars:
                        parts.append(local_vars[ident])
                    else:
                        parts.append(f"{{{ident}}}")
                else:
                    return None
        joined = "".join(parts).split("?", 1)[0]
        if base_found:
            return base_found, joined or "/"
        return _split_url(joined, config_names)
    if node.type == "identifier":
        ident = _node_text(node, src)
        if ident in config_names:
            return ident, "/"
        if ident in local_vars:
            return _split_url(local_vars[ident], config_names)
        return None
    if node.type == "binary_operator":
        op = node.child_by_field_name("operator")
        if op is not None and _node_text(op, src) == "+":
            left = _resolve_expr(node.child_by_field_name("left"), src, local_vars, config_names)
            right = _resolve_expr(node.child_by_field_name("right"), src, local_vars, config_names)
            if left is not None and right is not None:
                base = left[0] or right[0]
                path = (left[1].rstrip("/") if left[1] != "/" else "") + right[1]
                return base, path.split("?", 1)[0]
    return None


class PythonAnalyzer:
    """Two-pass deterministic Python analyzer."""

    suffixes: frozenset[str] = frozenset({".py"})

    def __init__(self) -> None:
        self._parser = Parser(PY_LANGUAGE)
        self._model_tables: dict[str, str] = {}
        self._config_names: set[str] = set()

    def _resolve_table(self, raw_table: str, ctx: AnalyzerContext) -> str:
        if not ctx.tables:
            return raw_table
        if raw_table in ctx.tables:
            return raw_table
        suffix = f".{raw_table.split('.')[-1]}"
        for t in ctx.tables:
            if t.endswith(suffix):
                return t
        return raw_table

    def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None:
        """Pass 1: index ORM models -> table names and config variable names."""
        self._model_tables.clear()
        self._config_names.clear()

        for rel_path, abs_path, _ in files:
            src = abs_path.read_bytes()
            tree = self._parser.parse(src)
            app_label = Path(rel_path).parent.name

            for node in _walk(tree.root_node):
                if node.type == "class_definition":
                    cls_name_node = node.child_by_field_name("name")
                    if cls_name_node is None:
                        continue
                    cls_name = _node_text(cls_name_node, src)
                    super_text = _node_text(node.child_by_field_name("superclasses"), src)
                    body = node.child_by_field_name("body")
                    explicit_table = ""
                    if body is not None:
                        for stmt in body.named_children:
                            if stmt.type == "expression_statement":
                                expr = stmt.named_children[0] if stmt.named_children else None
                                if expr is not None and expr.type == "assignment":
                                    left = _node_text(expr.child_by_field_name("left"), src)
                                    right = _node_text(expr.child_by_field_name("right"), src)
                                    if left == "__tablename__":
                                        explicit_table = _strip_quotes(right)
                    if explicit_table:
                        self._model_tables[cls_name] = self._resolve_table(explicit_table, ctx)
                    elif "Model" in super_text or "Base" in super_text:
                        guess = f"public.{app_label}_{_camel_to_snake(cls_name)}"
                        self._model_tables[cls_name] = self._resolve_table(guess, ctx)

                elif node.type == "assignment":
                    left = _node_text(node.child_by_field_name("left"), src)
                    right = _node_text(node.child_by_field_name("right"), src)
                    if any(
                        tok in right
                        for tok in ("os.getenv", "os.environ", "config(", "Config(")
                    ):
                        if left and left.isidentifier():
                            self._config_names.add(left)

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts:
        """Pass 2: extract config_reads, log_writes, log_formats, outbound_calls, db_accesses."""
        facts = FileFacts()
        src = abs_path.read_bytes()
        tree = self._parser.parse(src)

        local_vars: dict[str, str] = {}
        nodes = _walk(tree.root_node)

        # Collect simple local string assignments for URL/SQL resolution
        for node in nodes:
            if node.type == "assignment":
                left = node.child_by_field_name("left")
                right = node.child_by_field_name("right")
                if left is not None and left.type == "identifier" and right is not None:
                    if right.type == "string" and not any(
                        c.type == "interpolation" for c in right.children
                    ):
                        local_vars[_node_text(left, src)] = _strip_quotes(_node_text(right, src))

        for node in nodes:
            line = node.start_point[0] + 1
            if node.type == "subscript":
                val = _node_text(node.child_by_field_name("value"), src)
                if val == "os.environ":
                    sl = node.child_by_field_name("subscript")
                    var = _strip_quotes(_node_text(sl, src))
                    if var:
                        name = self._assigned_name(node, src) or var
                        facts.config_reads.append(
                            ConfigRead(
                                file=rel_path, line=line, name=name, variable=var, required=True
                            )
                        )
                continue

            if node.type != "call":
                continue

            func_node = node.child_by_field_name("function")
            func_text = _node_text(func_node, src)
            fn = _enclosing_function(node, src)
            pos, kw = _call_args(node)

            # 1. config_reads
            if func_text in ("os.getenv", "os.environ.get", "config"):
                if pos and pos[0].type == "string":
                    var = _strip_quotes(_node_text(pos[0], src))
                    default = ""
                    required = True
                    if len(pos) > 1:
                        default = _strip_quotes(_node_text(pos[1], src))
                        required = False
                    elif "default" in kw:
                        default = _strip_quotes(_node_text(kw["default"], src))
                        required = False
                    name = self._assigned_name(node, src) or var
                    facts.config_reads.append(
                        ConfigRead(
                            file=rel_path,
                            line=line,
                            name=name,
                            variable=var,
                            required=required,
                            default=default,
                        )
                    )
                continue

            # 2. log_formats
            if func_text in ("logging.Formatter", "Formatter"):
                if pos and pos[0].type == "string":
                    fmt_str = _strip_quotes(_node_text(pos[0], src))
                    facts.log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
                elif "fmt" in kw and kw["fmt"].type == "string":
                    fmt_str = _strip_quotes(_node_text(kw["fmt"], src))
                    facts.log_formats.append(LogFormat(file=rel_path, line=line, format=fmt_str))
                continue

            # 3. log_writes
            if func_node is not None and func_node.type == "attribute":
                attr = _node_text(func_node.child_by_field_name("attribute"), src)
                obj_text = _node_text(func_node.child_by_field_name("object"), src)
                if attr in _LOG_LEVELS and ("log" in obj_text.lower() or obj_text == "logging"):
                    fields: list[LogField] = []
                    if "extra" in kw and kw["extra"].type == "dictionary":
                        for pair in kw["extra"].named_children:
                            if pair.type == "pair":
                                k = _strip_quotes(_node_text(pair.child_by_field_name("key"), src))
                                if k:
                                    fields.append(LogField(name=k))
                    for k_name in kw:
                        if k_name not in ("extra", "exc_info", "stack_info", "stacklevel"):
                            fields.append(LogField(name=k_name))
                    if fields:
                        facts.log_writes.append(
                            LogWrite(file=rel_path, line=line, function=fn, fields=fields)
                        )
                    continue

                # 4. outbound_calls (HTTP)
                if attr in _HTTP_METHODS and (
                    obj_text in _HTTP_CLIENTS
                    or "session" in obj_text.lower()
                    or "client" in obj_text.lower()
                ):
                    method = attr.upper()
                    url_node = pos[0] if pos else kw.get("url")
                    if method == "REQUEST" and len(pos) >= 2:
                        method = _strip_quotes(_node_text(pos[0], src)).upper() or "GET"
                        url_node = pos[1]
                    resolved = _resolve_expr(url_node, src, local_vars, self._config_names)
                    if resolved is not None:
                        facts.outbound_calls.append(
                            OutboundCall(
                                file=rel_path,
                                line=line,
                                function=fn,
                                protocol="http",
                                method=method,
                                base=resolved[0],
                                path=resolved[1],
                            )
                        )
                    else:
                        facts.unresolved.append(
                            UnresolvedItem(
                                file=rel_path,
                                line=line,
                                kind="outbound_call",
                                reason="Dynamic URL expression could not be resolved statically",
                            )
                        )
                    continue

                # 5. db_accesses (Django ORM: Model.objects.<op>)
                if ".objects" in obj_text:
                    model_name = obj_text.split(".objects", 1)[0].split(".")[-1]
                    table = self._model_tables.get(
                        model_name, self._resolve_table(model_name.lower(), ctx)
                    )
                    filter_cols = sorted(kw.keys()) if attr in ("filter", "get", "exclude") else []
                    if attr in _DJANGO_READ_OPS:
                        facts.db_accesses.append(
                            DbAccess(
                                file=rel_path,
                                line=line,
                                function=fn,
                                op="read",
                                table=table,
                                filter_columns=filter_cols,
                            )
                        )
                    elif attr in _DJANGO_WRITE_OPS:
                        facts.db_accesses.append(
                            DbAccess(
                                file=rel_path,
                                line=line,
                                function=fn,
                                op="write",
                                table=table,
                                filter_columns=filter_cols,
                            )
                        )
                    elif attr in _DJANGO_BOTH_OPS:
                        facts.db_accesses.append(
                            DbAccess(
                                file=rel_path,
                                line=line,
                                function=fn,
                                op="read",
                                table=table,
                                filter_columns=filter_cols,
                            )
                        )
                        facts.db_accesses.append(
                            DbAccess(
                                file=rel_path, line=line, function=fn, op="write", table=table
                            )
                        )
                    continue

                # 6. raw SQL via cursor.execute(...) / session.execute(...)
                if attr in ("execute", "executemany") and pos and pos[0].type == "string":
                    sql_text = _strip_quotes(_node_text(pos[0], src))
                    if _SQL_KEYWORDS.search(sql_text):
                        self._extract_sql(sql_text, rel_path, line, fn, ctx, facts)

        return facts

    def _assigned_name(self, node: Node, src: bytes) -> str:
        cur: Node | None = node.parent
        if cur is not None and cur.type == "assignment":
            left = cur.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                return _node_text(left, src)
        return ""

    def _extract_sql(
        self,
        sql_text: str,
        rel_path: str,
        line: int,
        fn: str,
        ctx: AnalyzerContext,
        facts: FileFacts,
    ) -> None:
        try:
            parsed = sqlglot.parse_one(sql_text)
        except Exception:
            return
        if parsed is None:
            return
        op = "read" if isinstance(parsed, sql_exp.Select) else "write"
        for tbl in parsed.find_all(sql_exp.Table):
            t_name = self._resolve_table(tbl.name, ctx)
            if t_name:
                facts.db_accesses.append(
                    DbAccess(file=rel_path, line=line, function=fn, op=op, table=t_name)
                )
