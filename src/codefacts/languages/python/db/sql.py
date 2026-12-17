"""Raw SQL expression resolution and sqlglot delegation for Python DB extractors."""

import re
from collections import ChainMap

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    call_args,
    callee_text,
    eval_string_expr,
    is_fstring,
    node_text,
)
from codefacts.languages.python.db.common import DbCallContext
from codefacts.sql_extract import extract_sql_facts


def describe_unresolved_sql(expr_node: Node, call: DbCallContext, *, label: str = "SQL") -> str:
    if expr_node.type == "identifier":
        return f"Dynamic {label} from variable/parameter '{node_text(expr_node, call.src)}'"
    if expr_node.type == "attribute":
        return f"Dynamic {label} from attribute '{node_text(expr_node, call.src)}'"
    if expr_node.type == "call":
        return f"Dynamic {label} returned by '{callee_text(expr_node, call.src)}(...)'"
    return f"Dynamic {label} expression"


def resolve_sql_expr(node: Node, call: DbCallContext, *, depth: int = 0) -> str | None:
    """Resolve a SQL string expression across constants, locals, f-strings, and sql_builders."""
    # Cap recursion depth to avoid cycles in self-referential local assignments.
    if depth > 4:
        return None
    lookup = ChainMap(call.scope.var_strings, dict(call.consts))
    static_val = eval_string_expr(node, call.src, lookup)
    if static_val is not None:
        return static_val
    if node.type == "identifier":
        var_name = node_text(node, call.src)
        augments = call.scope.var_augments.get(var_name, [])
        for rhs in reversed(call.scope.var_exprs.get(var_name, [])):
            base_res = resolve_sql_expr(rhs, call, depth=depth + 1)
            if base_res is None:
                continue
            if not augments:
                return base_res
            sql_parts = [base_res]
            for aug_node in augments:
                aug_res = resolve_sql_expr(aug_node, call, depth=depth + 1)
                if aug_res is not None:
                    sql_parts.append(aug_res)
            return "".join(sql_parts)
        return None
    if is_fstring(node):
        parts: list[str] = []
        for ch in node.children:
            if ch.type == "string_content":
                parts.append(node_text(ch, call.src))
            elif ch.type == "interpolation":
                preceding = "".join(parts)
                if preceding.endswith(("'", '"')):
                    parts.append("__param__")
                    continue
                expr = ch.child_by_field_name("expression")
                static_val = eval_string_expr(expr, call.src, lookup)
                if static_val and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", static_val):
                    parts.append(static_val)
                else:
                    # Use a bind-parameter token rather than a string literal so sqlglot
                    # preserves valid SQL structure without emitting synthetic conditions
                    parts.append(":__param__")
        return "".join(parts)
    if node.type == "call":
        fn_ref = callee_text(node, call.src)
        fn_short = fn_ref.split(".")[-1]
        if call.rel_path:
            builder_hit = call.index.resolve_from_map(
                call.rel_path, fn_ref, call.index.orm.sql_builders_by_file, call.imap
            )
            if builder_hit is not None:
                return builder_hit[1]
        if fn_short == "text":
            pos, _ = call_args(node)
            if pos:
                return resolve_sql_expr(pos[0], call, depth=depth + 1)
    return None


def extract_sql(sql_text: str, call: DbCallContext) -> None:
    """Parse a SQL query with sqlglot and emit per-table DbAccess facts."""
    accesses, unresolved = extract_sql_facts(
        sql_text, file=call.rel_path, line=call.line, function=call.fn, ctx=call.ctx
    )
    call.accesses.extend(accesses)
    call.unresolved.extend(unresolved)
