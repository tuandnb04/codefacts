"""Raw SQL expression resolution and sqlglot-based table/column extraction."""

from __future__ import annotations

import re
from collections.abc import Mapping

import sqlglot
from sqlglot import exp as sql_exp
from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    call_args,
    eval_string_expr,
    node_text,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.schema import DbAccess, UnresolvedItem

SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|MERGE)\b", re.IGNORECASE)


def resolve_sql_expr(
    node: Node,
    src: bytes,
    scope: FunctionScope,
    consts: Mapping[str, str],
    index: RepoIndex,
    depth: int = 0,
) -> str | None:
    """Resolve a SQL string expression across constants, locals, f-strings, and sql_builders."""
    if depth > 4:
        return None
    sval = eval_string_expr(node, src, {**consts, **scope.var_strings})
    if sval is not None:
        return sval
    if node.type == "identifier":
        vname = node_text(node, src)
        for rhs in reversed(scope.var_exprs.get(vname, [])):
            res = resolve_sql_expr(rhs, src, scope, consts, index, depth=depth + 1)
            if res is not None:
                return res
        return None
    if node.type == "string" and any(c.type == "interpolation" for c in node.children):
        parts: list[str] = []
        for ch in node.children:
            if ch.type == "string_content":
                parts.append(node_text(ch, src))
            elif ch.type == "interpolation":
                parts.append("'__param__'")
        return "".join(parts)
    if node.type == "call":
        fn_name = node_text(node.child_by_field_name("function"), src).split(".")[-1]
        if fn_name in index.sql_builders:
            return index.sql_builders[fn_name]
        if fn_name == "text":
            pos, _ = call_args(node)
            if pos:
                return resolve_sql_expr(pos[0], src, scope, consts, index, depth=depth + 1)
    return None


def extract_sql(
    sql_text: str,
    rel_path: str,
    line: int,
    fn: str,
    ctx: AnalyzerContext,
    index: RepoIndex,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem],
) -> None:
    """Parse a SQL query with sqlglot and emit per-table DbAccess facts."""
    try:
        parsed = sqlglot.parse_one(sql_text, read="postgres")
    except Exception:
        try:
            parsed = sqlglot.parse_one(sql_text)
        except Exception:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="db_access",
                    reason="Unparseable SQL expression",
                )
            )
            return
    if parsed is None:
        return

    op = (
        "read"
        if isinstance(parsed, (sql_exp.Select, sql_exp.Union, sql_exp.Intersect, sql_exp.Except))
        else "write"
    )
    cte_names = {cte.alias_or_name for cte in parsed.find_all(sql_exp.CTE) if cte.alias_or_name}

    tables_in_query: list[tuple[str, str]] = []
    alias_to_table: dict[str, str] = {}
    for tbl in parsed.find_all(sql_exp.Table):
        if not tbl.name or tbl.name in cte_names:
            continue
        raw = f"{tbl.db}.{tbl.name}" if tbl.db else tbl.name
        t_name = index.resolve_table(raw, ctx)
        if t_name:
            tables_in_query.append((tbl.name, t_name))
            alias_to_table[tbl.name] = t_name
            if tbl.alias:
                alias_to_table[tbl.alias] = t_name

    if not tables_in_query:
        return

    single_tbl = tables_in_query[0][1] if len(tables_in_query) == 1 else ""
    per_tbl_fc: dict[str, list[str]] = {t: [] for _, t in tables_in_query}
    per_tbl_jc: dict[str, list[str]] = {t: [] for _, t in tables_in_query}
    per_tbl_cond: dict[str, list[str]] = {t: [] for _, t in tables_in_query}

    where = parsed.find(sql_exp.Where)
    if where is not None:
        for col in where.find_all(sql_exp.Column):
            if col.name:
                target_t = alias_to_table.get(col.table, "") if col.table else single_tbl
                if target_t in per_tbl_fc:
                    per_tbl_fc[target_t].append(col.name)
        for eq in where.find_all(sql_exp.EQ):
            if isinstance(eq.left, sql_exp.Column) and isinstance(
                eq.right, (sql_exp.Literal, sql_exp.Boolean)
            ):
                target_t = alias_to_table.get(eq.left.table, "") if eq.left.table else single_tbl
                if target_t in per_tbl_cond:
                    per_tbl_cond[target_t].append(f"{eq.left.name} = {eq.right.sql()}")

    for jn in parsed.find_all(sql_exp.Join):
        on_expr = jn.args.get("on")
        if on_expr is not None:
            for col in on_expr.find_all(sql_exp.Column):
                if col.name:
                    target_t = alias_to_table.get(col.table, "") if col.table else single_tbl
                    if target_t in per_tbl_jc:
                        per_tbl_jc[target_t].append(col.name)

    seen_tbls: set[str] = set()
    for _, t_name in tables_in_query:
        if t_name in seen_tbls:
            continue
        seen_tbls.add(t_name)
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op=op,
                table=t_name,
                filter_columns=per_tbl_fc.get(t_name, []),
                join_columns=per_tbl_jc.get(t_name, []),
                conditions=per_tbl_cond.get(t_name, []),
            )
        )
