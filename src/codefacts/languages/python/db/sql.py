"""Raw SQL expression resolution and sqlglot-based table/column extraction."""

import re
from collections.abc import Mapping

import sqlglot
from sqlglot import exp as sql_exp
from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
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
    *,
    rel_path: str = "",
    imap: ImportMap | None = None,
    depth: int = 0,
) -> str | None:
    """Resolve a SQL string expression across constants, locals, f-strings, and sql_builders."""
    if depth > 4:
        return None
    sval = eval_string_expr(node, src, {**consts, **scope.var_strings})
    if sval is not None:
        return sval
    if node.type == "identifier":
        var_name = node_text(node, src)
        augments = scope.var_augments.get(var_name, [])
        for rhs in reversed(scope.var_exprs.get(var_name, [])):
            base_res = resolve_sql_expr(
                rhs,
                src,
                scope,
                consts,
                index,
                rel_path=rel_path,
                imap=imap,
                depth=depth + 1,
            )
            if base_res is None:
                continue
            if not augments:
                return base_res
            sql_parts = [base_res]
            for aug_node in augments:
                aug_res = resolve_sql_expr(
                    aug_node,
                    src,
                    scope,
                    consts,
                    index,
                    rel_path=rel_path,
                    imap=imap,
                    depth=depth + 1,
                )
                if aug_res is not None:
                    sql_parts.append(aug_res)
            return "".join(sql_parts)
        return None
    if node.type == "string" and any(c.type == "interpolation" for c in node.children):
        parts: list[str] = []
        lookup = {**consts, **scope.var_strings}
        for ch in node.children:
            if ch.type == "string_content":
                parts.append(node_text(ch, src))
            elif ch.type == "interpolation":
                preceding = "".join(parts)
                if preceding.endswith(("'", '"')):
                    parts.append("__param__")
                    continue
                expr = ch.child_by_field_name("expression")
                static_val = eval_string_expr(expr, src, lookup)
                if static_val and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", static_val):
                    parts.append(static_val)
                else:
                    # Use a bind-parameter token rather than a string literal so sqlglot
                    # Preserves valid SQL structure without emitting synthetic conditions
                    parts.append(":__param__")
        return "".join(parts)
    if node.type == "call":
        fn_ref = node_text(node.child_by_field_name("function"), src)
        fn_short = fn_ref.split(".")[-1]
        if rel_path:
            builder_hit = index.resolve_from_map(rel_path, fn_ref, index.sql_builders_by_file, imap)
            if builder_hit is not None:
                return builder_hit[1]
        if fn_short == "text":
            pos, _ = call_args(node)
            if pos:
                return resolve_sql_expr(
                    pos[0],
                    src,
                    scope,
                    consts,
                    index,
                    rel_path=rel_path,
                    imap=imap,
                    depth=depth + 1,
                )
    return None


def _parse_sql_statement(
    sql_text: str, rel_path: str, line: int, unresolved: list[UnresolvedItem]
) -> sql_exp.Expr | None:
    # Try Postgres dialect first (supports `$1` parameters), then fall back to generic SQL
    try:
        return sqlglot.parse_one(sql_text, read="postgres")
    except Exception:
        try:
            return sqlglot.parse_one(sql_text)
        except Exception:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="db_access",
                    reason="Unparseable SQL expression",
                )
            )
            return None


def _collect_sql_tables(
    parsed: sql_exp.Expr,
    cte_names: set[str],
    rel_path: str,
    line: int,
    ctx: AnalyzerContext,
    index: RepoIndex,
    unresolved: list[UnresolvedItem],
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    raw_tables: list[str] = []
    tables_in_query: list[tuple[str, str]] = []
    alias_to_table: dict[str, str] = {}
    for tbl in parsed.find_all(sql_exp.Table):
        if not tbl.name or tbl.name in cte_names:
            continue
        raw = f"{tbl.db}.{tbl.name}" if tbl.db else tbl.name
        raw_tables.append(raw)
        t_name = index.resolve_table(raw, ctx)
        if t_name:
            tables_in_query.append((tbl.name, t_name))
            alias_to_table[tbl.name] = t_name
            if tbl.alias:
                alias_to_table[tbl.alias] = t_name

    if not tables_in_query and raw_tables:
        unresolved.append(
            UnresolvedItem(
                file=rel_path,
                line=line,
                kind="db_access",
                reason=f"Table(s) {', '.join(sorted(set(raw_tables)))} not in --tables whitelist",
            )
        )
    return tables_in_query, alias_to_table


def _unwrap_from_table(node: sql_exp.Expr) -> sql_exp.Table | None:
    arg_node = node.args.get("from_")
    if arg_node is None:
        arg_node = node.args.get("from")
    if isinstance(arg_node, sql_exp.From):
        arg_node = arg_node.this
    return arg_node if isinstance(arg_node, sql_exp.Table) else None


def _resolve_where_scope_table(
    where: sql_exp.Where,
    cte_names: set[str],
    alias_to_table: dict[str, str],
    fallback_single: str,
) -> str:
    parent = where.parent
    if not isinstance(parent, (sql_exp.Select, sql_exp.Update, sql_exp.Delete)):
        return fallback_single
    local_tbls: list[str] = []
    candidates: list[sql_exp.Table] = []
    from_tbl = _unwrap_from_table(parent)
    if from_tbl is not None:
        candidates.append(from_tbl)
    this_node = parent.args.get("this")
    if isinstance(this_node, sql_exp.Table):
        candidates.append(this_node)
    for arg_node in candidates:
        if arg_node.name not in cte_names:
            resolved = alias_to_table.get(arg_node.alias_or_name) or alias_to_table.get(
                arg_node.name
            )
            if resolved:
                local_tbls.append(resolved)
    for jn in parent.args.get("joins") or []:
        join_this = jn.args.get("this", None)
        if isinstance(join_this, sql_exp.Table) and join_this.name not in cte_names:
            resolved = alias_to_table.get(join_this.alias_or_name) or alias_to_table.get(
                join_this.name
            )
            if resolved:
                local_tbls.append(resolved)
    unique_local = list(dict.fromkeys(local_tbls))
    return unique_local[0] if len(unique_local) == 1 else fallback_single


def _extract_where_clauses(
    parsed: sql_exp.Expr,
    cte_names: set[str],
    alias_to_table: dict[str, str],
    single_tbl: str,
    per_tbl_fc: dict[str, list[str]],
    per_tbl_cond: dict[str, list[str]],
) -> None:
    for where in parsed.find_all(sql_exp.Where):
        scope_single_tbl = _resolve_where_scope_table(where, cte_names, alias_to_table, single_tbl)
        for col in where.find_all(sql_exp.Column):
            if col.name:
                target_t = alias_to_table.get(col.table, "") if col.table else scope_single_tbl
                if target_t in per_tbl_fc:
                    per_tbl_fc[target_t].append(col.name)
        for eq in where.find_all(sql_exp.EQ):
            col_exp: sql_exp.Column | None = None
            lit_exp: sql_exp.Literal | sql_exp.Boolean | None = None
            if isinstance(eq.left, sql_exp.Column) and isinstance(
                eq.right, (sql_exp.Literal, sql_exp.Boolean)
            ):
                col_exp, lit_exp = eq.left, eq.right
            elif isinstance(eq.right, sql_exp.Column) and isinstance(
                eq.left, (sql_exp.Literal, sql_exp.Boolean)
            ):
                col_exp, lit_exp = eq.right, eq.left
            if col_exp is not None and lit_exp is not None:
                lit_sql = lit_exp.sql()
                if "__param__" in lit_sql:
                    continue
                target_t = (
                    alias_to_table.get(col_exp.table, "") if col_exp.table else scope_single_tbl
                )
                if target_t in per_tbl_cond:
                    per_tbl_cond[target_t].append(f"{col_exp.name} = {lit_sql}")


def _extract_join_clauses(
    parsed: sql_exp.Expr,
    cte_names: set[str],
    alias_to_table: dict[str, str],
    single_tbl: str,
    per_tbl_jc: dict[str, list[str]],
) -> None:
    for jn in parsed.find_all(sql_exp.Join):
        on_expr = jn.args.get("on")
        if on_expr is not None:
            for col in on_expr.find_all(sql_exp.Column):
                if col.name:
                    target_t = alias_to_table.get(col.table, "") if col.table else single_tbl
                    if target_t in per_tbl_jc:
                        per_tbl_jc[target_t].append(col.name)
        using_exprs = jn.args.get("using")
        if not isinstance(using_exprs, list):
            continue
        jn_tbl = ""
        join_this = jn.args.get("this", None)
        if isinstance(join_this, sql_exp.Table) and join_this.name not in cte_names:
            jn_tbl = alias_to_table.get(join_this.alias_or_name) or alias_to_table.get(
                join_this.name, ""
            )
        from_tbl = single_tbl
        if not from_tbl and isinstance(jn.parent, sql_exp.Select):
            from_arg = _unwrap_from_table(jn.parent)
            if from_arg is not None and from_arg.name not in cte_names:
                from_tbl = alias_to_table.get(from_arg.alias_or_name) or alias_to_table.get(
                    from_arg.name, ""
                )
        for u_exp in using_exprs:
            if not isinstance(u_exp, sql_exp.Identifier) or not u_exp.name:
                continue
            if jn_tbl and jn_tbl in per_tbl_jc:
                per_tbl_jc[jn_tbl].append(u_exp.name)
            if from_tbl and from_tbl in per_tbl_jc and from_tbl != jn_tbl:
                per_tbl_jc[from_tbl].append(u_exp.name)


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
    parsed = _parse_sql_statement(sql_text, rel_path, line, unresolved)
    if parsed is None:
        return

    op = (
        "read"
        if isinstance(parsed, (sql_exp.Select, sql_exp.Union, sql_exp.Intersect, sql_exp.Except))
        else "write"
    )
    # TODO: map CTE column projections instead of only excluding CTE names
    cte_names = {cte.alias_or_name for cte in parsed.find_all(sql_exp.CTE) if cte.alias_or_name}
    tables_in_query, alias_to_table = _collect_sql_tables(
        parsed, cte_names, rel_path, line, ctx, index, unresolved
    )
    if not tables_in_query:
        return

    single_tbl = tables_in_query[0][1] if len(tables_in_query) == 1 else ""
    per_tbl_fc: dict[str, list[str]] = {t: [] for _, t in tables_in_query}
    per_tbl_jc: dict[str, list[str]] = {t: [] for _, t in tables_in_query}
    per_tbl_cond: dict[str, list[str]] = {t: [] for _, t in tables_in_query}

    _extract_where_clauses(parsed, cte_names, alias_to_table, single_tbl, per_tbl_fc, per_tbl_cond)
    _extract_join_clauses(parsed, cte_names, alias_to_table, single_tbl, per_tbl_jc)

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
