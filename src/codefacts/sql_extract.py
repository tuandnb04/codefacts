"""SQL query parser (sqlglot) emitting DbAccess and UnresolvedItem."""

import re

import sqlglot
from sqlglot import exp as sql_exp
from sqlglot.errors import SqlglotError

from codefacts.analyzer import AnalyzerContext
from codefacts.schema import DbAccess, UnresolvedItem

SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|MERGE)\b", re.IGNORECASE)


def _parse_sql_statements(
    sql_text: str, *, file: str, line: int, unresolved: list[UnresolvedItem]
) -> list[sql_exp.Expr]:
    # Try Postgres dialect first (supports $1 parameters), then fall back to generic SQL
    try:
        stmts = sqlglot.parse(sql_text, read="postgres")
    except SqlglotError:
        try:
            stmts = sqlglot.parse(sql_text)
        except SqlglotError:
            unresolved.append(
                UnresolvedItem(
                    file=file, line=line, kind="db_access", reason="Unparseable SQL expression"
                )
            )
            return []
    return [s for s in stmts if s is not None]


def _collect_sql_tables(
    parsed: sql_exp.Expr,
    cte_names: set[str],
    ctx: AnalyzerContext,
    *,
    file: str,
    line: int,
    unresolved: list[UnresolvedItem],
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    raw_tables: list[str] = []
    tables_in_query: list[tuple[str, str]] = []
    alias_to_table: dict[str, str] = {}
    has_dynamic_table = False
    for tbl in parsed.find_all(sql_exp.Table):
        if isinstance(tbl.this, sql_exp.Placeholder) or "__param__" in tbl.name:
            has_dynamic_table = True
            continue
        if not tbl.name or tbl.name in cte_names:
            continue
        raw = f"{tbl.db}.{tbl.name}" if tbl.db else tbl.name
        raw_tables.append(raw)
        t_name = ctx.resolve_table(raw)
        if t_name:
            tables_in_query.append((tbl.name, t_name))
            alias_to_table[tbl.name] = t_name
            if tbl.alias:
                alias_to_table[tbl.alias] = t_name

    if has_dynamic_table:
        unresolved.append(
            UnresolvedItem(
                file=file,
                line=line,
                kind="db_access",
                reason="SQL query references a dynamic table name",
            )
        )
    elif not tables_in_query and raw_tables:
        unresolved.append(
            UnresolvedItem(
                file=file,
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


def _resolve_sql_table_node(
    node: object, cte_names: set[str], alias_to_table: dict[str, str]
) -> str:
    if isinstance(node, sql_exp.Table) and node.name not in cte_names:
        return alias_to_table.get(node.alias_or_name) or alias_to_table.get(node.name, "")
    return ""


def _resolve_where_scope_table(
    where: sql_exp.Where,
    cte_names: set[str],
    alias_to_table: dict[str, str],
    fallback_single: str,
) -> str:
    parent = where.parent
    if not isinstance(parent, (sql_exp.Select, sql_exp.Update, sql_exp.Delete)):
        return fallback_single
    from_arg = parent.args.get("from_")
    if from_arg is None:
        from_arg = parent.args.get("from")
    from_tbl = _unwrap_from_table(parent)
    has_non_real_source = (from_tbl is not None and from_tbl.name in cte_names) or (
        isinstance(from_arg, sql_exp.From) and isinstance(from_arg.this, sql_exp.Subquery)
    )
    local_tbls: list[str] = []
    candidates: list[sql_exp.Table] = []
    if from_tbl is not None:
        candidates.append(from_tbl)
    this_node = parent.args.get("this")
    if isinstance(this_node, sql_exp.Table):
        candidates.append(this_node)
    for arg_node in candidates:
        resolved = _resolve_sql_table_node(arg_node, cte_names, alias_to_table)
        if resolved:
            local_tbls.append(resolved)
    for jn in parent.args.get("joins") or []:
        resolved = _resolve_sql_table_node(jn.args.get("this", None), cte_names, alias_to_table)
        if resolved:
            local_tbls.append(resolved)
    unique_local = list(dict.fromkeys(local_tbls))
    if len(unique_local) == 1:
        return unique_local[0] if not has_non_real_source else ""
    if not unique_local:
        return "" if has_non_real_source else fallback_single
    return ""


def _is_negated_in_where(node: sql_exp.Expr, where: sql_exp.Where) -> bool:
    neg_count = 0
    cur: sql_exp.Expr | None = node.parent
    while cur is not None and cur is not where:
        if isinstance(cur, sql_exp.Not):
            neg_count += 1
        cur = cur.parent
    return neg_count % 2 == 1


def _walk_local_exprs(root: sql_exp.Expr) -> list[sql_exp.Expr]:
    # Stop at nested subqueries/SELECTs so inner WHERE/JOIN columns stay in their own scope.
    return list(root.walk(prune=lambda n: isinstance(n, (sql_exp.Subquery, sql_exp.Query))))


def _collect_scope_direct_tables(parent: sql_exp.Expr) -> list[sql_exp.Table]:
    tables: list[sql_exp.Table] = []
    sources: list[sql_exp.Expr] = []
    this_node = parent.args.get("this")
    if isinstance(this_node, sql_exp.Expr):
        sources.append(this_node)
    for key in ("from_", "from"):
        from_arg = parent.args.get(key)
        if isinstance(from_arg, sql_exp.Expr):
            sources.append(from_arg)
    for key in ("joins", "tables"):
        items = parent.args.get(key)
        if isinstance(items, list):
            sources.extend(item for item in items if isinstance(item, sql_exp.Expr))
    for src_node in sources:
        for sub in _walk_local_exprs(src_node):
            if isinstance(sub, sql_exp.Table):
                tables.append(sub)
    return tables


def _build_scoped_alias_map(
    scope_node: sql_exp.Expr | None,
    cte_names: set[str],
    ctx: AnalyzerContext,
    fallback: dict[str, str],
) -> dict[str, str]:
    scoped = dict(fallback)
    scopes: list[sql_exp.Expr] = []
    cur = scope_node
    while cur is not None:
        if isinstance(cur, (sql_exp.Select, sql_exp.Update, sql_exp.Delete, sql_exp.Merge)):
            scopes.append(cur)
        cur = cur.parent
    for scope in reversed(scopes):
        for tbl in _collect_scope_direct_tables(scope):
            if isinstance(tbl.this, sql_exp.Placeholder) or "__param__" in tbl.name:
                continue
            if not tbl.name or tbl.name in cte_names:
                continue
            raw = f"{tbl.db}.{tbl.name}" if tbl.db else tbl.name
            resolved = ctx.resolve_table(raw)
            if resolved:
                scoped[tbl.name] = resolved
                if tbl.alias:
                    scoped[tbl.alias] = resolved
    return scoped


def _extract_where_clauses(
    parsed: sql_exp.Expr,
    cte_names: set[str],
    alias_to_table: dict[str, str],
    single_tbl: str,
    ctx: AnalyzerContext,
    filters_by_table: dict[str, list[str]],
    conds_by_table: dict[str, list[str]],
) -> None:
    for where in parsed.find_all(sql_exp.Where):
        scoped_aliases = _build_scoped_alias_map(where.parent, cte_names, ctx, alias_to_table)
        scope_single_tbl = _resolve_where_scope_table(where, cte_names, scoped_aliases, single_tbl)
        local_exprs = _walk_local_exprs(where)
        for col in local_exprs:
            if isinstance(col, sql_exp.Column) and col.name:
                target_t = scoped_aliases.get(col.table, "") if col.table else scope_single_tbl
                if target_t in filters_by_table:
                    filters_by_table[target_t].append(col.name)
        for eq in local_exprs:
            if not isinstance(eq, sql_exp.EQ):
                continue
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
                if isinstance(lit_exp, sql_exp.Boolean):
                    lit_sql = "true" if lit_exp.this else "false"
                else:
                    lit_sql = lit_exp.sql()
                    if "__param__" in lit_sql:
                        continue
                # Negated equality (NOT (col = 'x')) still filters on col, not a positive cond.
                if _is_negated_in_where(eq, where):
                    continue
                target_t = (
                    scoped_aliases.get(col_exp.table, "") if col_exp.table else scope_single_tbl
                )
                if target_t in conds_by_table:
                    conds_by_table[target_t].append(f"{col_exp.name} = {lit_sql}")


def _extract_join_clauses(
    parsed: sql_exp.Expr,
    cte_names: set[str],
    alias_to_table: dict[str, str],
    single_tbl: str,
    ctx: AnalyzerContext,
    joins_by_table: dict[str, list[str]],
) -> None:
    for join in parsed.find_all(sql_exp.Join):
        scoped_aliases = _build_scoped_alias_map(join.parent, cte_names, ctx, alias_to_table)
        on_expr = join.args.get("on")
        if on_expr is not None:
            for col in _walk_local_exprs(on_expr):
                if isinstance(col, sql_exp.Column) and col.name:
                    target_t = scoped_aliases.get(col.table, "") if col.table else single_tbl
                    if target_t in joins_by_table:
                        joins_by_table[target_t].append(col.name)
        using_exprs = join.args.get("using")
        if not isinstance(using_exprs, list):
            continue
        join_table = _resolve_sql_table_node(join.args.get("this", None), cte_names, scoped_aliases)
        from_tbl = single_tbl
        if not from_tbl and isinstance(join.parent, sql_exp.Select):
            from_tbl = _resolve_sql_table_node(
                _unwrap_from_table(join.parent), cte_names, scoped_aliases
            )
        for using_col in using_exprs:
            if not isinstance(using_col, sql_exp.Identifier) or not using_col.name:
                continue
            if join_table and join_table in joins_by_table:
                joins_by_table[join_table].append(using_col.name)
            if from_tbl and from_tbl in joins_by_table and from_tbl != join_table:
                joins_by_table[from_tbl].append(using_col.name)


def _collect_write_tables(
    parsed: sql_exp.Expr, cte_names: set[str], ctx: AnalyzerContext
) -> set[str]:
    write_tables: set[str] = set()
    for stmt in parsed.find_all(
        sql_exp.Insert, sql_exp.Update, sql_exp.Delete, sql_exp.Merge, sql_exp.Create
    ):
        target = stmt.this
        if isinstance(target, sql_exp.Schema):
            target = target.this
        if isinstance(target, sql_exp.Table) and target.name and target.name not in cte_names:
            raw = f"{target.db}.{target.name}" if target.db else target.name
            resolved = ctx.resolve_table(raw)
            if resolved:
                write_tables.add(resolved)
    return write_tables


def _extract_single_sql_statement(
    parsed: sql_exp.Expr,
    *,
    file: str,
    line: int,
    function: str,
    ctx: AnalyzerContext,
    unresolved: list[UnresolvedItem],
) -> list[DbAccess]:
    is_write_stmt = not isinstance(
        parsed, (sql_exp.Select, sql_exp.Union, sql_exp.Intersect, sql_exp.Except)
    )
    # Skip CTE names so synthetic aliases are not emitted as real tables.
    cte_names = {cte.alias_or_name for cte in parsed.find_all(sql_exp.CTE) if cte.alias_or_name}
    tables_in_query, alias_to_table = _collect_sql_tables(
        parsed, cte_names, ctx, file=file, line=line, unresolved=unresolved
    )
    if not tables_in_query:
        return []
    write_tables = _collect_write_tables(parsed, cte_names, ctx)

    unique_tables = list(dict.fromkeys(t for _, t in tables_in_query))
    single_tbl = unique_tables[0] if len(unique_tables) == 1 else ""
    filters_by_table: dict[str, list[str]] = {t: [] for t in unique_tables}
    joins_by_table: dict[str, list[str]] = {t: [] for t in unique_tables}
    conds_by_table: dict[str, list[str]] = {t: [] for t in unique_tables}

    _extract_where_clauses(
        parsed, cte_names, alias_to_table, single_tbl, ctx, filters_by_table, conds_by_table
    )
    _extract_join_clauses(parsed, cte_names, alias_to_table, single_tbl, ctx, joins_by_table)

    out: list[DbAccess] = []
    for t_name in unique_tables:
        table_op = (
            "write" if (t_name in write_tables or (is_write_stmt and not write_tables)) else "read"
        )
        out.append(
            DbAccess(
                file=file,
                line=line,
                function=function,
                op=table_op,
                table=t_name,
                filter_columns=filters_by_table.get(t_name, []),
                join_columns=joins_by_table.get(t_name, []),
                conditions=conds_by_table.get(t_name, []),
            )
        )
    return out


def extract_sql_facts(
    sql_text: str,
    *,
    file: str,
    line: int,
    function: str,
    ctx: AnalyzerContext,
) -> tuple[list[DbAccess], list[UnresolvedItem]]:
    """Parse a SQL query with sqlglot and return per-table DbAccess and UnresolvedItem lists."""
    accesses: list[DbAccess] = []
    unresolved: list[UnresolvedItem] = []

    stmts = _parse_sql_statements(sql_text, file=file, line=line, unresolved=unresolved)
    if not stmts:
        return accesses, unresolved
    if len(stmts) == 1:
        accesses.extend(
            _extract_single_sql_statement(
                stmts[0], file=file, line=line, function=function, ctx=ctx, unresolved=unresolved
            )
        )
        return accesses, unresolved

    by_key: dict[tuple[str, str], DbAccess] = {}
    for stmt in stmts:
        for item in _extract_single_sql_statement(
            stmt, file=file, line=line, function=function, ctx=ctx, unresolved=unresolved
        ):
            key = (item.op, item.table)
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = item
                accesses.append(item)
            else:
                existing.filter_columns.extend(item.filter_columns)
                existing.join_columns.extend(item.join_columns)
                existing.conditions.extend(item.conditions)
    for item in accesses:
        item.filter_columns = sorted(set(item.filter_columns))
        item.join_columns = sorted(set(item.join_columns))
        item.conditions = sorted(set(item.conditions))
    return accesses, unresolved
