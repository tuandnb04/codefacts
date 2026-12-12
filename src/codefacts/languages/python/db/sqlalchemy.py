"""SQLAlchemy 1.x and 2.0 db_accesses extraction."""

from __future__ import annotations

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    node_text,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.db.common import literal_str, snake_to_model
from codefacts.languages.python.db.sql import SQL_KEYWORDS, extract_sql, resolve_sql_expr
from codefacts.languages.python.indexing import RepoIndex, SqlAlchemyModelInfo
from codefacts.schema import DbAccess, UnresolvedItem

_SA_WRITE_TERMINALS = frozenset({"delete", "update"})


def is_sqlalchemy_session_var(
    root_text: str,
    scope: FunctionScope,
    imap: ImportMap,
    src: bytes,
) -> bool:
    """Return True if root_text is a SQLAlchemy Session/Connection variable."""
    if (
        "db_session" in root_text
        or root_text in ("session", "db", "async_session")
        or scope.param_types.get(root_text)
        in ("Session", "AsyncSession", "scoped_session", "Connection", "AsyncConnection")
    ):
        return True
    if imap.symbols.get("Session", ("", ""))[0].startswith("requests"):
        return False
    for rhs in scope.var_exprs.get(root_text, []):
        if rhs.type == "call":
            rfn = node_text(rhs.child_by_field_name("function"), src)
            rfn_s = rfn.split(".")[-1]
            if rfn_s in (
                "Session",
                "AsyncSession",
                "scoped_session",
                "sessionmaker",
                "async_sessionmaker",
                "SessionLocal",
            ) or rfn_s.endswith(("Session", "sessionmaker")):
                return True
            if rfn_s in ("connect", "begin") and imap.has_package("sqlalchemy"):
                return True
    return False


def _resolve_sa_expr_model(
    expr: Node, src: bytes, scope: FunctionScope, index: RepoIndex
) -> SqlAlchemyModelInfo | None:
    if expr.type == "call":
        mname = node_text(expr.child_by_field_name("function"), src).split(".")[-1]
        if mname in index.sa_models:
            return index.sa_models[mname]
    if expr.type == "identifier":
        vname = node_text(expr, src)
        if vname in scope.param_types and scope.param_types[vname] in index.sa_models:
            return index.sa_models[scope.param_types[vname]]
        if vname in scope.var_exprs:
            for rhs in scope.var_exprs[vname]:
                rt = node_text(rhs, src)
                mname = rt.split("(")[0].split(".")[-1].strip()
                if mname in index.sa_models:
                    return index.sa_models[mname]
                if rhs.type == "call":
                    _root_r, steps_r = unwind_call_chain(rhs, src)
                    for s_name, _, s_pos, _ in steps_r:
                        if s_name in ("query", "get", "scalars", "scalar") and s_pos:
                            qn = node_text(s_pos[0], src).split(".")[0].split("(")[-1].strip()
                            if qn in index.sa_models:
                                return index.sa_models[qn]
        guessed = snake_to_model(vname, index.sa_models)
        if guessed:
            return index.sa_models[guessed]
    return None


def _resolve_sa_collection_model(
    expr: Node, src: bytes, scope: FunctionScope, index: RepoIndex
) -> SqlAlchemyModelInfo | None:
    if expr.type in ("list_comprehension", "list", "tuple") and expr.named_children:
        for ch in walk(expr.named_children[0]):
            if ch.type == "call":
                mname = node_text(ch.child_by_field_name("function"), src).split(".")[-1]
                if mname in index.sa_models:
                    return index.sa_models[mname]
    if expr.type == "identifier":
        vname = node_text(expr, src)
        if vname in scope.param_types and scope.param_types[vname] in index.sa_models:
            return index.sa_models[scope.param_types[vname]]
        for rhs in scope.var_exprs.get(vname, []):
            m = _resolve_sa_collection_model(rhs, src, scope, index)
            if m is not None:
                return m
        guessed = snake_to_model(vname, index.sa_models)
        if guessed:
            return index.sa_models[guessed]
    return None


def _extract_sa_join_cols(
    node: Node, src: bytes, model: SqlAlchemyModelInfo, join_cols: list[str]
) -> None:
    for cur in walk(node):
        if cur.type == "attribute":
            if node_text(cur.child_by_field_name("object"), src) == model.name:
                join_cols.append(node_text(cur.child_by_field_name("attribute"), src))


def _extract_sa_filter(
    node: Node,
    src: bytes,
    primary: SqlAlchemyModelInfo,
    filter_cols: list[str],
    conditions: list[str],
) -> None:
    for cur in walk(node):
        if cur.type == "comparison_operator":
            children = cur.named_children
            if len(children) >= 2 and children[0].type == "attribute":
                obj_name = node_text(children[0].child_by_field_name("object"), src)
                if obj_name != primary.name:
                    continue
                col = node_text(children[0].child_by_field_name("attribute"), src)
                filter_cols.append(col)
                if "==" in node_text(cur, src):
                    lit = literal_str(children[1], src)
                    if lit is not None:
                        conditions.append(f"{col} = {lit}")
        elif cur.type == "call":
            fn = cur.child_by_field_name("function")
            if fn is not None and fn.type == "attribute":
                attr = node_text(fn.child_by_field_name("attribute"), src)
                obj = fn.child_by_field_name("object")
                if (
                    attr in ("in_", "notin_", "ilike", "like", "is_", "isnot", "contains")
                    and obj is not None
                    and obj.type == "attribute"
                ):
                    obj_name = node_text(obj.child_by_field_name("object"), src)
                    if obj_name != primary.name:
                        continue
                    col = node_text(obj.child_by_field_name("attribute"), src)
                    filter_cols.append(col)


def _collect_sa2_chain(
    expr_node: Node,
    src: bytes,
    scope: FunctionScope,
    depth: int = 0,
    var_idx: int | None = None,
) -> tuple[Node, list[tuple[str, Node, list[Node], dict[str, Node]]]] | None:
    """Resolve a SQLAlchemy 2.0 statement across multi-step variable reassignments."""
    if depth > 6:
        return None
    if expr_node.type == "identifier":
        vname = node_text(expr_node, src)
        rhs_list = scope.var_exprs.get(vname, [])
        if not rhs_list:
            return None
        pos_idx = (len(rhs_list) - 1) if var_idx is None else var_idx
        if pos_idx < 0:
            return None
        prev_idx = pos_idx - 1 if pos_idx > 0 else None
        return _collect_sa2_chain(rhs_list[pos_idx], src, scope, depth + 1, var_idx=prev_idx)
    if expr_node.type != "call":
        return None
    root, steps = unwind_call_chain(expr_node, src)
    if root.type == "identifier":
        vname = node_text(root, src)
        if vname in scope.var_exprs:
            base = _collect_sa2_chain(root, src, scope, depth + 1, var_idx=var_idx)
            if base is not None:
                base_root, base_steps = base
                return base_root, base_steps + steps
    root_call = root if root.type == "call" else expr_node
    root_fn = node_text(root_call.child_by_field_name("function"), src).split(".")[-1]
    if root_fn in ("select", "update", "delete", "insert"):
        return root_call, steps
    return None


def try_sqlalchemy_v2(
    expr_node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem] | None = None,
) -> bool:
    """Handle SQLAlchemy 2.0 select(Model)/update(Model)/delete(Model)/insert(Model)."""
    collected = _collect_sa2_chain(expr_node, src, scope)
    if collected is None:
        return False
    root_call, steps = collected
    root_fn = node_text(root_call.child_by_field_name("function"), src).split(".")[-1]
    rpos, _ = call_args(root_call)
    if not rpos:
        return False
    mname = node_text(rpos[0], src).split(".")[0].strip()
    if mname not in index.sa_models:
        return False
    primary = index.sa_models[mname]
    op = "read" if root_fn == "select" else "write"
    fc: list[str] = []
    jc: list[str] = []
    conds: list[str] = []
    joined_models: list[SqlAlchemyModelInfo] = []
    for m_step, _, pos, kw in steps:
        if m_step in ("where", "filter"):
            for p_arg in pos:
                _extract_sa_filter(p_arg, src, primary, fc, conds)
        elif m_step == "filter_by":
            for k, v in kw.items():
                fc.append(k)
                lit = literal_str(v, src)
                if lit is not None:
                    conds.append(f"{k} = {lit}")
        elif m_step in ("join", "outerjoin") and pos:
            j_arg = pos[0]
            jm_info: SqlAlchemyModelInfo | None = None
            if j_arg.type == "attribute":
                j_obj = node_text(j_arg.child_by_field_name("object"), src).split(".")[-1]
                j_attr = node_text(j_arg.child_by_field_name("attribute"), src)
                if j_obj in index.sa_models:
                    jm_info = index.sa_models.get(
                        index.sa_models[j_obj].relationships.get(j_attr, "")
                    )
                    if jm_info is not None and j_obj == primary.name:
                        fk_c = index.sa_models[j_obj].fk_columns.get(jm_info.table.split(".")[-1])
                        if fk_c:
                            jc.append(fk_c)
            else:
                jm_info = index.sa_models.get(node_text(j_arg, src).split(".")[0].strip())
            if (
                jm_info is not None
                and jm_info.name != primary.name
                and jm_info not in joined_models
            ):
                joined_models.append(jm_info)
            if len(pos) >= 2:
                _extract_sa_join_cols(pos[1], src, primary, jc)
    tbl = index.resolve_table(primary.table, ctx)
    if tbl:
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op=op,
                table=tbl,
                filter_columns=fc,
                join_columns=jc,
                conditions=conds,
            )
        )
    elif unresolved is not None:
        unresolved.append(
            UnresolvedItem(
                file=rel_path,
                line=line,
                kind="db_access",
                reason=f"Table '{primary.table}' not in --tables whitelist",
            )
        )
    for jm in joined_models:
        j_fc: list[str] = []
        j_jc: list[str] = []
        j_conds: list[str] = []
        for m_step, _, pos, _ in steps:
            if m_step in ("where", "filter"):
                for p_arg in pos:
                    _extract_sa_filter(p_arg, src, jm, j_fc, j_conds)
            elif m_step in ("join", "outerjoin") and len(pos) >= 2:
                _extract_sa_join_cols(pos[1], src, jm, j_jc)
        j_tbl = index.resolve_table(jm.table, ctx)
        if j_tbl:
            accesses.append(
                DbAccess(
                    file=rel_path,
                    line=line,
                    function=fn,
                    op="read",
                    table=j_tbl,
                    filter_columns=j_fc,
                    join_columns=j_jc,
                    conditions=j_conds,
                )
            )
    return True


def try_sqlalchemy_chain(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    imap: ImportMap,
    consts: Mapping[str, str],
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem],
) -> bool:
    """Handle SQLAlchemy session.query / add / get / bulk_* / execute chains."""
    if not is_sqlalchemy_session_var(root_text, scope, imap, src):
        return False

    first_m, _, first_pos, _ = steps[0]
    if first_m == "query" and first_pos:
        sa_models_in_q = [
            index.sa_models[mname]
            for arg in first_pos
            if (mname := node_text(arg, src).split(".")[0].split("(")[-1].strip())
            in index.sa_models
        ]
        if sa_models_in_q:
            primary = sa_models_in_q[0]
            op = "write" if any(m in _SA_WRITE_TERMINALS for m in step_names) else "read"
            sa_fc: list[str] = []
            sa_jc: list[str] = []
            sa_conds: list[str] = []
            joined_models: list[SqlAlchemyModelInfo] = []
            for mname, _, pos, kw in steps[1:]:
                if mname == "filter":
                    for p_arg in pos:
                        _extract_sa_filter(p_arg, src, primary, sa_fc, sa_conds)
                elif mname == "filter_by":
                    for k, v in kw.items():
                        sa_fc.append(k)
                        lit = literal_str(v, src)
                        if lit is not None:
                            sa_conds.append(f"{k} = {lit}")
                elif mname in ("join", "outerjoin") and pos:
                    j_arg = pos[0]
                    jm_info: SqlAlchemyModelInfo | None = None
                    if j_arg.type == "attribute":
                        j_obj = node_text(j_arg.child_by_field_name("object"), src).split(".")[-1]
                        j_attr = node_text(j_arg.child_by_field_name("attribute"), src)
                        if j_obj in index.sa_models:
                            t_mname = index.sa_models[j_obj].relationships.get(j_attr, "")
                            jm_info = index.sa_models.get(t_mname)
                            if jm_info is not None:
                                fk_c = index.sa_models[j_obj].fk_columns.get(
                                    jm_info.table.split(".")[-1]
                                )
                                if fk_c and j_obj == primary.name:
                                    sa_jc.append(fk_c)
                    else:
                        jname = node_text(j_arg, src).split(".")[0].strip()
                        if jname in index.sa_models:
                            jm_info = index.sa_models[jname]
                    if (
                        jm_info is not None
                        and jm_info.name != primary.name
                        and jm_info not in joined_models
                    ):
                        joined_models.append(jm_info)
                    if len(pos) >= 2:
                        _extract_sa_join_cols(pos[1], src, primary, sa_jc)
                elif mname == "options" and pos:
                    for opt_c in walk(pos[0]):
                        if opt_c.type == "call" and node_text(
                            opt_c.child_by_field_name("function"), src
                        ).split(".")[-1] in ("joinedload", "selectinload"):
                            opos, _ = call_args(opt_c)
                            if opos and opos[0].type == "attribute":
                                j_obj = node_text(opos[0].child_by_field_name("object"), src).split(
                                    "."
                                )[-1]
                                j_attr = node_text(opos[0].child_by_field_name("attribute"), src)
                                if j_obj in index.sa_models:
                                    t_mname = index.sa_models[j_obj].relationships.get(j_attr, "")
                                    jm_info = index.sa_models.get(t_mname)
                                    if (
                                        jm_info is not None
                                        and jm_info.name != primary.name
                                        and jm_info not in joined_models
                                    ):
                                        joined_models.append(jm_info)
            tbl = index.resolve_table(primary.table, ctx)
            if tbl:
                accesses.append(
                    DbAccess(
                        file=rel_path,
                        line=line,
                        function=fn,
                        op=op,
                        table=tbl,
                        filter_columns=sa_fc,
                        join_columns=sa_jc,
                        conditions=sa_conds,
                    )
                )
            else:
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="db_access",
                        reason=f"Table '{primary.table}' not in --tables whitelist",
                    )
                )
            for jm in joined_models:
                j_fc: list[str] = []
                j_jc: list[str] = []
                j_conds: list[str] = []
                for mname, _, pos, _ in steps[1:]:
                    if mname == "filter":
                        for p_arg in pos:
                            _extract_sa_filter(p_arg, src, jm, j_fc, j_conds)
                    elif mname in ("join", "outerjoin") and len(pos) >= 2:
                        _extract_sa_join_cols(pos[1], src, jm, j_jc)
                j_tbl = index.resolve_table(jm.table, ctx)
                if j_tbl:
                    accesses.append(
                        DbAccess(
                            file=rel_path,
                            line=line,
                            function=fn,
                            op="read",
                            table=j_tbl,
                            filter_columns=j_fc,
                            join_columns=j_jc,
                            conditions=j_conds,
                        )
                    )
        else:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="db_access",
                    reason=(
                        f"Dynamic SQLAlchemy model '{node_text(first_pos[0], src)}' "
                        "could not be statically resolved"
                    ),
                )
            )
        return True

    if first_m in ("add", "merge", "delete") and first_pos:
        m_info = _resolve_sa_expr_model(first_pos[0], src, scope, index)
        if m_info is not None:
            tbl = index.resolve_table(m_info.table, ctx)
            if tbl:
                accesses.append(
                    DbAccess(file=rel_path, line=line, function=fn, op="write", table=tbl)
                )
            else:
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="db_access",
                        reason=f"Table '{m_info.table}' not in --tables whitelist",
                    )
                )
        else:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="db_access",
                    reason=(
                        f"Dynamic SQLAlchemy model '{node_text(first_pos[0], src)}' "
                        "could not be statically resolved"
                    ),
                )
            )
        return True

    if first_m == "get" and first_pos:
        mname = node_text(first_pos[0], src)
        if mname in index.sa_models:
            m_info = index.sa_models[mname]
            tbl = index.resolve_table(m_info.table, ctx)
            if tbl:
                accesses.append(
                    DbAccess(
                        file=rel_path,
                        line=line,
                        function=fn,
                        op="read",
                        table=tbl,
                        filter_columns=[m_info.pk_column],
                    )
                )
            else:
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="db_access",
                        reason=f"Table '{m_info.table}' not in --tables whitelist",
                    )
                )
        elif (
            len(first_pos) >= 2
            and imap.has_package("sqlalchemy")
            and first_pos[0].type in ("identifier", "attribute")
        ):
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="db_access",
                    reason=(
                        f"Dynamic SQLAlchemy model '{mname}' "
                        "could not be statically resolved"
                    ),
                )
            )
        return True

    if first_m in ("bulk_save_objects", "add_all") and first_pos:
        m_info = _resolve_sa_collection_model(first_pos[0], src, scope, index)
        if m_info is not None:
            tbl = index.resolve_table(m_info.table, ctx)
            if tbl:
                accesses.append(
                    DbAccess(file=rel_path, line=line, function=fn, op="write", table=tbl)
                )
            else:
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="db_access",
                        reason=f"Table '{m_info.table}' not in --tables whitelist",
                    )
                )
        return True

    if first_m in ("bulk_insert_mappings", "bulk_update_mappings") and first_pos:
        mname = node_text(first_pos[0], src).split(".")[-1]
        if mname in index.sa_models:
            raw_tbl = index.sa_models[mname].table
            tbl = index.resolve_table(raw_tbl, ctx)
            if tbl:
                accesses.append(
                    DbAccess(file=rel_path, line=line, function=fn, op="write", table=tbl)
                )
            else:
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="db_access",
                        reason=f"Table '{raw_tbl}' not in --tables whitelist",
                    )
                )
        return True

    if first_m in ("execute", "scalars", "scalar", "exec") and first_pos:
        if try_sqlalchemy_v2(
            first_pos[0], rel_path, line, fn, src, scope, index, ctx, accesses, unresolved
        ):
            return True
        sql_str = resolve_sql_expr(first_pos[0], src, scope, consts, index)
        if sql_str and SQL_KEYWORDS.search(sql_str):
            extract_sql(sql_str, rel_path, line, fn, ctx, index, accesses, unresolved)
        elif sql_str is None:
            unresolved.append(
                UnresolvedItem(
                    file=rel_path,
                    line=line,
                    kind="db_access",
                    reason="Dynamic SQL or SQLAlchemy statement could not be resolved statically",
                )
            )
        return True

    return False
