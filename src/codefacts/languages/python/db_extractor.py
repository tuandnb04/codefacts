"""Python db_accesses extractor (Django ORM, SQLAlchemy, Raw SQL, VectorStore)."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp as sql_exp
from tree_sitter import Node, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    collect_scope,
    enclosing_class_name,
    enclosing_function,
    enclosing_scope_node,
    eval_string_expr,
    is_outermost_chain_call,
    node_text,
    strip_quotes,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.index import DjangoModelInfo, RepoIndex, SqlAlchemyModelInfo
from codefacts.schema import DbAccess, UnresolvedItem

_DJANGO_READ_OPS = frozenset(
    {
        "get",
        "filter",
        "exclude",
        "all",
        "first",
        "last",
        "exists",
        "count",
        "values",
        "values_list",
        "only",
        "defer",
        "select_related",
        "prefetch_related",
        "aggregate",
        "annotate",
        "in_bulk",
        "order_by",
        "distinct",
        "using",
        "none",
        "iterator",
        "earliest",
        "latest",
        "explain",
        "select_for_update",
    }
)
_DJANGO_WRITE_OPS = frozenset(
    {
        "create",
        "bulk_create",
        "update",
        "bulk_update",
        "delete",
        "save",
        "add",
        "remove",
        "set",
        "clear",
    }
)
_DJANGO_BOTH_OPS = frozenset({"get_or_create", "update_or_create"})
_DJANGO_LOOKUPS = frozenset(
    {
        "exact",
        "iexact",
        "contains",
        "icontains",
        "in",
        "gt",
        "gte",
        "lt",
        "lte",
        "startswith",
        "istartswith",
        "endswith",
        "iendswith",
        "range",
        "date",
        "year",
        "iso_year",
        "month",
        "day",
        "week",
        "week_day",
        "iso_week_day",
        "quarter",
        "time",
        "hour",
        "minute",
        "second",
        "isnull",
        "regex",
        "iregex",
        "search",
        "contained_by",
        "has_key",
        "has_keys",
        "has_any_keys",
        "overlap",
        "len",
        "unaccent",
        "trigram_similar",
    }
)

_SA_WRITE_TERMINALS = frozenset({"delete", "update"})
_SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|MERGE)\b", re.IGNORECASE)


def _literal_str(node: Node | None, src: bytes) -> str | None:
    if node is None:
        return None
    if node.type in ("true", "false", "none", "integer", "float"):
        return node_text(node, src)
    if node.type == "string" and not any(c.type == "interpolation" for c in node.children):
        return f"'{strip_quotes(node_text(node, src))}'"
    return None


def _snake_to_model(
    var_name: str, models: dict[str, DjangoModelInfo] | dict[str, SqlAlchemyModelInfo]
) -> str | None:
    parts = var_name.strip("_").split("_")
    cand = "".join(p.capitalize() for p in parts if p)
    if cand in models:
        return cand
    low = var_name.replace("_", "").lower()
    for mname in models:
        if mname.lower() == low:
            return mname
    return None


def _resolve_expr_model(
    expr_node: Node | None,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
) -> DjangoModelInfo | None:
    if expr_node is None:
        return None
    if expr_node.type == "identifier":
        vname = node_text(expr_node, src)
        if vname == "self":
            cls_name = enclosing_class_name(expr_node, src)
            if cls_name in index.django_models:
                return index.django_models[cls_name]
        if vname in scope.param_types:
            tname = scope.param_types[vname]
            if tname in index.django_models:
                return index.django_models[tname]
        if vname in scope.var_exprs:
            for rhs in scope.var_exprs[vname]:
                rt = node_text(rhs, src)
                mname = rt.split(".")[0].split("(")[0].strip()
                if mname in index.django_models:
                    return index.django_models[mname]
        guessed = _snake_to_model(vname, index.django_models)
        if guessed:
            return index.django_models[guessed]
    elif expr_node.type == "attribute":
        attr = node_text(expr_node.child_by_field_name("attribute"), src)
        obj = expr_node.child_by_field_name("object")
        base_m = _resolve_expr_model(obj, src, scope, index)
        if base_m is not None:
            if attr in base_m.fk_targets and base_m.fk_targets[attr] in index.django_models:
                return index.django_models[base_m.fk_targets[attr]]
            rev = index.reverse_relations.get((base_m.name, attr))
            if rev and rev in index.django_models:
                return index.django_models[rev]
        guessed = _snake_to_model(attr, index.django_models)
        if guessed:
            return index.django_models[guessed]
    return None


def _map_django_field(
    model: DjangoModelInfo,
    raw_key: str,
    rhs_node: Node | None,
    src: bytes,
    index: RepoIndex,
    filter_cols: list[str],
    join_cols: list[str],
    conditions: list[str],
    extra_accesses: list[tuple[str, list[str], list[str]]],
) -> None:
    if raw_key in ("defaults", "create_defaults"):
        return
    segs = raw_key.split("__")
    lookup = ""
    if len(segs) > 1 and segs[-1] in _DJANGO_LOOKUPS:
        lookup = segs.pop()

    if len(segs) == 1:
        f = segs[0]
        if f in model.m2m_targets or (model.name, f) in index.reverse_relations:
            return
        if f == "pk":
            real_col = model.pk_column
        elif f in model.fk_columns:
            real_col = model.fk_columns[f]
        else:
            real_col = f
        filter_cols.append(real_col)
        if lookup in ("", "exact"):
            lit = _literal_str(rhs_node, src)
            if lit is not None:
                conditions.append(f"{real_col} = {lit}")
        return

    # Multi-segment relation path
    seg0 = segs[0]
    if seg0 in model.fk_targets and len(segs) == 2 and segs[1] in ("pk", "id"):
        real_col = model.fk_columns.get(seg0, f"{seg0}_id")
        filter_cols.append(real_col)
        if lookup in ("", "exact"):
            lit = _literal_str(rhs_node, src)
            if lit is not None:
                conditions.append(f"{real_col} = {lit}")
        return

    # Cross-relation filter
    if seg0 in model.fk_columns:
        join_cols.append(model.fk_columns[seg0])
    cur_model: DjangoModelInfo | None = model
    for rel_seg in segs[:-1]:
        if cur_model is None:
            break
        target_name = (
            cur_model.fk_targets.get(rel_seg)
            or cur_model.m2m_targets.get(rel_seg)
            or index.reverse_relations.get((cur_model.name, rel_seg))
        )
        cur_model = index.django_models.get(target_name) if target_name else None

    if cur_model is not None and not cur_model.abstract:
        leaf = segs[-1]
        t_col = cur_model.pk_column if leaf == "pk" else cur_model.fk_columns.get(leaf, leaf)
        t_conds: list[str] = []
        if lookup in ("", "exact"):
            lit = _literal_str(rhs_node, src)
            if lit is not None:
                t_conds.append(f"{t_col} = {lit}")
        extra_accesses.append((cur_model.table, [t_col], t_conds))


def _extract_q_filters(
    q_node: Node,
    src: bytes,
    model: DjangoModelInfo,
    index: RepoIndex,
    filter_cols: list[str],
    join_cols: list[str],
    conditions: list[str],
    extra_accesses: list[tuple[str, list[str], list[str]]],
) -> None:
    for node in walk(q_node):
        if (
            node.type == "call"
            and node_text(node.child_by_field_name("function"), src).split(".")[-1] == "Q"
        ):
            _, qkw = call_args(node)
            for k, v in qkw.items():
                _map_django_field(
                    model, k, v, src, index, filter_cols, join_cols, conditions, extra_accesses
                )


def _resolve_django_target(
    root: Node,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    imap: ImportMap,
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem],
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve a chained call's root to Django model(s) or emit an unresolved/instance write."""
    dj_models: list[DjangoModelInfo] = []
    is_dj_chain = False

    if root.type == "attribute":
        r_obj = root.child_by_field_name("object")
        r_attr = node_text(root.child_by_field_name("attribute"), src)
        r_obj_text = node_text(r_obj, src)
        if r_obj_text == "cls":
            cls_name = enclosing_class_name(node, src)
            if cls_name:
                r_obj_text = cls_name
        r_obj_short = r_obj_text.split(".")[-1]

        if r_obj_text == "self.model" and r_attr == "objects":
            cls_name = enclosing_class_name(node, src)
            for mname in index.class_model_bindings.get(cls_name, []):
                if mname in index.django_models:
                    dj_models.append(index.django_models[mname])
            if dj_models:
                return dj_models, False

        if r_attr in ("objects", "_default_manager") or (
            r_obj_short in index.django_models
            and r_attr in index.django_models[r_obj_short].custom_managers
        ):
            if r_obj_short in index.django_models:
                dj_models.append(index.django_models[r_obj_short])
                is_dj_chain = True
            elif r_obj is not None and r_attr == "objects":
                if r_obj_short and r_obj_short[0].isupper():
                    if imap.symbols.get(r_obj_short, ("", ""))[0].startswith("django."):
                        return [], True
                    tbl_guess = (
                        index.resolve_table(r_obj_short.lower(), ctx, strict_whitelist=False)
                        or r_obj_short.lower()
                    )
                    dj_models.append(
                        DjangoModelInfo(name=r_obj_short, app_label="", table=tbl_guess)
                    )
                    is_dj_chain = True
                elif r_obj.type == "identifier":
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="db_access",
                            reason=(
                                f"Dynamic Django model '{r_obj_text}' cannot be statically resolved"
                            ),
                        )
                    )
                    return [], True
        else:
            base_m = _resolve_expr_model(r_obj, src, scope, index)
            if base_m is not None:
                target_name = index.reverse_relations.get(
                    (base_m.name, r_attr)
                ) or base_m.m2m_targets.get(r_attr)
                if target_name and target_name in index.django_models:
                    dj_models.append(index.django_models[target_name])
                    is_dj_chain = True

    if (
        not is_dj_chain
        and len(steps) == 1
        and step_names[0]
        in (
            "save",
            "delete",
            "refresh_from_db",
        )
    ):
        inst_m = _resolve_expr_model(root, src, scope, index)
        if inst_m is not None and not inst_m.abstract:
            tbl = index.resolve_table(inst_m.table, ctx)
            if tbl:
                op = "read" if step_names[0] == "refresh_from_db" else "write"
                accesses.append(DbAccess(file=rel_path, line=line, function=fn, op=op, table=tbl))
            return [], True

    if not is_dj_chain and root.type == "call":
        r_fn = node_text(root.child_by_field_name("function"), src).split(".")[-1]
        if r_fn in index.qs_factories:
            mname = index.qs_factories[r_fn]
            if mname in index.django_models:
                return [index.django_models[mname]], False

    if not is_dj_chain and root.type == "identifier":
        r_txt = node_text(root, src)
        t_name = scope.param_types.get(r_txt, "")
        if t_name in index.django_models and any(
            m in _DJANGO_READ_OPS or m in _DJANGO_WRITE_OPS for m in step_names
        ):
            return [index.django_models[t_name]], False

    return (dj_models if is_dj_chain else []), False


def _extract_django_chain(
    dj_model: DjangoModelInfo,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    consts: dict[str, str],
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem],
) -> None:
    if dj_model.abstract:
        return
    if "raw" in step_names:
        for mname, _, pos, _ in steps:
            if mname == "raw" and pos:
                sql_str = _resolve_sql_expr(pos[0], src, scope, consts, index)
                if sql_str:
                    _extract_sql(sql_str, rel_path, line, fn, ctx, index, accesses, unresolved)
        return

    has_both = any(m in _DJANGO_BOTH_OPS for m in step_names)
    has_write = any(m in _DJANGO_WRITE_OPS for m in step_names)
    has_read = any(m in _DJANGO_READ_OPS for m in step_names) or (
        len(step_names) >= 1 and not has_write and not has_both
    )

    filter_cols: list[str] = []
    join_cols: list[str] = []
    conditions: list[str] = []
    extra_accesses: list[tuple[str, list[str], list[str]]] = []

    for mname, _, pos, kw in steps:
        if mname in ("filter", "exclude", "get", "get_or_create", "update_or_create"):
            for k, v in kw.items():
                _map_django_field(
                    dj_model, k, v, src, index, filter_cols, join_cols, conditions, extra_accesses
                )
            for p_arg in pos:
                _extract_q_filters(
                    p_arg, src, dj_model, index, filter_cols, join_cols, conditions, extra_accesses
                )

    tbl = index.resolve_table(dj_model.table, ctx)
    if tbl is None:
        unresolved.append(
            UnresolvedItem(
                file=rel_path,
                line=line,
                kind="db_access",
                reason=f"Table '{dj_model.table}' not in --tables whitelist",
            )
        )
        return

    if has_both:
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op="read",
                table=tbl,
                filter_columns=filter_cols,
                join_columns=join_cols,
                conditions=conditions,
            )
        )
        accesses.append(DbAccess(file=rel_path, line=line, function=fn, op="write", table=tbl))
    elif has_write or has_read:
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op="write" if has_write else "read",
                table=tbl,
                filter_columns=filter_cols,
                join_columns=join_cols,
                conditions=conditions,
            )
        )

    for ex_tbl, ex_fc, ex_conds in extra_accesses:
        rtbl = index.resolve_table(ex_tbl, ctx)
        if rtbl:
            accesses.append(
                DbAccess(
                    file=rel_path,
                    line=line,
                    function=fn,
                    op="read",
                    table=rtbl,
                    filter_columns=ex_fc,
                    conditions=ex_conds,
                )
            )


def _try_sqlalchemy_chain(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    consts: dict[str, str],
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem],
) -> bool:
    is_sa = (
        "db_session" in root_text
        or root_text in ("session", "db", "async_session")
        or scope.param_types.get(root_text) in ("Session", "AsyncSession", "scoped_session")
    )
    if not is_sa:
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
            sa_conds: list[str] = []
            joined_models: list[SqlAlchemyModelInfo] = []
            for mname, _, pos, kw in steps[1:]:
                if mname == "filter":
                    for p_arg in pos:
                        _extract_sa_filter(p_arg, src, primary, sa_fc, sa_conds)
                elif mname == "filter_by":
                    for k, v in kw.items():
                        sa_fc.append(k)
                        lit = _literal_str(v, src)
                        if lit is not None:
                            sa_conds.append(f"{k} = {lit}")
                elif mname in ("join", "outerjoin") and pos:
                    jname = node_text(pos[0], src).split(".")[0].strip()
                    if (
                        jname in index.sa_models
                        and jname != primary.name
                        and index.sa_models[jname] not in joined_models
                    ):
                        joined_models.append(index.sa_models[jname])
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
                        conditions=sa_conds,
                    )
                )
            for jm in joined_models:
                j_fc: list[str] = []
                j_conds: list[str] = []
                for mname, _, pos, _ in steps[1:]:
                    if mname == "filter":
                        for p_arg in pos:
                            _extract_sa_filter(p_arg, src, jm, j_fc, j_conds)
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
                            conditions=j_conds,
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
        return True

    if first_m in ("execute", "scalars", "scalar") and first_pos:
        sql_str = _resolve_sql_expr(first_pos[0], src, scope, consts, index)
        if sql_str and _SQL_KEYWORDS.search(sql_str):
            _extract_sql(sql_str, rel_path, line, fn, ctx, index, accesses, unresolved)
        return True

    return False


def extract_db_accesses(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> tuple[list[DbAccess], list[UnresolvedItem]]:
    """Extract db_accesses and db unresolved items from a Python file."""
    accesses: list[DbAccess] = []
    unresolved: list[UnresolvedItem] = []

    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = {**index.global_constants, **mod_consts}
    scope_cache: dict[int, FunctionScope] = {}

    def get_scope(node: Node) -> FunctionScope:
        snode = enclosing_scope_node(node) or tree.root_node
        sid = snode.start_byte
        if sid not in scope_cache:
            scope_cache[sid] = collect_scope(snode, src, consts)
        return scope_cache[sid]

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        scope = get_scope(node)
        root, steps = unwind_call_chain(node, src)
        if not steps:
            fn_short = node_text(node.child_by_field_name("function"), src).split(".")[-1]
            if fn_short in index.qs_factories:
                mname = index.qs_factories[fn_short]
                if mname in index.django_models and not index.django_models[mname].abstract:
                    tbl = index.resolve_table(index.django_models[mname].table, ctx)
                    if tbl:
                        accesses.append(
                            DbAccess(file=rel_path, line=line, function=fn, op="read", table=tbl)
                        )
            continue

        root_text = node_text(root, src)
        step_names = [s[0] for s in steps]

        dj_models, handled = _resolve_django_target(
            root,
            steps,
            step_names,
            node,
            rel_path,
            line,
            fn,
            src,
            scope,
            imap,
            index,
            ctx,
            accesses,
            unresolved,
        )
        if handled:
            continue
        if dj_models:
            for dj_model in dj_models:
                _extract_django_chain(
                    dj_model,
                    steps,
                    step_names,
                    rel_path,
                    line,
                    fn,
                    src,
                    scope,
                    consts,
                    index,
                    ctx,
                    accesses,
                    unresolved,
                )
            continue

        if _try_sqlalchemy_chain(
            root_text,
            steps,
            step_names,
            rel_path,
            line,
            fn,
            src,
            scope,
            consts,
            index,
            ctx,
            accesses,
            unresolved,
        ):
            continue

        if len(steps) == 1 and step_names[0] in ("execute", "executemany"):
            pos = steps[0][2]
            if pos and any(
                tok in root_text.lower() for tok in ("cursor", "cur", "conn", "connection", "db")
            ):
                sql_str = _resolve_sql_expr(pos[0], src, scope, consts, index)
                if sql_str and _SQL_KEYWORDS.search(sql_str):
                    _extract_sql(sql_str, rel_path, line, fn, ctx, index, accesses, unresolved)
                elif sql_str is None:
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="db_access",
                            reason="Dynamic SQL expression could not be resolved statically",
                        )
                    )
            continue

        if len(steps) == 1 and step_names[0] in (
            "similarity_search",
            "asimilarity_search",
            "max_marginal_relevance_search",
            "add_texts",
            "add_documents",
        ):
            if imap.has_package("langchain_google_alloydb_pg") or imap.has_package(
                "langchain_postgres"
            ):
                unresolved.append(
                    UnresolvedItem(
                        file=rel_path,
                        line=line,
                        kind="db_access",
                        reason="VectorStore table_name comes from configuration variable",
                    )
                )

    return accesses, unresolved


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
        guessed = _snake_to_model(vname, index.sa_models)
        if guessed:
            return index.sa_models[guessed]
    return None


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
                    lit = _literal_str(children[1], src)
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


def _resolve_sql_expr(
    node: Node,
    src: bytes,
    scope: FunctionScope,
    consts: dict[str, str],
    index: RepoIndex,
) -> str | None:
    sval = eval_string_expr(node, src, {**consts, **scope.var_strings})
    if sval is not None:
        return sval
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
        # text("SELECT ...")
        if fn_name == "text":
            pos, _ = call_args(node)
            if pos:
                return _resolve_sql_expr(pos[0], src, scope, consts, index)
    return None


def _extract_sql(
    sql_text: str,
    rel_path: str,
    line: int,
    fn: str,
    ctx: AnalyzerContext,
    index: RepoIndex,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem],
) -> None:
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

    filter_cols: list[str] = []
    conditions: list[str] = []
    where = parsed.find(sql_exp.Where)
    if where is not None:
        for col in where.find_all(sql_exp.Column):
            if col.name:
                filter_cols.append(col.name)
        for eq in where.find_all(sql_exp.EQ):
            if isinstance(eq.left, sql_exp.Column) and isinstance(
                eq.right, (sql_exp.Literal, sql_exp.Boolean)
            ):
                conditions.append(f"{eq.left.name} = {eq.right.sql()}")

    join_cols: list[str] = []
    for jn in parsed.find_all(sql_exp.Join):
        on_expr = jn.args.get("on")
        if on_expr is not None:
            for col in on_expr.find_all(sql_exp.Column):
                if col.name:
                    join_cols.append(col.name)

    for tbl in parsed.find_all(sql_exp.Table):
        if not tbl.name or tbl.name in cte_names:
            continue
        raw = f"{tbl.db}.{tbl.name}" if tbl.db else tbl.name
        t_name = index.resolve_table(raw, ctx)
        if t_name:
            accesses.append(
                DbAccess(
                    file=rel_path,
                    line=line,
                    function=fn,
                    op=op,
                    table=t_name,
                    filter_columns=filter_cols,
                    join_columns=join_cols,
                    conditions=conditions,
                )
            )
