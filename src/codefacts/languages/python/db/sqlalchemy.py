"""SQLAlchemy 1.x and 2.0 db_accesses extraction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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


@dataclass(frozen=True, init=False)
class _SaCallCtx:
    rel_path: str
    line: int
    fn: str
    src: bytes
    scope: FunctionScope
    imap: ImportMap
    consts: Mapping[str, str]
    index: RepoIndex
    ctx: AnalyzerContext
    accesses: list[DbAccess]
    unresolved: list[UnresolvedItem]

    def __init__(
        self,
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
    ) -> None:
        object.__setattr__(self, "rel_path", rel_path)
        object.__setattr__(self, "line", line)
        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "src", src)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "imap", imap)
        object.__setattr__(self, "consts", consts)
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "ctx", ctx)
        object.__setattr__(self, "accesses", accesses)
        object.__setattr__(self, "unresolved", unresolved)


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
            callee_short = node_text(rhs.child_by_field_name("function"), src).split(".")[-1]
            if callee_short in (
                "Session",
                "AsyncSession",
                "scoped_session",
                "sessionmaker",
                "async_sessionmaker",
                "SessionLocal",
            ) or callee_short.endswith(("Session", "sessionmaker")):
                return True
            if callee_short in ("connect", "begin") and imap.has_package("sqlalchemy"):
                return True
    return False


def _resolve_sa_expr_model(
    expr: Node, src: bytes, scope: FunctionScope, index: RepoIndex
) -> SqlAlchemyModelInfo | None:
    if expr.type == "call":
        model_name = node_text(expr.child_by_field_name("function"), src).split(".")[-1]
        if model_name in index.sa_models:
            return index.sa_models[model_name]
    if expr.type == "identifier":
        var_name = node_text(expr, src)
        if var_name in scope.param_types and scope.param_types[var_name] in index.sa_models:
            return index.sa_models[scope.param_types[var_name]]
        if var_name in scope.var_exprs:
            for rhs in scope.var_exprs[var_name]:
                rhs_text = node_text(rhs, src)
                model_name = rhs_text.split("(")[0].split(".")[-1].strip()
                if model_name in index.sa_models:
                    return index.sa_models[model_name]
                if rhs.type == "call":
                    _root_rhs, steps_rhs = unwind_call_chain(rhs, src)
                    for step_name, _, step_pos, _ in steps_rhs:
                        if step_name in ("query", "get", "scalars", "scalar") and step_pos:
                            query_model = (
                                node_text(step_pos[0], src).split(".")[0].split("(")[-1].strip()
                            )
                            if query_model in index.sa_models:
                                return index.sa_models[query_model]
        guessed = snake_to_model(var_name, index.sa_models)
        if guessed:
            return index.sa_models[guessed]
    return None


def _resolve_sa_collection_model(
    expr: Node, src: bytes, scope: FunctionScope, index: RepoIndex, depth: int = 0
) -> SqlAlchemyModelInfo | None:
    if depth > 5:
        return None
    if expr.type in ("list_comprehension", "list", "tuple") and expr.named_children:
        for child in walk(expr.named_children[0]):
            if child.type == "call":
                model_name = node_text(child.child_by_field_name("function"), src).split(".")[-1]
                if model_name in index.sa_models:
                    return index.sa_models[model_name]
    if expr.type == "identifier":
        var_name = node_text(expr, src)
        if var_name in scope.param_types and scope.param_types[var_name] in index.sa_models:
            return index.sa_models[scope.param_types[var_name]]
        for rhs in scope.var_exprs.get(var_name, []):
            resolved = _resolve_sa_collection_model(rhs, src, scope, index, depth + 1)
            if resolved is not None:
                return resolved
        guessed = snake_to_model(var_name, index.sa_models)
        if guessed:
            return index.sa_models[guessed]
    return None


def _extract_sa_join_cols(
    node: Node, src: bytes, model: SqlAlchemyModelInfo, join_cols: list[str]
) -> None:
    valid_objs = (model.name, f"{model.name}.c")
    for cur in walk(node):
        if cur.type == "attribute":
            if node_text(cur.child_by_field_name("object"), src) in valid_objs:
                join_cols.append(node_text(cur.child_by_field_name("attribute"), src))


def _extract_sa_filter(
    node: Node,
    src: bytes,
    primary: SqlAlchemyModelInfo,
    filter_cols: list[str],
    conditions: list[str],
) -> None:
    valid_objs = (primary.name, f"{primary.name}.c")
    for cur in walk(node):
        if cur.type == "comparison_operator":
            children = cur.named_children
            if len(children) >= 2 and children[0].type == "attribute":
                obj_name = node_text(children[0].child_by_field_name("object"), src)
                if obj_name not in valid_objs:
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
                    if obj_name not in valid_objs:
                        continue
                    col = node_text(obj.child_by_field_name("attribute"), src)
                    filter_cols.append(col)


def _resolve_joined_model(
    join_arg: Node,
    primary: SqlAlchemyModelInfo,
    src: bytes,
    index: RepoIndex,
    join_cols: list[str],
) -> SqlAlchemyModelInfo | None:
    if join_arg.type == "attribute":
        join_obj = node_text(join_arg.child_by_field_name("object"), src).split(".")[-1]
        join_attr = node_text(join_arg.child_by_field_name("attribute"), src)
        if join_obj in index.sa_models:
            target_model_name = index.sa_models[join_obj].relationships.get(join_attr, "")
            joined_model = index.sa_models.get(target_model_name)
            if joined_model is not None and join_obj == primary.name:
                fk_col = index.sa_models[join_obj].fk_columns.get(
                    joined_model.table.split(".")[-1]
                )
                if fk_col:
                    join_cols.append(fk_col)
            return joined_model
        return None
    return index.sa_models.get(node_text(join_arg, src).split(".")[0].strip())


def _emit_table_or_unresolved(
    raw_table: str,
    op: str,
    rel_path: str,
    line: int,
    fn: str,
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
    unresolved: list[UnresolvedItem] | None,
    *,
    filter_columns: list[str] | None = None,
    join_columns: list[str] | None = None,
    conditions: list[str] | None = None,
) -> None:
    table = index.resolve_table(raw_table, ctx)
    if table:
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op=op,
                table=table,
                filter_columns=filter_columns or [],
                join_columns=join_columns or [],
                conditions=conditions or [],
            )
        )
    elif unresolved is not None:
        unresolved.append(
            UnresolvedItem(
                file=rel_path,
                line=line,
                kind="db_access",
                reason=f"Table '{raw_table}' not in --tables whitelist",
            )
        )


def _emit_joined_accesses(
    joined_models: list[SqlAlchemyModelInfo],
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    filter_step_names: tuple[str, ...],
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
) -> None:
    for joined_model in joined_models:
        j_fc: list[str] = []
        j_jc: list[str] = []
        j_conds: list[str] = []
        for step_name, _, pos_args, _ in steps:
            if step_name in filter_step_names:
                for pos_arg in pos_args:
                    _extract_sa_filter(pos_arg, src, joined_model, j_fc, j_conds)
            elif step_name in ("join", "outerjoin") and len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], src, joined_model, j_jc)
        j_table = index.resolve_table(joined_model.table, ctx)
        if j_table:
            accesses.append(
                DbAccess(
                    file=rel_path,
                    line=line,
                    function=fn,
                    op="read",
                    table=j_table,
                    filter_columns=j_fc,
                    join_columns=j_jc,
                    conditions=j_conds,
                )
            )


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
        var_name = node_text(expr_node, src)
        rhs_list = scope.var_exprs.get(var_name, [])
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
        var_name = node_text(root, src)
        if var_name in scope.var_exprs:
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
        if expr_node.type == "call":
            c_root, c_steps = unwind_call_chain(expr_node, src)
            if (
                c_root.type == "identifier"
                and c_steps
                and c_steps[0][0] in ("select", "insert", "update", "delete")
            ):
                t_name = node_text(c_root, src)
                if t_name in index.sa_models:
                    primary = index.sa_models[t_name]
                    root_fn = c_steps[0][0]
                    steps = c_steps[1:]
                else:
                    return False
            else:
                return False
        else:
            return False
    else:
        root_call, steps = collected
        root_fn = node_text(root_call.child_by_field_name("function"), src).split(".")[-1]
        root_pos_args, _ = call_args(root_call)
        if not root_pos_args:
            return False
        model_name = node_text(root_pos_args[0], src).split(".")[0].strip()
        if model_name not in index.sa_models:
            return False
        primary = index.sa_models[model_name]
    op = "read" if root_fn == "select" else "write"
    filter_cols: list[str] = []
    join_cols: list[str] = []
    conditions: list[str] = []
    joined_models: list[SqlAlchemyModelInfo] = []
    for step_name, _, pos_args, kw_args in steps:
        if step_name in ("where", "filter"):
            for pos_arg in pos_args:
                _extract_sa_filter(pos_arg, src, primary, filter_cols, conditions)
        elif step_name == "filter_by":
            for key, value_node in kw_args.items():
                filter_cols.append(key)
                lit = literal_str(value_node, src)
                if lit is not None:
                    conditions.append(f"{key} = {lit}")
        elif step_name in ("join", "outerjoin") and pos_args:
            joined_model = _resolve_joined_model(pos_args[0], primary, src, index, join_cols)
            if (
                joined_model is not None
                and joined_model.name != primary.name
                and joined_model not in joined_models
            ):
                joined_models.append(joined_model)
            if len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], src, primary, join_cols)
    _emit_table_or_unresolved(
        primary.table,
        op,
        rel_path,
        line,
        fn,
        index,
        ctx,
        accesses,
        unresolved,
        filter_columns=filter_cols,
        join_columns=join_cols,
        conditions=conditions,
    )
    _emit_joined_accesses(
        joined_models, steps, ("where", "filter"), rel_path, line, fn, src, index, ctx, accesses
    )
    return True


def _handle_sa_query(
    first_pos: list[Node],
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    call: _SaCallCtx,
) -> None:
    sa_models_in_query = [
        call.index.sa_models[model_name]
        for arg in first_pos
        if (model_name := node_text(arg, call.src).split(".")[0].split("(")[-1].strip())
        in call.index.sa_models
    ]
    if not sa_models_in_query:
        call.unresolved.append(
            UnresolvedItem(
                file=call.rel_path,
                line=call.line,
                kind="db_access",
                reason=(
                    f"Dynamic SQLAlchemy model '{node_text(first_pos[0], call.src)}' "
                    "could not be statically resolved"
                ),
            )
        )
        return

    primary = sa_models_in_query[0]
    op = "write" if any(m in _SA_WRITE_TERMINALS for m in step_names) else "read"
    filter_cols: list[str] = []
    join_cols: list[str] = []
    conditions: list[str] = []
    joined_models: list[SqlAlchemyModelInfo] = []
    for step_name, _, pos_args, kw_args in steps[1:]:
        if step_name == "filter":
            for pos_arg in pos_args:
                _extract_sa_filter(pos_arg, call.src, primary, filter_cols, conditions)
        elif step_name == "filter_by":
            for key, value_node in kw_args.items():
                filter_cols.append(key)
                lit = literal_str(value_node, call.src)
                if lit is not None:
                    conditions.append(f"{key} = {lit}")
        elif step_name in ("join", "outerjoin") and pos_args:
            joined_model = _resolve_joined_model(
                pos_args[0], primary, call.src, call.index, join_cols
            )
            if (
                joined_model is not None
                and joined_model.name != primary.name
                and joined_model not in joined_models
            ):
                joined_models.append(joined_model)
            if len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], call.src, primary, join_cols)
        elif step_name == "options" and pos_args:
            for opt_call in walk(pos_args[0]):
                if opt_call.type == "call" and node_text(
                    opt_call.child_by_field_name("function"), call.src
                ).split(".")[-1] in ("joinedload", "selectinload"):
                    opt_pos_args, _ = call_args(opt_call)
                    if opt_pos_args and opt_pos_args[0].type == "attribute":
                        joined_model = _resolve_joined_model(
                            opt_pos_args[0], primary, call.src, call.index, []
                        )
                        if (
                            joined_model is not None
                            and joined_model.name != primary.name
                            and joined_model not in joined_models
                        ):
                            joined_models.append(joined_model)
    _emit_table_or_unresolved(
        primary.table,
        op,
        call.rel_path,
        call.line,
        call.fn,
        call.index,
        call.ctx,
        call.accesses,
        call.unresolved,
        filter_columns=filter_cols,
        join_columns=join_cols,
        conditions=conditions,
    )
    _emit_joined_accesses(
        joined_models,
        steps[1:],
        ("filter",),
        call.rel_path,
        call.line,
        call.fn,
        call.src,
        call.index,
        call.ctx,
        call.accesses,
    )


def _handle_sa_session_write(first_pos: list[Node], call: _SaCallCtx) -> None:
    model_info = _resolve_sa_expr_model(first_pos[0], call.src, call.scope, call.index)
    if model_info is not None:
        _emit_table_or_unresolved(
            model_info.table,
            "write",
            call.rel_path,
            call.line,
            call.fn,
            call.index,
            call.ctx,
            call.accesses,
            call.unresolved,
        )
    else:
        call.unresolved.append(
            UnresolvedItem(
                file=call.rel_path,
                line=call.line,
                kind="db_access",
                reason=(
                    f"Dynamic SQLAlchemy model '{node_text(first_pos[0], call.src)}' "
                    "could not be statically resolved"
                ),
            )
        )


def _handle_sa_get(first_pos: list[Node], call: _SaCallCtx) -> None:
    model_name = node_text(first_pos[0], call.src)
    if model_name in call.index.sa_models:
        model_info = call.index.sa_models[model_name]
        _emit_table_or_unresolved(
            model_info.table,
            "read",
            call.rel_path,
            call.line,
            call.fn,
            call.index,
            call.ctx,
            call.accesses,
            call.unresolved,
            filter_columns=[model_info.pk_column],
        )
    elif (
        len(first_pos) >= 2
        and call.imap.has_package("sqlalchemy")
        and first_pos[0].type in ("identifier", "attribute")
    ):
        call.unresolved.append(
            UnresolvedItem(
                file=call.rel_path,
                line=call.line,
                kind="db_access",
                reason=(
                    f"Dynamic SQLAlchemy model '{model_name}' could not be statically resolved"
                ),
            )
        )


def _handle_sa_bulk(first_method: str, first_pos: list[Node], call: _SaCallCtx) -> None:
    if first_method in ("bulk_save_objects", "add_all"):
        model_info = _resolve_sa_collection_model(first_pos[0], call.src, call.scope, call.index)
        if model_info is not None:
            _emit_table_or_unresolved(
                model_info.table,
                "write",
                call.rel_path,
                call.line,
                call.fn,
                call.index,
                call.ctx,
                call.accesses,
                call.unresolved,
            )
    else:
        model_name = node_text(first_pos[0], call.src).split(".")[-1]
        if model_name in call.index.sa_models:
            _emit_table_or_unresolved(
                call.index.sa_models[model_name].table,
                "write",
                call.rel_path,
                call.line,
                call.fn,
                call.index,
                call.ctx,
                call.accesses,
                call.unresolved,
            )


def _handle_sa_execute(first_pos: list[Node], call: _SaCallCtx) -> None:
    if try_sqlalchemy_v2(
        first_pos[0],
        call.rel_path,
        call.line,
        call.fn,
        call.src,
        call.scope,
        call.index,
        call.ctx,
        call.accesses,
        call.unresolved,
    ):
        return
    sql_str = resolve_sql_expr(first_pos[0], call.src, call.scope, call.consts, call.index)
    if sql_str and SQL_KEYWORDS.search(sql_str):
        extract_sql(
            sql_str,
            call.rel_path,
            call.line,
            call.fn,
            call.ctx,
            call.index,
            call.accesses,
            call.unresolved,
        )
    elif sql_str is None:
        call.unresolved.append(
            UnresolvedItem(
                file=call.rel_path,
                line=call.line,
                kind="db_access",
                reason="Dynamic SQL or SQLAlchemy statement could not be resolved statically",
            )
        )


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

    first_method, _, first_pos, _ = steps[0]
    if not first_pos:
        return False
    call = _SaCallCtx(
        rel_path=rel_path,
        line=line,
        fn=fn,
        src=src,
        scope=scope,
        imap=imap,
        consts=consts,
        index=index,
        ctx=ctx,
        accesses=accesses,
        unresolved=unresolved,
    )
    if first_method == "query":
        _handle_sa_query(first_pos, steps, step_names, call)
        return True
    if first_method in ("add", "merge", "delete"):
        _handle_sa_session_write(first_pos, call)
        return True
    if first_method == "get":
        _handle_sa_get(first_pos, call)
        return True
    if first_method in (
        "bulk_save_objects",
        "add_all",
        "bulk_insert_mappings",
        "bulk_update_mappings",
    ):
        _handle_sa_bulk(first_method, first_pos, call)
        return True
    if first_method in ("execute", "scalars", "scalar", "exec"):
        _handle_sa_execute(first_pos, call)
        return True
    return False
