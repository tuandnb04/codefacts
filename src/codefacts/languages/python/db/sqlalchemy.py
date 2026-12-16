"""SQLAlchemy 1.x and 2.0 db_accesses extraction."""

from __future__ import annotations

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    node_text,
    unwind_call_chain,
    unwrap_parens,
    walk,
)
from codefacts.languages.python.client_specs import is_http_client_ctor
from codefacts.languages.python.db.common import DbCallContext, literal_str, snake_to_model
from codefacts.languages.python.db.sql import SQL_KEYWORDS, extract_sql, resolve_sql_expr
from codefacts.languages.python.indexing import RepoIndex, SqlAlchemyModelInfo
from codefacts.schema import DbAccess, UnresolvedItem

_SA_WRITE_TERMINALS = frozenset({"delete", "update"})
_SA_SESSION_TYPES = frozenset(
    {
        "Session",
        "AsyncSession",
        "SessionLocal",
        "AsyncSessionLocal",
        "scoped_session",
        "Connection",
        "AsyncConnection",
    }
)


def _is_sa_session_type_name(param_type: str, imap: ImportMap) -> bool:
    if not param_type:
        return False
    # Disambiguate `requests.Session` from `sqlalchemy.orm.Session`.
    if param_type == "Session":
        return not imap.symbols.get("Session", ("", ""))[0].startswith("requests")
    if param_type in _SA_SESSION_TYPES:
        return True
    return param_type.endswith(("Session", "SessionLocal")) and not imap.symbols.get(
        param_type, ("", "")
    )[0].startswith(("requests", "aiohttp"))
_NON_SA_CTORS = frozenset(
    {
        "Redis",
        "StrictRedis",
        "from_url",
        "KafkaProducer",
        "AIOKafkaProducer",
        "Producer",
        "BlockingConnection",
        "SelectConnection",
        "dict",
        "list",
        "set",
    }
)


def _is_non_sa_binding(rhs: Node, imap: ImportMap, src: bytes) -> bool:
    if rhs.type in ("dictionary", "dictionary_comprehension", "list", "set", "tuple", "string"):
        return True
    if rhs.type == "call":
        callee_name = node_text(rhs.child_by_field_name("function"), src)
        callee_short = callee_name.split(".")[-1]
        if is_http_client_ctor(callee_name, imap) or callee_short in _NON_SA_CTORS:
            return True
    return False


def _has_explicit_sa_evidence(
    root_text: str, scope: FunctionScope, imap: ImportMap, src: bytes
) -> bool:
    param_type = scope.param_types.get(root_text, "")
    if _is_sa_session_type_name(param_type, imap):
        return True
    if param_type:
        return False

    for rhs in scope.var_exprs.get(root_text, []):
        if _is_non_sa_binding(rhs, imap, src):
            return False
        if rhs.type == "call":
            callee_name = node_text(rhs.child_by_field_name("function"), src)
            callee_short = callee_name.split(".")[-1]
            if (
                callee_short == "Session"
                and imap.symbols.get("Session", ("", ""))[0].startswith("requests")
            ):
                return False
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


_EXPLICIT_SA_SESSION_VARS = frozenset({"db_session", "sa_session", "sql_session"})
_CONTEXTUAL_SA_SESSION_VARS = frozenset({"session", "db", "async_session", "scoped_session"})


def is_sqlalchemy_session_var(
    root_text: str,
    scope: FunctionScope,
    imap: ImportMap,
    src: bytes,
) -> bool:
    """Return True if root_text is a SQLAlchemy Session/Connection variable."""
    rhs_list = scope.var_exprs.get(root_text, [])
    if any(_is_non_sa_binding(rhs, imap, src) for rhs in rhs_list):
        return False
    if _has_explicit_sa_evidence(root_text, scope, imap, src):
        return True
    param_type = scope.param_types.get(root_text, "")
    if param_type and not _is_sa_session_type_name(param_type, imap):
        return False
    leaf_name = root_text.rsplit(".", 1)[-1]
    if leaf_name in _EXPLICIT_SA_SESSION_VARS:
        return True
    if root_text in _CONTEXTUAL_SA_SESSION_VARS:
        return imap.has_package("sqlalchemy")
    return False


def _guess_sa_model(
    var_name: str, rel_path: str, imap: ImportMap, index: RepoIndex
) -> SqlAlchemyModelInfo | None:
    if not index.sa_models_by_file:
        return None
    scoped = index.get_scoped_sa_models(rel_path, imap)
    if scoped:
        guessed = snake_to_model(var_name, scoped)
        if guessed:
            return scoped[guessed]
    unique_models = {
        name: cands[0] for name, cands in index.sa_models_by_name.items() if len(cands) == 1
    }
    guessed = snake_to_model(var_name, unique_models)
    return unique_models[guessed] if guessed else None


def _resolve_sa_expr_model(
    expr: Node, src: bytes, scope: FunctionScope, index: RepoIndex, rel_path: str, imap: ImportMap
) -> SqlAlchemyModelInfo | None:
    if expr.type == "call":
        model_ref = node_text(expr.child_by_field_name("function"), src)
        return index.resolve_sa_model(model_ref, rel_path, imap)
    if expr.type == "identifier":
        var_name = node_text(expr, src)
        if var_name in scope.param_types:
            resolved = index.resolve_sa_model(scope.param_types[var_name], rel_path, imap)
            if resolved is not None:
                return resolved
        if var_name in scope.var_exprs:
            for raw_rhs in scope.var_exprs[var_name]:
                rhs = unwrap_parens(raw_rhs) or raw_rhs
                rhs_text = node_text(rhs, src)
                model_ref = rhs_text.split("(")[0].strip()
                resolved = index.resolve_sa_model(model_ref, rel_path, imap)
                if resolved is not None:
                    return resolved
                if rhs.type == "call":
                    _root_rhs, steps_rhs = unwind_call_chain(rhs, src)
                    for step_name, _, step_pos, _ in steps_rhs:
                        if step_name in ("query", "get", "scalars", "scalar") and step_pos:
                            query_ref = node_text(step_pos[0], src).split("(")[0].strip()
                            resolved = index.resolve_sa_model(query_ref, rel_path, imap)
                            if resolved is not None:
                                return resolved
        return _guess_sa_model(var_name, rel_path, imap, index)
    return None


def _resolve_sa_collection_model(
    expr: Node,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    rel_path: str,
    imap: ImportMap,
    depth: int = 0,
    visited: frozenset[str] = frozenset(),
) -> SqlAlchemyModelInfo | None:
    if depth > 5:
        return None
    if expr.type in ("list_comprehension", "list", "tuple") and expr.named_children:
        for child in walk(expr.named_children[0]):
            if child.type == "call":
                model_ref = node_text(child.child_by_field_name("function"), src)
                resolved = index.resolve_sa_model(model_ref, rel_path, imap)
                if resolved is not None:
                    return resolved
    if expr.type == "identifier":
        var_name = node_text(expr, src)
        if var_name in visited:
            return None
        if var_name in scope.param_types:
            resolved = index.resolve_sa_model(scope.param_types[var_name], rel_path, imap)
            if resolved is not None:
                return resolved
        next_visited = visited | {var_name}
        for rhs in scope.var_exprs.get(var_name, []):
            resolved = _resolve_sa_collection_model(
                rhs, src, scope, index, rel_path, imap, depth + 1, next_visited
            )
            if resolved is not None:
                return resolved
        return _guess_sa_model(var_name, rel_path, imap, index)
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
    rel_path: str,
    imap: ImportMap,
    join_cols: list[str],
) -> SqlAlchemyModelInfo | None:
    if join_arg.type == "attribute":
        join_obj_ref = node_text(join_arg.child_by_field_name("object"), src)
        join_attr = node_text(join_arg.child_by_field_name("attribute"), src)
        owner = index.resolve_sa_model(join_obj_ref, rel_path, imap)
        if owner is not None:
            rel_key = owner.relationship_keys.get(join_attr)
            joined_model = (
                index.sa_models_by_file.get(rel_key)
                if rel_key is not None
                else index.resolve_sa_model(
                    owner.relationships.get(join_attr, ""), owner.rel_path or rel_path
                )
            )
            if joined_model is not None and owner.name == primary.name:
                fk_col = owner.fk_columns.get(joined_model.table.split(".")[-1])
                if fk_col:
                    join_cols.append(fk_col)
            return joined_model
        return None
    return index.resolve_sa_model(node_text(join_arg, src).split(".")[0].strip(), rel_path, imap)


def _emit_table_or_unresolved(
    raw_table: str,
    op: str,
    call: DbCallContext,
    *,
    filter_columns: list[str] | None = None,
    join_columns: list[str] | None = None,
    conditions: list[str] | None = None,
) -> None:
    table = call.index.resolve_table(raw_table, call.ctx)
    if table:
        call.accesses.append(
            DbAccess(
                file=call.rel_path,
                line=call.line,
                function=call.fn,
                op=op,
                table=table,
                filter_columns=filter_columns or [],
                join_columns=join_columns or [],
                conditions=conditions or [],
            )
        )
    else:
        call.unresolved.append(
            UnresolvedItem(
                file=call.rel_path,
                line=call.line,
                kind="db_access",
                reason=f"Table '{raw_table}' not in --tables whitelist",
            )
        )


def _emit_joined_accesses(
    joined_models: list[SqlAlchemyModelInfo],
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    filter_step_names: tuple[str, ...],
    call: DbCallContext,
) -> None:
    for joined_model in joined_models:
        j_fc: list[str] = []
        j_jc: list[str] = []
        j_conds: list[str] = []
        for step_name, _, pos_args, _ in steps:
            if step_name in filter_step_names:
                for pos_arg in pos_args:
                    _extract_sa_filter(pos_arg, call.src, joined_model, j_fc, j_conds)
            elif step_name in ("join", "outerjoin") and len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], call.src, joined_model, j_jc)
        j_table = call.index.resolve_table(joined_model.table, call.ctx)
        if j_table:
            call.accesses.append(
                DbAccess(
                    file=call.rel_path,
                    line=call.line,
                    function=call.fn,
                    op="read",
                    table=j_table,
                    filter_columns=j_fc,
                    join_columns=j_jc,
                    conditions=j_conds,
                )
            )


def _collect_sa_chain_clauses(
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    filter_step_names: tuple[str, ...],
    primary: SqlAlchemyModelInfo,
    call: DbCallContext,
    *,
    handle_options: bool = False,
) -> tuple[list[str], list[str], list[str], list[SqlAlchemyModelInfo]]:
    filter_cols: list[str] = []
    join_cols: list[str] = []
    conditions: list[str] = []
    joined_models: list[SqlAlchemyModelInfo] = []
    for step_name, _, pos_args, kw_args in steps:
        if step_name in filter_step_names:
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
                pos_args[0], primary, call.src, call.index, call.rel_path, call.imap, join_cols
            )
            if (
                joined_model is not None
                and joined_model.name != primary.name
                and joined_model not in joined_models
            ):
                joined_models.append(joined_model)
            if len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], call.src, primary, join_cols)
        elif handle_options and step_name == "options" and pos_args:
            for opt_call in walk(pos_args[0]):
                if opt_call.type == "call" and node_text(
                    opt_call.child_by_field_name("function"), call.src
                ).split(".")[-1] in ("joinedload", "selectinload"):
                    opt_pos_args, _ = call_args(opt_call)
                    if opt_pos_args and opt_pos_args[0].type == "attribute":
                        joined_model = _resolve_joined_model(
                            opt_pos_args[0],
                            primary,
                            call.src,
                            call.index,
                            call.rel_path,
                            call.imap,
                            [],
                        )
                        if (
                            joined_model is not None
                            and joined_model.name != primary.name
                            and joined_model not in joined_models
                        ):
                            joined_models.append(joined_model)
    return filter_cols, join_cols, conditions, joined_models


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
    # In SA 2.0, `stmt = select(T); stmt = stmt.where(...)` stores reassignments sequentially
    # in `scope.var_exprs[var]`; walk backwards via `var_idx` to reconstruct the chain.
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


def _try_sqlalchemy_v2(expr_node: Node, call: DbCallContext) -> bool:
    """Handle SQLAlchemy 2.0 select(Model)/update(Model)/delete(Model)/insert(Model)."""
    collected = _collect_sa2_chain(expr_node, call.src, call.scope)
    if collected is None:
        if expr_node.type == "call":
            c_root, c_steps = unwind_call_chain(expr_node, call.src)
            if (
                c_root.type == "identifier"
                and c_steps
                and c_steps[0][0] in ("select", "insert", "update", "delete")
            ):
                t_name = node_text(c_root, call.src)
                primary_cand = call.index.resolve_sa_model(t_name, call.rel_path, call.imap)
                if primary_cand is not None:
                    primary = primary_cand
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
        root_fn = node_text(root_call.child_by_field_name("function"), call.src).split(".")[-1]
        root_pos_args, _ = call_args(root_call)
        if not root_pos_args:
            return False
        model_ref = node_text(root_pos_args[0], call.src).strip()
        if "." in model_ref and model_ref.split(".")[0] not in call.imap.all_modules:
            model_ref = model_ref.split(".")[0]
        primary_cand = call.index.resolve_sa_model(model_ref, call.rel_path, call.imap)
        if primary_cand is None:
            return False
        primary = primary_cand
    op = "read" if root_fn == "select" else "write"
    filter_cols, join_cols, conditions, joined_models = _collect_sa_chain_clauses(
        steps, ("where", "filter"), primary, call
    )
    _emit_table_or_unresolved(
        primary.table,
        op,
        call,
        filter_columns=filter_cols,
        join_columns=join_cols,
        conditions=conditions,
    )
    _emit_joined_accesses(joined_models, steps, ("where", "filter"), call)
    return True


def _handle_sa_query(
    first_pos: list[Node],
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    call: DbCallContext,
) -> None:
    sa_models_in_query: list[SqlAlchemyModelInfo] = []
    for arg in first_pos:
        arg_text = node_text(arg, call.src).split("(")[-1].strip()
        if "." in arg_text and arg_text.split(".")[0] not in call.imap.all_modules:
            arg_text = arg_text.split(".")[0]
        resolved = call.index.resolve_sa_model(arg_text, call.rel_path, call.imap)
        if resolved is not None:
            sa_models_in_query.append(resolved)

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
    filter_cols, join_cols, conditions, joined_models = _collect_sa_chain_clauses(
        steps[1:], ("filter",), primary, call, handle_options=True
    )
    _emit_table_or_unresolved(
        primary.table,
        op,
        call,
        filter_columns=filter_cols,
        join_columns=join_cols,
        conditions=conditions,
    )
    _emit_joined_accesses(joined_models, steps[1:], ("filter",), call)


def _handle_sa_session_write(first_pos: list[Node], call: DbCallContext) -> None:
    model_info = _resolve_sa_expr_model(
        first_pos[0], call.src, call.scope, call.index, call.rel_path, call.imap
    )
    if model_info is not None:
        _emit_table_or_unresolved(model_info.table, "write", call)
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


def _handle_sa_get(first_pos: list[Node], call: DbCallContext) -> None:
    model_ref = node_text(first_pos[0], call.src)
    model_info = call.index.resolve_sa_model(model_ref, call.rel_path, call.imap)
    if model_info is not None:
        _emit_table_or_unresolved(
            model_info.table, "read", call, filter_columns=[model_info.pk_column]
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
                    f"Dynamic SQLAlchemy model '{model_ref}' could not be statically resolved"
                ),
            )
        )


def _handle_sa_bulk(first_method: str, first_pos: list[Node], call: DbCallContext) -> None:
    if first_method in ("bulk_save_objects", "add_all"):
        model_info = _resolve_sa_collection_model(
            first_pos[0], call.src, call.scope, call.index, call.rel_path, call.imap
        )
        if model_info is not None:
            _emit_table_or_unresolved(model_info.table, "write", call)
    else:
        model_ref = node_text(first_pos[0], call.src)
        model_info = call.index.resolve_sa_model(model_ref, call.rel_path, call.imap)
        if model_info is not None:
            _emit_table_or_unresolved(model_info.table, "write", call)


def _handle_sa_execute(first_pos: list[Node], call: DbCallContext) -> None:
    if _try_sqlalchemy_v2(first_pos[0], call):
        return
    sql_str = resolve_sql_expr(
        first_pos[0],
        call.src,
        call.scope,
        call.consts,
        call.index,
        rel_path=call.rel_path,
        imap=call.imap,
    )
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
    call: DbCallContext,
) -> bool:
    """Handle SQLAlchemy session.query / add / get / bulk_* / execute chains."""
    if not is_sqlalchemy_session_var(root_text, call.scope, call.imap, call.src):
        return False

    first_method, _, first_pos, _ = steps[0]
    if not first_pos:
        return False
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
