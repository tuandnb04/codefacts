"""SQLAlchemy 1.x and 2.0 ORM/Core query and session write extraction."""

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    CallStep,
    FunctionScope,
    ImportMap,
    attr_parts,
    call_args,
    callee_text,
    field_text,
    node_text,
    unwind_call_chain,
    unwrap_parens,
    walk,
)
from codefacts.languages.python.db.common import DbCallContext, literal_str
from codefacts.languages.python.db.sql import describe_unresolved_sql, extract_sql, resolve_sql_expr
from codefacts.languages.python.indexing import SqlAlchemyModelInfo
from codefacts.languages.python.patterns import is_http_client_ctor
from codefacts.sql_extract import SQL_KEYWORDS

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
    # Disambiguate requests.Session from sqlalchemy.orm.Session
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
        callee_name = callee_text(rhs, src)
        callee_short = callee_name.split(".")[-1]
        if is_http_client_ctor(callee_name, imap) or callee_short in _NON_SA_CTORS:
            return True
    return False


_EXPLICIT_SA_SESSION_VARS = frozenset({"db_session", "sa_session", "sql_session"})
_CONTEXTUAL_SA_SESSION_VARS = frozenset({"session", "db", "async_session", "scoped_session"})


def _is_sqlalchemy_session_var(
    root_text: str,
    scope: FunctionScope,
    imap: ImportMap,
    src: bytes,
    *,
    has_sa_models: bool = False,
) -> bool:
    rhs_list = scope.var_exprs.get(root_text, [])
    if any(_is_non_sa_binding(rhs, imap, src) for rhs in rhs_list):
        return False
    param_type = scope.param_types.get(root_text, "")
    if param_type:
        return _is_sa_session_type_name(param_type, imap)
    for rhs in rhs_list:
        if rhs.type != "call":
            continue
        callee_short = callee_text(rhs, src).split(".")[-1]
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
    leaf_name = root_text.rsplit(".", 1)[-1]
    if leaf_name in _EXPLICIT_SA_SESSION_VARS:
        return imap.has_package("sqlalchemy") or has_sa_models
    if root_text in _CONTEXTUAL_SA_SESSION_VARS:
        return imap.has_package("sqlalchemy")
    return False


def _resolve_sa_arg_model(arg: Node, call: DbCallContext) -> SqlAlchemyModelInfo | None:
    unwrapped = unwrap_parens(arg)
    if unwrapped is None:
        return None
    if unwrapped.type in ("identifier", "attribute"):
        raw_ref = node_text(unwrapped, call.src).strip()
        ref = _normalize_model_ref(raw_ref, call.imap)
        resolved = call.index.resolve_sa_model(ref, call.rel_path, call.imap)
        if resolved is None and "." in ref:
            resolved = call.index.resolve_sa_model(
                ref.rsplit(".", 1)[0], call.rel_path, call.imap
            )
        return resolved
    if unwrapped.type == "call":
        direct = call.index.resolve_sa_model(
            callee_text(unwrapped, call.src), call.rel_path, call.imap
        )
        if direct is not None:
            return direct
        pos_args, _ = call_args(unwrapped)
        for sub_arg in pos_args:
            found = _resolve_sa_arg_model(sub_arg, call)
            if found is not None:
                return found
    return None


def _resolve_sa_expr_model(expr: Node, call: DbCallContext) -> SqlAlchemyModelInfo | None:
    src, scope, index, rel_path, imap = call.src, call.scope, call.index, call.rel_path, call.imap
    if expr.type == "call":
        return index.resolve_sa_model(callee_text(expr, src), rel_path, imap)
    if expr.type == "identifier":
        var_name = node_text(expr, src)
        if var_name in scope.param_types:
            resolved = index.resolve_sa_model(scope.param_types[var_name], rel_path, imap)
            if resolved is not None:
                return resolved
        if var_name in scope.var_exprs:
            for raw_rhs in scope.var_exprs[var_name]:
                rhs = unwrap_parens(raw_rhs) or raw_rhs
                resolved = _resolve_sa_arg_model(rhs, call)
                if resolved is not None:
                    return resolved
                if rhs.type == "call":
                    _root_rhs, steps_rhs = unwind_call_chain(rhs, src)
                    for step_name, _, step_pos, _ in steps_rhs:
                        if step_name in ("query", "get", "scalars", "scalar") and step_pos:
                            resolved = _resolve_sa_arg_model(step_pos[0], call)
                            if resolved is not None:
                                return resolved
        return index.guess_sa_model(var_name, rel_path, imap)
    return None


def _resolve_sa_collection_model(
    expr: Node,
    call: DbCallContext,
    depth: int = 0,
    visited: frozenset[str] = frozenset(),
) -> SqlAlchemyModelInfo | None:
    src, scope, index, rel_path, imap = call.src, call.scope, call.index, call.rel_path, call.imap
    if depth > 5:
        return None
    if expr.type in ("list_comprehension", "list", "tuple") and expr.named_children:
        for child in walk(expr.named_children[0]):
            if child.type == "call":
                model_ref = callee_text(child, src)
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
            resolved = _resolve_sa_collection_model(rhs, call, depth + 1, next_visited)
            if resolved is not None:
                return resolved
        return index.guess_sa_model(var_name, rel_path, imap)
    return None


def _matches_sa_model_obj(obj_name: str, model_name: str) -> bool:
    return (
        obj_name == model_name
        or obj_name == f"{model_name}.c"
        or obj_name.endswith((f".{model_name}", f".{model_name}.c"))
    )


def _extract_sa_join_cols(
    node: Node, src: bytes, model: SqlAlchemyModelInfo, join_cols: list[str]
) -> None:
    for cur in walk(node):
        if cur.type == "attribute":
            if _matches_sa_model_obj(field_text(cur, "object", src), model.name):
                join_cols.append(field_text(cur, "attribute", src))


def _extract_sa_filter(
    node: Node,
    src: bytes,
    primary: SqlAlchemyModelInfo,
    filter_cols: list[str],
    conditions: list[str],
) -> None:
    stack: list[tuple[Node, bool]] = [(node, False)]
    while stack:
        cur, negated = stack.pop()
        if cur.type == "unary_operator" and field_text(cur, "operator", src) == "~":
            for child in reversed(cur.named_children):
                stack.append((child, not negated))
            continue
        if cur.type == "comparison_operator":
            children = cur.named_children
            is_eq = any(not ch.is_named and ch.type == "==" for ch in cur.children)
            for idx, ch in enumerate(children):
                if ch.type != "attribute":
                    continue
                obj_name = field_text(ch, "object", src)
                if not _matches_sa_model_obj(obj_name, primary.name):
                    continue
                col = field_text(ch, "attribute", src)
                filter_cols.append(col)
                if is_eq and not negated and len(children) == 2:
                    other = children[1 - idx]
                    lit = literal_str(other, src)
                    if lit is not None:
                        conditions.append(f"{col} = {lit}")
        elif cur.type == "call":
            fn = cur.child_by_field_name("function")
            fn_short = callee_text(cur, src).split(".")[-1]
            if fn_short in ("not_", "not"):
                for child in reversed(cur.named_children):
                    stack.append((child, not negated))
                continue
            if fn is not None and fn.type == "attribute":
                attr = field_text(fn, "attribute", src)
                obj = fn.child_by_field_name("object")
                if (
                    attr in ("in_", "notin_", "ilike", "like", "is_", "isnot", "contains")
                    and obj is not None
                    and obj.type == "attribute"
                ):
                    obj_name = field_text(obj, "object", src)
                    if _matches_sa_model_obj(obj_name, primary.name):
                        col = field_text(obj, "attribute", src)
                        filter_cols.append(col)
        for child in reversed(cur.named_children):
            stack.append((child, negated))


def _resolve_joined_model(
    join_arg: Node,
    primary: SqlAlchemyModelInfo,
    call: DbCallContext,
    join_cols: list[str] | None,
) -> SqlAlchemyModelInfo | None:
    src, index, rel_path, imap = call.src, call.index, call.rel_path, call.imap
    if join_arg.type == "attribute":
        join_obj_ref, join_attr = attr_parts(join_arg, src)
        owner = index.resolve_sa_model(join_obj_ref, rel_path, imap)
        if owner is not None:
            rel_key = owner.relationship_keys.get(join_attr)
            joined_model = (
                index.orm.sa_models_by_file.get(rel_key)
                if rel_key is not None
                else index.resolve_sa_model(
                    owner.relationships.get(join_attr, ""), owner.rel_path or rel_path
                )
            )
            if joined_model is not None and owner.name == primary.name:
                fk_col = owner.fk_columns.get(joined_model.table.split(".")[-1])
                if fk_col and join_cols is not None:
                    join_cols.append(fk_col)
            return joined_model
        return None
    return index.resolve_sa_model(node_text(join_arg, src).split(".")[0].strip(), rel_path, imap)


def _emit_joined_accesses(
    joined_models: list[SqlAlchemyModelInfo],
    steps: list[CallStep],
    filter_step_names: tuple[str, ...],
    call: DbCallContext,
) -> None:
    for joined_model in joined_models:
        joined_filters: list[str] = []
        joined_joins: list[str] = []
        joined_conds: list[str] = []
        for step_name, _, pos_args, _ in steps:
            if step_name in filter_step_names:
                for pos_arg in pos_args:
                    _extract_sa_filter(
                        pos_arg, call.src, joined_model, joined_filters, joined_conds
                    )
            elif step_name in ("join", "outerjoin") and len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], call.src, joined_model, joined_joins)
        call.emit_table(
            joined_model.table,
            "read",
            filter_columns=joined_filters,
            join_columns=joined_joins,
            conditions=joined_conds,
            emit_unresolved=False,
        )


def _append_joined_model(
    target_node: Node,
    primary: SqlAlchemyModelInfo,
    call: DbCallContext,
    join_cols: list[str] | None,
    joined_models: list[SqlAlchemyModelInfo],
) -> None:
    joined_model = _resolve_joined_model(target_node, primary, call, join_cols)
    if (
        joined_model is not None
        and joined_model.name != primary.name
        and joined_model not in joined_models
    ):
        joined_models.append(joined_model)


def _collect_sa_option_joins(
    arg_node: Node,
    primary: SqlAlchemyModelInfo,
    call: DbCallContext,
    joined_models: list[SqlAlchemyModelInfo],
) -> None:
    for opt_call in walk(arg_node):
        if opt_call.type != "call":
            continue
        fn_short = callee_text(opt_call, call.src).split(".")[-1]
        if fn_short not in ("joinedload", "selectinload"):
            continue
        opt_pos_args, _ = call_args(opt_call)
        if opt_pos_args and opt_pos_args[0].type == "attribute":
            _append_joined_model(opt_pos_args[0], primary, call, None, joined_models)


def _collect_sa_chain_clauses(
    steps: list[CallStep],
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
            _append_joined_model(pos_args[0], primary, call, join_cols, joined_models)
            if len(pos_args) >= 2:
                _extract_sa_join_cols(pos_args[1], call.src, primary, join_cols)
        elif handle_options and step_name == "options" and pos_args:
            _collect_sa_option_joins(pos_args[0], primary, call, joined_models)
    return filter_cols, join_cols, conditions, joined_models


def _collect_sa2_chain(
    expr_node: Node,
    src: bytes,
    scope: FunctionScope,
    depth: int = 0,
    var_limits: Mapping[str, int] | None = None,
) -> tuple[Node, list[CallStep]] | None:
    """Resolve a SQLAlchemy 2.0 statement across multi-step variable reassignments."""
    if depth > 6:
        return None
    limits = var_limits if var_limits is not None else {}
    # In SA 2.0, stmt = select(T); stmt = stmt.where(...) stores reassignments sequentially
    # in scope.var_exprs[var]; walk backwards per variable via var_limits.
    if expr_node.type == "identifier":
        var_name = node_text(expr_node, src)
        rhs_list = scope.var_exprs.get(var_name, [])
        limit = limits.get(var_name, len(rhs_list))
        if limit <= 0 or not rhs_list:
            return None
        next_limits = {**limits, var_name: limit - 1}
        return _collect_sa2_chain(rhs_list[limit - 1], src, scope, depth + 1, next_limits)
    if expr_node.type != "call":
        return None
    root, steps = unwind_call_chain(expr_node, src)
    if root.type == "identifier":
        var_name = node_text(root, src)
        if var_name in scope.var_exprs:
            base = _collect_sa2_chain(root, src, scope, depth + 1, limits)
            if base is not None:
                base_root, base_steps = base
                return base_root, base_steps + steps
    root_call = root if root.type == "call" else expr_node
    root_fn = callee_text(root_call, src).split(".")[-1]
    if root_fn in ("select", "update", "delete", "insert"):
        return root_call, steps
    return None


def _normalize_model_ref(ref_text: str, imap: ImportMap) -> str:
    if "." in ref_text and ref_text.split(".")[0] not in imap.all_modules:
        return ref_text.split(".")[0]
    return ref_text


def _resolve_sa2_target(
    expr_node: Node, call: DbCallContext
) -> tuple[SqlAlchemyModelInfo, str, list[CallStep], list[SqlAlchemyModelInfo]] | None:
    collected = _collect_sa2_chain(expr_node, call.src, call.scope)
    if collected is not None:
        root_call, steps = collected
        root_fn = callee_text(root_call, call.src).split(".")[-1]
        root_pos_args, _ = call_args(root_call)
        if not root_pos_args:
            return None
        targets = root_pos_args if root_fn == "select" else root_pos_args[:1]
        models: list[SqlAlchemyModelInfo] = []
        seen_keys: set[tuple[str, str]] = set()
        for arg in targets:
            resolved = _resolve_sa_arg_model(arg, call)
            if resolved is not None and (resolved.rel_path, resolved.name) not in seen_keys:
                seen_keys.add((resolved.rel_path, resolved.name))
                models.append(resolved)
        if not models:
            return None
        return models[0], root_fn, steps, models[1:]

    if expr_node.type != "call":
        return None
    c_root, c_steps = unwind_call_chain(expr_node, call.src)
    if (
        c_root.type == "identifier"
        and c_steps
        and c_steps[0][0] in ("select", "insert", "update", "delete")
    ):
        t_name = node_text(c_root, call.src)
        primary = call.index.resolve_sa_model(t_name, call.rel_path, call.imap)
        if primary is not None:
            return primary, c_steps[0][0], c_steps[1:], []
    return None


def _emit_sa_query_chain(
    primary: SqlAlchemyModelInfo,
    op: str,
    steps: list[CallStep],
    filter_step_names: tuple[str, ...],
    call: DbCallContext,
    *,
    handle_options: bool = False,
    extra_models: list[SqlAlchemyModelInfo] | None = None,
) -> None:
    filter_cols, join_cols, conditions, joined_models = _collect_sa_chain_clauses(
        steps, filter_step_names, primary, call, handle_options=handle_options
    )
    if extra_models:
        seen = {(primary.rel_path, primary.name)} | {(m.rel_path, m.name) for m in joined_models}
        for m in extra_models:
            if (m.rel_path, m.name) not in seen:
                seen.add((m.rel_path, m.name))
                joined_models.append(m)
    call.emit_table(
        primary.table,
        op,
        filter_columns=filter_cols,
        join_columns=join_cols,
        conditions=conditions,
    )
    _emit_joined_accesses(joined_models, steps, filter_step_names, call)


def _try_sqlalchemy_v2(expr_node: Node, call: DbCallContext) -> bool:
    """Handle SQLAlchemy 2.0 select/update/delete/insert statements."""
    target = _resolve_sa2_target(expr_node, call)
    if target is None:
        return False
    primary, root_fn, steps, extra_models = target
    op = "read" if root_fn == "select" else "write"
    _emit_sa_query_chain(primary, op, steps, ("where", "filter"), call, extra_models=extra_models)
    return True


def _handle_sa_query(
    first_pos: list[Node],
    steps: list[CallStep],
    step_names: list[str],
    call: DbCallContext,
) -> None:
    sa_models_in_query: list[SqlAlchemyModelInfo] = []
    seen_keys: set[tuple[str, str]] = set()
    for arg in first_pos:
        resolved = _resolve_sa_arg_model(arg, call)
        if resolved is not None and (resolved.rel_path, resolved.name) not in seen_keys:
            seen_keys.add((resolved.rel_path, resolved.name))
            sa_models_in_query.append(resolved)

    if not sa_models_in_query:
        call.add_unresolved(
            f"SQLAlchemy model '{node_text(first_pos[0], call.src)}' could not be resolved"
        )
        return

    primary = sa_models_in_query[0]
    op = "write" if any(m in _SA_WRITE_TERMINALS for m in step_names) else "read"
    _emit_sa_query_chain(
        primary,
        op,
        steps[1:],
        ("filter",),
        call,
        handle_options=True,
        extra_models=sa_models_in_query[1:],
    )


def _handle_sa_get(first_pos: list[Node], call: DbCallContext) -> None:
    model_ref = node_text(first_pos[0], call.src)
    model_info = call.index.resolve_sa_model(model_ref, call.rel_path, call.imap)
    if model_info is not None:
        call.emit_table(model_info.table, "read", filter_columns=[model_info.pk_column])
    elif (
        len(first_pos) >= 2
        and call.imap.has_package("sqlalchemy")
        and first_pos[0].type in ("identifier", "attribute")
    ):
        call.add_unresolved(
            f"SQLAlchemy model '{node_text(first_pos[0], call.src)}' could not be resolved"
        )


def _handle_sa_bulk(first_method: str, first_pos: list[Node], call: DbCallContext) -> None:
    if first_method in ("bulk_save_objects", "add_all"):
        model_info = _resolve_sa_collection_model(first_pos[0], call)
        if model_info is not None:
            call.emit_table(model_info.table, "write")
    else:
        model_ref = node_text(first_pos[0], call.src)
        model_info = call.index.resolve_sa_model(model_ref, call.rel_path, call.imap)
        if model_info is not None:
            call.emit_table(model_info.table, "write")


def _handle_sa_execute(first_pos: list[Node], call: DbCallContext) -> None:
    if _try_sqlalchemy_v2(first_pos[0], call):
        return
    sql_str = resolve_sql_expr(first_pos[0], call)
    if sql_str and SQL_KEYWORDS.search(sql_str):
        extract_sql(sql_str, call)
    elif sql_str is None:
        call.add_unresolved(
            describe_unresolved_sql(first_pos[0], call, label="SQL or SQLAlchemy statement")
        )


def try_sqlalchemy_chain(
    root_text: str,
    steps: list[CallStep],
    step_names: list[str],
    call: DbCallContext,
) -> bool:
    """Handle SQLAlchemy session query, write, bulk, and execute chains."""
    if not _is_sqlalchemy_session_var(
        root_text,
        call.scope,
        call.imap,
        call.src,
        has_sa_models=bool(call.index.orm.sa_models_by_file),
    ):
        return False

    first_method, _, first_pos, _ = steps[0]
    if not first_pos:
        return False
    if first_method == "query":
        _handle_sa_query(first_pos, steps, step_names, call)
        return True
    if first_method in ("add", "merge", "delete"):
        model_info = _resolve_sa_expr_model(first_pos[0], call)
        if model_info is not None:
            call.emit_table(model_info.table, "write")
        else:
            call.add_unresolved(
                f"SQLAlchemy model '{node_text(first_pos[0], call.src)}' could not be resolved"
            )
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
