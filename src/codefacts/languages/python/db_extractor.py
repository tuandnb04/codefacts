"""Python db_accesses extractor (Django ORM, SQLAlchemy, Raw SQL, VectorStore)."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping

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
        "_raw_delete",
        "save",
        "add",
        "remove",
        "set",
        "clear",
    }
)
_DJANGO_WRITE_PREFIXES = (
    "create_",
    "bulk_create_",
    "update_",
    "bulk_update_",
    "delete_",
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


def _resolve_through_model(
    expr_node: Node,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> DjangoModelInfo | None:
    """Resolve `Model.m2m_field.through` to a synthetic DjangoModelInfo."""
    if expr_node.type != "attribute":
        return None
    if node_text(expr_node.child_by_field_name("attribute"), src) != "through":
        return None
    m2m_attr = expr_node.child_by_field_name("object")
    if m2m_attr is None or m2m_attr.type != "attribute":
        return None
    m2m_field = node_text(m2m_attr.child_by_field_name("attribute"), src)
    model_n = m2m_attr.child_by_field_name("object")
    if model_n is None:
        return None
    mname = node_text(model_n, src).split(".")[-1]
    base_m = index.django_models.get(mname)
    if base_m is None:
        return None
    raw_tbl = f"{base_m.table}_{m2m_field}"
    tbl = index.resolve_table(raw_tbl, ctx, strict_whitelist=False) or raw_tbl
    return DjangoModelInfo(name=f"{mname}_{m2m_field}", app_label=base_m.app_label, table=tbl)


def _resolve_expr_model(
    expr_node: Node | None,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    *,
    allow_guess: bool = True,
    depth: int = 0,
) -> DjangoModelInfo | None:
    if expr_node is None or depth > 5:
        return None
    if expr_node.type == "parenthesized_expression" and expr_node.named_children:
        return _resolve_expr_model(
            expr_node.named_children[0], src, scope, index, allow_guess=allow_guess, depth=depth + 1
        )
    if expr_node.type == "call":
        fn_n = expr_node.child_by_field_name("function")
        fn_txt = node_text(fn_n, src)
        fn_short = fn_txt.split(".")[-1]
        pos, _ = call_args(expr_node)
        if fn_short == "super":
            cls_name = enclosing_class_name(expr_node, src)
            if cls_name in index.django_models:
                return index.django_models[cls_name]
        if fn_short in index.qs_factories:
            mname = index.qs_factories[fn_short]
            if mname in index.django_models:
                return index.django_models[mname]
        if fn_short in ("list", "tuple", "set") and pos:
            return _resolve_expr_model(
                pos[0], src, scope, index, allow_guess=allow_guess, depth=depth + 1
            )
        if fn_short == "get_model" and len(pos) >= 2:
            m_arg = strip_quotes(node_text(pos[1], src))
            if m_arg in index.django_models:
                return index.django_models[m_arg]
        if fn_n is not None and fn_n.type == "attribute":
            root, _steps = unwind_call_chain(expr_node, src)
            if root.type == "attribute":
                r_obj = root.child_by_field_name("object")
                r_attr = node_text(root.child_by_field_name("attribute"), src)
                r_obj_short = node_text(r_obj, src).split(".")[-1]
                if r_obj_short in index.django_models and (
                    r_attr in ("objects", "_default_manager")
                    or r_attr in index.django_models[r_obj_short].custom_managers
                ):
                    return index.django_models[r_obj_short]
                base_m = _resolve_expr_model(
                    r_obj, src, scope, index, allow_guess=False, depth=depth + 1
                )
                if base_m is not None:
                    tname = (
                        base_m.fk_targets.get(r_attr)
                        or base_m.m2m_targets.get(r_attr)
                        or index.reverse_relations.get((base_m.name, r_attr))
                    )
                    if tname and tname in index.django_models:
                        return index.django_models[tname]
            elif root != expr_node:
                return _resolve_expr_model(
                    root, src, scope, index, allow_guess=allow_guess, depth=depth + 1
                )
        return None
    if expr_node.type == "identifier":
        vname = node_text(expr_node, src)
        if vname == "self":
            cls_name = enclosing_class_name(expr_node, src)
            if cls_name in index.django_models:
                return index.django_models[cls_name]
            if cls_name in index.queryset_models:
                mname = index.queryset_models[cls_name]
                if mname in index.django_models:
                    return index.django_models[mname]
        if vname in scope.param_types:
            tname = scope.param_types[vname]
            if tname in index.django_models:
                return index.django_models[tname]
        if vname in scope.for_iterables:
            m = _resolve_expr_model(
                scope.for_iterables[vname],
                src,
                scope,
                index,
                allow_guess=allow_guess,
                depth=depth + 1,
            )
            if m is not None:
                return m
        if vname in scope.var_exprs:
            for rhs in scope.var_exprs[vname]:
                m = _resolve_expr_model(rhs, src, scope, index, allow_guess=False, depth=depth + 1)
                if m is not None:
                    return m
                rt = node_text(rhs, src)
                mname = rt.split(".")[0].split("(")[0].strip()
                if mname in index.django_models:
                    return index.django_models[mname]
        if allow_guess:
            guessed = _snake_to_model(vname, index.django_models)
            if guessed:
                return index.django_models[guessed]
    elif expr_node.type == "attribute":
        attr = node_text(expr_node.child_by_field_name("attribute"), src)
        obj = expr_node.child_by_field_name("object")
        base_m = _resolve_expr_model(
            obj, src, scope, index, allow_guess=allow_guess, depth=depth + 1
        )
        if base_m is not None:
            if attr in base_m.fk_targets and base_m.fk_targets[attr] in index.django_models:
                return index.django_models[base_m.fk_targets[attr]]
            if attr in base_m.m2m_targets and base_m.m2m_targets[attr] in index.django_models:
                return index.django_models[base_m.m2m_targets[attr]]
            rev = index.reverse_relations.get((base_m.name, attr))
            if rev and rev in index.django_models:
                return index.django_models[rev]
        if obj is not None and obj.type == "identifier":
            oname = node_text(obj, src)
            cls_t = scope.param_types.get(oname, "")
            if cls_t and (cls_t, attr) in index.class_attr_types:
                t_m = index.class_attr_types[(cls_t, attr)]
                if t_m in index.django_models:
                    return index.django_models[t_m]
        if allow_guess:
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
            if (model.name, f) in index.reverse_relations and (
                lookup == "isnull" or (rhs_node is not None and node_text(rhs_node, src) == "None")
            ):
                tname = index.reverse_relations.get((model.name, f))
                t_m = index.django_models.get(tname) if tname else None
                if t_m is not None and not t_m.abstract:
                    extra_accesses.append((t_m.table, [], []))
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

    # Cross-relation filter: emit intermediate models as well as leaf model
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
        if cur_model is not None and not cur_model.abstract and rel_seg != segs[-2]:
            extra_accesses.append((cur_model.table, [], []))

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


def _resolve_relation_path_models(
    start_model: DjangoModelInfo,
    path_str: str,
    index: RepoIndex,
) -> list[DjangoModelInfo]:
    """Walk a Django `__` relation path and return all traversed concrete models."""
    models: list[DjangoModelInfo] = []
    cur: DjangoModelInfo | None = start_model
    for seg in path_str.split("__"):
        if cur is None or not seg:
            break
        tname = (
            cur.fk_targets.get(seg)
            or cur.m2m_targets.get(seg)
            or index.reverse_relations.get((cur.name, seg))
        )
        cur = index.django_models.get(tname) if tname else None
        if cur is not None and not cur.abstract:
            models.append(cur)
    return models


def _extract_lookup_strings(
    arg_nodes: list[Node],
    src: bytes,
    scope: FunctionScope,
    consts: Mapping[str, str],
) -> list[str]:
    """Extract relation path strings from select_related/prefetch_related."""
    out: list[str] = []
    for arg in arg_nodes:
        s = eval_string_expr(arg, src, consts)
        if s:
            out.append(s)
        elif arg.type == "list_splat" and arg.named_children:
            inner = arg.named_children[0]
            if inner.type == "identifier":
                out.extend(scope.list_strings.get(node_text(inner, src), ()))
        elif arg.type == "call":
            fn_s = node_text(arg.child_by_field_name("function"), src).split(".")[-1]
            if fn_s == "Prefetch":
                ppos, pkw = call_args(arg)
                pnode = ppos[0] if ppos else pkw.get("lookup")
                if pnode is not None:
                    ps = eval_string_expr(pnode, src, consts)
                    if ps:
                        out.append(ps)
    return out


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
                for rhs in scope.var_exprs.get(r_obj_short, []):
                    th = _resolve_through_model(rhs, src, index, ctx)
                    if th is not None:
                        dj_models.append(th)
                        is_dj_chain = True
                        break
                if not is_dj_chain and r_obj_short and r_obj_short[0].isupper():
                    if imap.symbols.get(r_obj_short, ("", ""))[0].startswith("django."):
                        return [], True
                    if not index.django_models:
                        tbl_guess = (
                            index.resolve_table(r_obj_short.lower(), ctx, strict_whitelist=False)
                            or r_obj_short.lower()
                        )
                        dj_models.append(
                            DjangoModelInfo(name=r_obj_short, app_label="", table=tbl_guess)
                        )
                        is_dj_chain = True
                    else:
                        unresolved.append(
                            UnresolvedItem(
                                file=rel_path,
                                line=line,
                                kind="db_access",
                                reason=(
                                    f"Dynamic Django model '{r_obj_text}' "
                                    "cannot be statically resolved"
                                ),
                            )
                        )
                        return [], True
                elif not is_dj_chain and r_obj.type == "identifier":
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

    if not is_dj_chain and len(steps) == 1:
        inst_m = _resolve_expr_model(root, src, scope, index)
        if inst_m is not None and not inst_m.abstract:
            s0 = step_names[0]
            if s0 in ("save", "delete", "refresh_from_db") or (
                s0 in index.django_write_methods.get(inst_m.name, ())
                and s0.startswith(("save_", "delete_"))
            ):
                tbl = index.resolve_table(inst_m.table, ctx)
                if tbl:
                    op = "read" if s0 == "refresh_from_db" else "write"
                    accesses.append(
                        DbAccess(file=rel_path, line=line, function=fn, op=op, table=tbl)
                    )
                return [], True

    if not is_dj_chain and root.type == "call":
        r_fn = node_text(root.child_by_field_name("function"), src).split(".")[-1]
        if r_fn in index.qs_factories:
            mname = index.qs_factories[r_fn]
            if mname in index.django_models:
                return [index.django_models[mname]], False

    if not is_dj_chain and root.type == "identifier":
        r_txt = node_text(root, src)
        if r_txt == "self":
            cls_name = enclosing_class_name(node, src)
            mname = index.queryset_models.get(cls_name, "")
            if mname and mname in index.django_models:
                return [index.django_models[mname]], False
        if any(m in _DJANGO_READ_OPS or m in _DJANGO_WRITE_OPS for m in step_names):
            exp_m = _resolve_expr_model(root, src, scope, index, allow_guess=False)
            if exp_m is not None:
                return [exp_m], False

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
    consts: Mapping[str, str],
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
    model_writes = index.django_write_methods.get(dj_model.name, ())
    has_write = any(
        m in _DJANGO_WRITE_OPS or m.startswith(_DJANGO_WRITE_PREFIXES) or m in model_writes
        for m in step_names
    )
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
        elif mname in ("select_related", "prefetch_related"):
            for lpath in _extract_lookup_strings(pos, src, scope, consts):
                for rm in _resolve_relation_path_models(dj_model, lpath, index):
                    extra_accesses.append((rm.table, [], []))
        elif mname in ("values", "values_list", "annotate"):
            for arg_n in list(pos) + list(kw.values()):
                for sub_c in walk(arg_n):
                    if (
                        sub_c.type == "call"
                        and node_text(sub_c.child_by_field_name("function"), src).split(".")[-1]
                        == "F"
                    ):
                        fpos, _ = call_args(sub_c)
                        if fpos:
                            fpath = eval_string_expr(fpos[0], src, consts)
                            if fpath and "__" in fpath:
                                for rm in _resolve_relation_path_models(
                                    dj_model, "__".join(fpath.split("__")[:-1]), index
                                ):
                                    extra_accesses.append((rm.table, [], []))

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

    merged_extra: dict[str, tuple[list[str], list[str]]] = {}
    for ex_tbl, ex_fc, ex_conds in extra_accesses:
        rtbl = index.resolve_table(ex_tbl, ctx)
        if rtbl:
            fc_acc, cond_acc = merged_extra.setdefault(rtbl, ([], []))
            fc_acc.extend(ex_fc)
            cond_acc.extend(ex_conds)
    for rtbl, (fc_acc, cond_acc) in merged_extra.items():
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op="read",
                table=rtbl,
                filter_columns=fc_acc,
                conditions=cond_acc,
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
    consts: Mapping[str, str],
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
                        lit = _literal_str(v, src)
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

    if first_m in ("bulk_save_objects", "add_all") and first_pos:
        m_info = _resolve_sa_collection_model(first_pos[0], src, scope, index)
        if m_info is not None:
            tbl = index.resolve_table(m_info.table, ctx)
            if tbl:
                accesses.append(
                    DbAccess(file=rel_path, line=line, function=fn, op="write", table=tbl)
                )
        return True

    if first_m in ("bulk_insert_mappings", "bulk_update_mappings") and first_pos:
        mname = node_text(first_pos[0], src).split(".")[-1]
        if mname in index.sa_models:
            tbl = index.resolve_table(index.sa_models[mname].table, ctx)
            if tbl:
                accesses.append(
                    DbAccess(file=rel_path, line=line, function=fn, op="write", table=tbl)
                )
        return True

    if first_m in ("execute", "scalars", "scalar") and first_pos:
        if _try_sqlalchemy_v2(first_pos[0], rel_path, line, fn, src, scope, index, ctx, accesses):
            return True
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
    consts = ChainMap(mod_consts, index.global_constants)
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
            if fn_short == "prefetch_related_objects":
                ppos, _ = call_args(node)
                if len(ppos) >= 2:
                    obj_n = ppos[0]
                    if obj_n.type == "list" and obj_n.named_children:
                        obj_n = obj_n.named_children[0]
                    base_m = _resolve_expr_model(obj_n, src, scope, index, allow_guess=False)
                    if base_m is not None:
                        for lpath in _extract_lookup_strings(ppos[1:], src, scope, consts):
                            for rm in _resolve_relation_path_models(base_m, lpath, index):
                                rtbl = index.resolve_table(rm.table, ctx)
                                if rtbl:
                                    accesses.append(
                                        DbAccess(
                                            file=rel_path,
                                            line=line,
                                            function=fn,
                                            op="read",
                                            table=rtbl,
                                        )
                                    )
            elif fn_short in ("select", "update", "delete", "insert"):
                _try_sqlalchemy_v2(node, rel_path, line, fn, src, scope, index, ctx, accesses)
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
                if rhs.type == "call":
                    root_r, steps_r = unwind_call_chain(rhs, src)
                    for s_name, _, s_pos, _ in steps_r:
                        if s_name in ("query", "get", "scalars", "scalar") and s_pos:
                            qn = node_text(s_pos[0], src).split(".")[0].split("(")[-1].strip()
                            if qn in index.sa_models:
                                return index.sa_models[qn]
        guessed = _snake_to_model(vname, index.sa_models)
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
        guessed = _snake_to_model(vname, index.sa_models)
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


def _try_sqlalchemy_v2(
    expr_node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
) -> bool:
    """Handle SQLAlchemy 2.0 select(Model)/update(Model)/delete(Model)/insert(Model)."""
    target_node = expr_node
    if expr_node.type == "identifier":
        rhs_list = scope.var_exprs.get(node_text(expr_node, src), [])
        if not rhs_list:
            return False
        target_node = rhs_list[-1]
    if target_node.type != "call":
        return False
    root, steps = unwind_call_chain(target_node, src)
    root_call = root if root.type == "call" else target_node
    root_fn = node_text(root_call.child_by_field_name("function"), src).split(".")[-1]
    if root_fn not in ("select", "update", "delete", "insert"):
        return False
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
                lit = _literal_str(v, src)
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
    for jm in joined_models:
        j_tbl = index.resolve_table(jm.table, ctx)
        if j_tbl:
            accesses.append(DbAccess(file=rel_path, line=line, function=fn, op="read", table=j_tbl))
    return True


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
    consts: Mapping[str, str],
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
