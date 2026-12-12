"""Django ORM model resolution and db_accesses extraction."""

from __future__ import annotations

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    enclosing_class_name,
    eval_string_expr,
    node_text,
    strip_quotes,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.db.common import literal_str, snake_to_model
from codefacts.languages.python.db.sql import extract_sql, resolve_sql_expr
from codefacts.languages.python.indexing import DjangoModelInfo, RepoIndex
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
_NON_QS_RETURNING_METHODS = frozenset(
    {
        "in_bulk",
        "count",
        "exists",
        "aggregate",
        "values",
        "values_list",
        "delete",
        "_raw_delete",
        "update",
        "bulk_update",
    }
)
_DICT_LIKE_CALLS = frozenset({"dict", "defaultdict", "OrderedDict", "model_to_dict"})


def is_non_queryset_rhs(rhs: Node, src: bytes) -> bool:
    """Return True if rhs clearly evaluates to a dict/list/scalar rather than a QuerySet."""
    if rhs.type in (
        "dictionary",
        "dictionary_comprehension",
        "set",
        "set_comprehension",
        "list",
        "list_comprehension",
        "tuple",
    ):
        return True
    if rhs.type == "call":
        _r_root, r_steps = unwind_call_chain(rhs, src)
        if r_steps and r_steps[-1][0] in _NON_QS_RETURNING_METHODS:
            return True
        if not r_steps:
            fn_s = node_text(rhs.child_by_field_name("function"), src).split(".")[-1]
            if fn_s in _DICT_LIKE_CALLS:
                return True
    return False


def resolve_through_model(
    expr_node: Node,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext | None = None,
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
    tbl = index.resolve_table(raw_tbl, ctx, strict_whitelist=False) if ctx is not None else raw_tbl
    return DjangoModelInfo(
        name=f"{mname}_{m2m_field}", app_label=base_m.app_label, table=tbl or raw_tbl
    )


def resolve_expr_model(
    expr_node: Node | None,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    *,
    allow_guess: bool = True,
    depth: int = 0,
    ctx: AnalyzerContext | None = None,
    for_queryset: bool = False,
) -> DjangoModelInfo | None:
    """Resolve an AST expression to its DjangoModelInfo if statically known."""
    if expr_node is None or depth > 5:
        return None
    if expr_node.type == "parenthesized_expression" and expr_node.named_children:
        return resolve_expr_model(
            expr_node.named_children[0],
            src,
            scope,
            index,
            allow_guess=allow_guess,
            depth=depth + 1,
            ctx=ctx,
            for_queryset=for_queryset,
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
        if (
            not for_queryset
            and fn_short in index.django_models
            and fn_n is not None
            and (
                fn_n.type == "identifier"
                or (
                    fn_n.type == "attribute"
                    and node_text(fn_n.child_by_field_name("object"), src) not in ("self", "cls")
                )
            )
        ):
            return index.django_models[fn_short]
        if fn_n is not None and fn_n.type == "attribute":
            fn_obj = fn_n.child_by_field_name("object")
            fn_obj_txt = node_text(fn_obj, src)
            if fn_obj_txt in ("self", "cls"):
                cls_name = enclosing_class_name(expr_node, src)
                mname = index.class_qs_factories.get((cls_name, fn_short), "")
                if mname in index.django_models:
                    return index.django_models[mname]
            else:
                obj_model = resolve_expr_model(
                    fn_obj, src, scope, index, allow_guess=False, depth=depth + 1, ctx=ctx
                )
                cls_t = (
                    obj_model.name
                    if obj_model is not None
                    else scope.param_types.get(fn_obj_txt, "")
                )
                if cls_t and (cls_t, fn_short) in index.class_qs_factories:
                    mname = index.class_qs_factories[(cls_t, fn_short)]
                    if mname in index.django_models:
                        return index.django_models[mname]
                elif fn_short in index.qs_factories:
                    mname = index.qs_factories[fn_short]
                    if mname in index.django_models:
                        return index.django_models[mname]
        elif fn_short in index.qs_factories:
            mname = index.qs_factories[fn_short]
            if mname in index.django_models:
                return index.django_models[mname]
        if fn_short in ("list", "tuple", "set") and pos:
            return resolve_expr_model(
                pos[0],
                src,
                scope,
                index,
                allow_guess=allow_guess,
                depth=depth + 1,
                ctx=ctx,
                for_queryset=for_queryset,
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
                if r_attr == "objects" and r_obj is not None:
                    th = resolve_through_model(r_obj, src, index, ctx)
                    if th is not None:
                        return th
                if r_obj_short in index.django_models and (
                    r_attr in ("objects", "_default_manager")
                    or r_attr in index.django_models[r_obj_short].custom_managers
                ):
                    return index.django_models[r_obj_short]
                base_m = resolve_expr_model(
                    r_obj, src, scope, index, allow_guess=False, depth=depth + 1, ctx=ctx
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
                return resolve_expr_model(
                    root,
                    src,
                    scope,
                    index,
                    allow_guess=allow_guess,
                    depth=depth + 1,
                    ctx=ctx,
                    for_queryset=for_queryset,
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
        if vname in scope.for_iterables and not for_queryset:
            m = resolve_expr_model(
                scope.for_iterables[vname],
                src,
                scope,
                index,
                allow_guess=allow_guess,
                depth=depth + 1,
                ctx=ctx,
                for_queryset=for_queryset,
            )
            if m is not None:
                return m
        if vname in scope.var_exprs:
            rhs_list = scope.var_exprs[vname]
            if for_queryset and all(is_non_queryset_rhs(r, src) for r in rhs_list):
                return None
            for rhs in rhs_list:
                if for_queryset and is_non_queryset_rhs(rhs, src):
                    continue
                m = resolve_expr_model(
                    rhs,
                    src,
                    scope,
                    index,
                    allow_guess=False,
                    depth=depth + 1,
                    ctx=ctx,
                    for_queryset=for_queryset,
                )
                if m is not None:
                    return m
                rt = node_text(rhs, src)
                if ".through" not in rt and not is_non_queryset_rhs(rhs, src):
                    mname = rt.split(".")[0].split("(")[0].strip()
                    if mname in index.django_models:
                        return index.django_models[mname]
        if allow_guess:
            guessed = snake_to_model(vname, index.django_models)
            if guessed:
                return index.django_models[guessed]
    elif expr_node.type == "attribute":
        attr = node_text(expr_node.child_by_field_name("attribute"), src)
        obj = expr_node.child_by_field_name("object")
        base_m = resolve_expr_model(
            obj, src, scope, index, allow_guess=allow_guess, depth=depth + 1, ctx=ctx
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
            guessed = snake_to_model(attr, index.django_models)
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
    extra_accesses: list[tuple[str, list[str], list[str], list[str]]],
    annotated_aliases: set[str] | None = None,
) -> None:
    if raw_key in ("defaults", "create_defaults"):
        return
    segs = raw_key.split("__")
    lookup = ""
    if len(segs) > 1 and segs[-1] in _DJANGO_LOOKUPS:
        lookup = segs.pop()

    if len(segs) == 1:
        f = segs[0]
        if (
            annotated_aliases
            and f in annotated_aliases
            and f not in model.fields
            and f != model.pk_column
        ):
            return
        if f in model.m2m_targets or (model.name, f) in index.reverse_relations:
            if (model.name, f) in index.reverse_relations and (
                lookup == "isnull" or (rhs_node is not None and node_text(rhs_node, src) == "None")
            ):
                tname = index.reverse_relations.get((model.name, f))
                t_m = index.django_models.get(tname) if tname else None
                if t_m is not None and not t_m.abstract:
                    extra_accesses.append((t_m.table, [], [], []))
            return
        if f == "pk":
            real_col = model.pk_column
        elif f in model.fk_columns:
            real_col = model.fk_columns[f]
        else:
            real_col = f
        filter_cols.append(real_col)
        if lookup in ("", "exact"):
            lit = literal_str(rhs_node, src)
            if lit is not None:
                conditions.append(f"{real_col} = {lit}")
        return

    seg0 = segs[0]
    if seg0 in model.fk_targets and len(segs) == 2 and segs[1] in ("pk", "id"):
        real_col = model.fk_columns.get(seg0, f"{seg0}_id")
        filter_cols.append(real_col)
        if lookup in ("", "exact"):
            lit = literal_str(rhs_node, src)
            if lit is not None:
                conditions.append(f"{real_col} = {lit}")
        return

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
            extra_accesses.append((cur_model.table, [], [], []))

    if cur_model is not None and not cur_model.abstract:
        leaf = segs[-1]
        t_col = cur_model.pk_column if leaf == "pk" else cur_model.fk_columns.get(leaf, leaf)
        t_conds: list[str] = []
        if lookup in ("", "exact"):
            lit = literal_str(rhs_node, src)
            if lit is not None:
                t_conds.append(f"{t_col} = {lit}")
        t_jc = [cur_model.pk_column] if seg0 in model.fk_columns else []
        extra_accesses.append((cur_model.table, [t_col], t_jc, t_conds))


def _extract_q_filters(
    q_node: Node,
    src: bytes,
    model: DjangoModelInfo,
    index: RepoIndex,
    filter_cols: list[str],
    join_cols: list[str],
    conditions: list[str],
    extra_accesses: list[tuple[str, list[str], list[str], list[str]]],
    annotated_aliases: set[str] | None = None,
) -> None:
    for node in walk(q_node):
        if (
            node.type == "call"
            and node_text(node.child_by_field_name("function"), src).split(".")[-1] == "Q"
        ):
            _, qkw = call_args(node)
            for k, v in qkw.items():
                _map_django_field(
                    model,
                    k,
                    v,
                    src,
                    index,
                    filter_cols,
                    join_cols,
                    conditions,
                    extra_accesses,
                    annotated_aliases=annotated_aliases,
                )


def resolve_relation_path_models(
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


def extract_lookup_strings(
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


def resolve_django_target(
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
                th_direct = resolve_through_model(r_obj, src, index, ctx)
                if th_direct is not None:
                    dj_models.append(th_direct)
                    is_dj_chain = True
                if not is_dj_chain:
                    for rhs in scope.var_exprs.get(r_obj_short, []):
                        th = resolve_through_model(rhs, src, index, ctx)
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
            base_m = resolve_expr_model(r_obj, src, scope, index, ctx=ctx)
            if base_m is not None:
                if (
                    r_attr in base_m.m2m_targets
                    and step_names
                    and all(s in ("add", "remove", "set", "clear") for s in step_names)
                ):
                    raw_m2m = f"{base_m.table}_{r_attr}"
                    m2m_tbl = index.resolve_table(raw_m2m, ctx, strict_whitelist=False) or raw_m2m
                    dj_models.append(
                        DjangoModelInfo(
                            name=f"{base_m.name}_{r_attr}",
                            app_label=base_m.app_label,
                            table=m2m_tbl,
                        )
                    )
                    is_dj_chain = True
                else:
                    target_name = index.reverse_relations.get(
                        (base_m.name, r_attr)
                    ) or base_m.m2m_targets.get(r_attr)
                    if target_name and target_name in index.django_models:
                        dj_models.append(index.django_models[target_name])
                        is_dj_chain = True

    if not is_dj_chain and len(steps) == 1:
        inst_m = resolve_expr_model(root, src, scope, index, ctx=ctx)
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
                else:
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="db_access",
                            reason=f"Table '{inst_m.table}' not in --tables whitelist",
                        )
                    )
                return [], True

    if not is_dj_chain and root.type == "call":
        r_fn_node = root.child_by_field_name("function")
        r_fn = node_text(r_fn_node, src).split(".")[-1]
        if (
            r_fn_node is not None
            and r_fn_node.type == "attribute"
            and node_text(r_fn_node.child_by_field_name("object"), src) in ("self", "cls")
        ):
            cls_name = enclosing_class_name(node, src)
            mname = index.class_qs_factories.get((cls_name, r_fn), "")
            if mname in index.django_models:
                return [index.django_models[mname]], False
        elif r_fn in index.qs_factories:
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
            if len(steps) == 1:
                s0_name, _, s0_pos, s0_kw = steps[0]
                if s0_name == "get" and not s0_kw:
                    if not s0_pos or not any("Q(" in node_text(a, src) for a in s0_pos):
                        return [], False
                elif s0_name == "values" and not s0_pos and not s0_kw:
                    if r_txt.endswith(("_map", "map", "dict", "mapping")):
                        return [], False
            exp_m = resolve_expr_model(
                root, src, scope, index, allow_guess=False, ctx=ctx, for_queryset=True
            )
            if exp_m is not None:
                return [exp_m], False

    return (dj_models if is_dj_chain else []), False


def extract_django_chain(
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
    """Emit DbAccess facts for a resolved Django ORM call chain."""
    if dj_model.abstract or step_names == ["none"]:
        return
    if "raw" in step_names:
        for mname, _, pos, _ in steps:
            if mname == "raw" and pos:
                sql_str = resolve_sql_expr(pos[0], src, scope, consts, index)
                if sql_str:
                    extract_sql(sql_str, rel_path, line, fn, ctx, index, accesses, unresolved)
                elif sql_str is None:
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="db_access",
                            reason="Dynamic raw SQL expression could not be resolved statically",
                        )
                    )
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
    extra_accesses: list[tuple[str, list[str], list[str], list[str]]] = []
    annotated_aliases: set[str] = {
        k for mname, _, _, kw in steps if mname == "annotate" for k in kw
    }

    for mname, _, pos, kw in steps:
        if mname in ("filter", "exclude", "get", "get_or_create", "update_or_create"):
            for k, v in kw.items():
                _map_django_field(
                    dj_model,
                    k,
                    v,
                    src,
                    index,
                    filter_cols,
                    join_cols,
                    conditions,
                    extra_accesses,
                    annotated_aliases=annotated_aliases,
                )
            for p_arg in pos:
                _extract_q_filters(
                    p_arg,
                    src,
                    dj_model,
                    index,
                    filter_cols,
                    join_cols,
                    conditions,
                    extra_accesses,
                    annotated_aliases=annotated_aliases,
                )
        elif mname in ("select_related", "prefetch_related"):
            for lpath in extract_lookup_strings(pos, src, scope, consts):
                for rm in resolve_relation_path_models(dj_model, lpath, index):
                    extra_accesses.append((rm.table, [], [], []))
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
                                for rm in resolve_relation_path_models(
                                    dj_model, "__".join(fpath.split("__")[:-1]), index
                                ):
                                    extra_accesses.append((rm.table, [], [], []))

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

    merged_extra: dict[str, tuple[list[str], list[str], list[str]]] = {}
    for ex_tbl, ex_fc, ex_jc, ex_conds in extra_accesses:
        rtbl = index.resolve_table(ex_tbl, ctx)
        if rtbl:
            fc_acc, jc_acc, cond_acc = merged_extra.setdefault(rtbl, ([], [], []))
            fc_acc.extend(ex_fc)
            jc_acc.extend(ex_jc)
            cond_acc.extend(ex_conds)
    for rtbl, (fc_acc, jc_acc, cond_acc) in merged_extra.items():
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op="read",
                table=rtbl,
                filter_columns=fc_acc,
                join_columns=jc_acc,
                conditions=cond_acc,
            )
        )
