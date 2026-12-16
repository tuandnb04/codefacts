"""Django ORM model, queryset, and call-target resolution helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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
from codefacts.languages.python.db.common import snake_to_model
from codefacts.languages.python.indexing import DjangoModelInfo, RepoIndex
from codefacts.schema import DbAccess, UnresolvedItem

DJANGO_READ_OPS = frozenset(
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
DJANGO_WRITE_OPS = frozenset(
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


@dataclass(frozen=True)
class DjangoCallContext:
    """Shared per-call-site state passed across Django target resolution and emission."""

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


def iter_q_calls(node: Node, src: bytes) -> list[Node]:
    """Return all `Q(...)` call AST nodes nested within `node`."""
    return [
        cur
        for cur in walk(node)
        if cur.type == "call"
        and node_text(cur.child_by_field_name("function"), src).split(".")[-1] == "Q"
    ]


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
        _root, steps = unwind_call_chain(rhs, src)
        if steps and steps[-1][0] in _NON_QS_RETURNING_METHODS:
            return True
        if not steps:
            fn_short = node_text(rhs.child_by_field_name("function"), src).split(".")[-1]
            if fn_short in _DICT_LIKE_CALLS:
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
    model_node = m2m_attr.child_by_field_name("object")
    if model_node is None:
        return None
    model_name = node_text(model_node, src).split(".")[-1]
    base_model = index.django_models.get(model_name)
    if base_model is None:
        return None
    raw_table = f"{base_model.table}_{m2m_field}"
    table = (
        index.resolve_table(raw_table, ctx, strict_whitelist=False)
        if ctx is not None
        else raw_table
    )
    return DjangoModelInfo(
        name=f"{model_name}_{m2m_field}", app_label=base_model.app_label, table=table or raw_table
    )


def _resolve_qs_factory_model(
    fn_node: Node | None,
    fn_short: str,
    expr_node: Node,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    depth: int,
    ctx: AnalyzerContext | None,
) -> DjangoModelInfo | None:
    if fn_node is not None and fn_node.type == "attribute":
        fn_obj = fn_node.child_by_field_name("object")
        fn_obj_text = node_text(fn_obj, src)
        if fn_obj_text in ("self", "cls"):
            cls_name = enclosing_class_name(expr_node, src)
            model_name = index.class_qs_factories.get((cls_name, fn_short), "")
            return index.django_models.get(model_name)
        obj_model = resolve_expr_model(
            fn_obj, src, scope, index, allow_guess=False, depth=depth + 1, ctx=ctx
        )
        cls_type = (
            obj_model.name if obj_model is not None else scope.param_types.get(fn_obj_text, "")
        )
        if cls_type and (cls_type, fn_short) in index.class_qs_factories:
            model_name = index.class_qs_factories[(cls_type, fn_short)]
            return index.django_models.get(model_name)
        if fn_short in index.qs_factories:
            return index.django_models.get(index.qs_factories[fn_short])
        return None
    if fn_short in index.qs_factories:
        return index.django_models.get(index.qs_factories[fn_short])
    return None


def _resolve_call_model(
    expr_node: Node,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    *,
    allow_guess: bool,
    depth: int,
    ctx: AnalyzerContext | None,
    for_queryset: bool,
) -> DjangoModelInfo | None:
    fn_node = expr_node.child_by_field_name("function")
    fn_short = node_text(fn_node, src).split(".")[-1]
    pos_args, _ = call_args(expr_node)
    if fn_short == "super":
        cls_name = enclosing_class_name(expr_node, src)
        if cls_name in index.django_models:
            return index.django_models[cls_name]
    if (
        not for_queryset
        and fn_short in index.django_models
        and fn_node is not None
        and (
            fn_node.type == "identifier"
            or (
                fn_node.type == "attribute"
                and node_text(fn_node.child_by_field_name("object"), src) not in ("self", "cls")
            )
        )
    ):
        return index.django_models[fn_short]
    qs_model = _resolve_qs_factory_model(
        fn_node, fn_short, expr_node, src, scope, index, depth, ctx
    )
    if qs_model is not None:
        return qs_model
    if fn_short in ("list", "tuple", "set") and pos_args:
        return resolve_expr_model(
            pos_args[0],
            src,
            scope,
            index,
            allow_guess=allow_guess,
            depth=depth + 1,
            ctx=ctx,
            for_queryset=for_queryset,
        )
    if fn_short == "get_model" and len(pos_args) >= 2:
        model_arg = strip_quotes(node_text(pos_args[1], src))
        if model_arg in index.django_models:
            return index.django_models[model_arg]
    if fn_node is not None and fn_node.type == "attribute":
        root, _steps = unwind_call_chain(expr_node, src)
        if root.type == "attribute":
            root_obj = root.child_by_field_name("object")
            root_attr = node_text(root.child_by_field_name("attribute"), src)
            root_obj_short = node_text(root_obj, src).split(".")[-1]
            if root_attr == "objects" and root_obj is not None:
                through_model = resolve_through_model(root_obj, src, index, ctx)
                if through_model is not None:
                    return through_model
            if root_obj_short in index.django_models and (
                root_attr in ("objects", "_default_manager")
                or root_attr in index.django_models[root_obj_short].custom_managers
            ):
                return index.django_models[root_obj_short]
            base_model = resolve_expr_model(
                root_obj, src, scope, index, allow_guess=False, depth=depth + 1, ctx=ctx
            )
            if base_model is not None:
                target_name = (
                    base_model.fk_targets.get(root_attr)
                    or base_model.m2m_targets.get(root_attr)
                    or index.reverse_relations.get((base_model.name, root_attr))
                )
                if target_name and target_name in index.django_models:
                    return index.django_models[target_name]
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


def _resolve_identifier_model(
    expr_node: Node,
    src: bytes,
    scope: FunctionScope,
    index: RepoIndex,
    *,
    allow_guess: bool,
    depth: int,
    ctx: AnalyzerContext | None,
    for_queryset: bool,
) -> DjangoModelInfo | None:
    var_name = node_text(expr_node, src)
    if var_name == "self":
        cls_name = enclosing_class_name(expr_node, src)
        if cls_name in index.django_models:
            return index.django_models[cls_name]
        if cls_name in index.queryset_models:
            model_name = index.queryset_models[cls_name]
            if model_name in index.django_models:
                return index.django_models[model_name]
    if var_name in scope.param_types:
        target_name = scope.param_types[var_name]
        if target_name in index.django_models:
            return index.django_models[target_name]
    if var_name in scope.for_iterables and not for_queryset:
        iter_model = resolve_expr_model(
            scope.for_iterables[var_name],
            src,
            scope,
            index,
            allow_guess=allow_guess,
            depth=depth + 1,
            ctx=ctx,
            for_queryset=for_queryset,
        )
        if iter_model is not None:
            return iter_model
    if var_name in scope.var_exprs:
        rhs_list = scope.var_exprs[var_name]
        # Reject dict/list results (e.g. `orders = Model.objects.in_bulk(...)`) so `orders.get(1)`
        # is not mistaken for a QuerySet.get() database read.
        if for_queryset and all(is_non_queryset_rhs(rhs, src) for rhs in rhs_list):
            return None
        for rhs in rhs_list:
            if for_queryset and is_non_queryset_rhs(rhs, src):
                continue
            rhs_model = resolve_expr_model(
                rhs,
                src,
                scope,
                index,
                allow_guess=False,
                depth=depth + 1,
                ctx=ctx,
                for_queryset=for_queryset,
            )
            if rhs_model is not None:
                return rhs_model
            rhs_text = node_text(rhs, src)
            if ".through" not in rhs_text and not is_non_queryset_rhs(rhs, src):
                model_name = rhs_text.split(".")[0].split("(")[0].strip()
                if model_name in index.django_models:
                    return index.django_models[model_name]
    if allow_guess:
        guessed = snake_to_model(var_name, index.django_models)
        if guessed:
            return index.django_models[guessed]
    return None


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
        return _resolve_call_model(
            expr_node,
            src,
            scope,
            index,
            allow_guess=allow_guess,
            depth=depth,
            ctx=ctx,
            for_queryset=for_queryset,
        )
    if expr_node.type == "identifier":
        return _resolve_identifier_model(
            expr_node,
            src,
            scope,
            index,
            allow_guess=allow_guess,
            depth=depth,
            ctx=ctx,
            for_queryset=for_queryset,
        )
    if expr_node.type == "attribute":
        attr = node_text(expr_node.child_by_field_name("attribute"), src)
        obj = expr_node.child_by_field_name("object")
        base_model = resolve_expr_model(
            obj, src, scope, index, allow_guess=allow_guess, depth=depth + 1, ctx=ctx
        )
        if base_model is not None:
            if attr in base_model.fk_targets and base_model.fk_targets[attr] in index.django_models:
                return index.django_models[base_model.fk_targets[attr]]
            if (
                attr in base_model.m2m_targets
                and base_model.m2m_targets[attr] in index.django_models
            ):
                return index.django_models[base_model.m2m_targets[attr]]
            rev = index.reverse_relations.get((base_model.name, attr))
            if rev and rev in index.django_models:
                return index.django_models[rev]
        if obj is not None and obj.type == "identifier":
            obj_name = node_text(obj, src)
            cls_type = scope.param_types.get(obj_name, "")
            if cls_type and (cls_type, attr) in index.class_attr_types:
                target_model = index.class_attr_types[(cls_type, attr)]
                if target_model in index.django_models:
                    return index.django_models[target_model]
        if allow_guess:
            guessed = snake_to_model(attr, index.django_models)
            if guessed:
                return index.django_models[guessed]
    return None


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
        target_name = (
            cur.fk_targets.get(seg)
            or cur.m2m_targets.get(seg)
            or index.reverse_relations.get((cur.name, seg))
        )
        cur = index.django_models.get(target_name) if target_name else None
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
        eval_str = eval_string_expr(arg, src, consts)
        if eval_str:
            out.append(eval_str)
        elif arg.type == "list_splat" and arg.named_children:
            inner = arg.named_children[0]
            if inner.type == "identifier":
                out.extend(scope.list_strings.get(node_text(inner, src), ()))
        elif arg.type == "call":
            fn_short = node_text(arg.child_by_field_name("function"), src).split(".")[-1]
            if fn_short == "Prefetch":
                pos_args, kw_args = call_args(arg)
                lookup_node = pos_args[0] if pos_args else kw_args.get("lookup")
                if lookup_node is not None:
                    lookup_str = eval_string_expr(lookup_node, src, consts)
                    if lookup_str:
                        out.append(lookup_str)
    return out


def _emit_dynamic_model_unresolved(dj_ctx: DjangoCallContext, model_ref: str) -> None:
    dj_ctx.unresolved.append(
        UnresolvedItem(
            file=dj_ctx.rel_path,
            line=dj_ctx.line,
            kind="db_access",
            reason=f"Dynamic Django model '{model_ref}' cannot be statically resolved",
        )
    )


def _resolve_manager_target(
    root: Node,
    step_names: list[str],
    node: Node,
    dj_ctx: DjangoCallContext,
) -> tuple[list[DjangoModelInfo], bool, bool]:
    """Resolve `Model.objects...` or `instance.rel_set...` attribute roots.

    Returns (models, is_dj_chain, handled).
    """
    src, scope, imap, index, ctx = (
        dj_ctx.src,
        dj_ctx.scope,
        dj_ctx.imap,
        dj_ctx.index,
        dj_ctx.ctx,
    )
    dj_models: list[DjangoModelInfo] = []
    root_obj = root.child_by_field_name("object")
    root_attr = node_text(root.child_by_field_name("attribute"), src)
    root_obj_text = node_text(root_obj, src)
    if root_obj_text == "cls":
        cls_name = enclosing_class_name(node, src)
        if cls_name:
            root_obj_text = cls_name
    root_obj_short = root_obj_text.split(".")[-1]

    if root_obj_text == "self.model" and root_attr == "objects":
        cls_name = enclosing_class_name(node, src)
        for model_name in index.class_model_bindings.get(cls_name, []):
            if model_name in index.django_models:
                dj_models.append(index.django_models[model_name])
        if dj_models:
            return dj_models, True, False

    if root_attr in ("objects", "_default_manager") or (
        root_obj_short in index.django_models
        and root_attr in index.django_models[root_obj_short].custom_managers
    ):
        if root_obj_short in index.django_models:
            return [index.django_models[root_obj_short]], True, False
        if root_obj is not None and root_attr == "objects":
            through_direct = resolve_through_model(root_obj, src, index, ctx)
            if through_direct is not None:
                return [through_direct], True, False
            for rhs in scope.var_exprs.get(root_obj_short, []):
                through_model = resolve_through_model(rhs, src, index, ctx)
                if through_model is not None:
                    return [through_model], True, False
            if root_obj_short and root_obj_short[0].isupper():
                if imap.symbols.get(root_obj_short, ("", ""))[0].startswith("django."):
                    return [], False, True
                if not index.django_models:
                    table_guess = (
                        index.resolve_table(root_obj_short.lower(), ctx, strict_whitelist=False)
                        or root_obj_short.lower()
                    )
                    return [
                        DjangoModelInfo(name=root_obj_short, app_label="", table=table_guess)
                    ], True, False
                _emit_dynamic_model_unresolved(dj_ctx, root_obj_text)
                return [], False, True
            if root_obj.type == "identifier":
                _emit_dynamic_model_unresolved(dj_ctx, root_obj_text)
                return [], False, True
        return [], False, False

    base_model = resolve_expr_model(root_obj, src, scope, index, ctx=ctx)
    if base_model is not None:
        if (
            root_attr in base_model.m2m_targets
            and step_names
            and all(s in ("add", "remove", "set", "clear") for s in step_names)
        ):
            raw_m2m = f"{base_model.table}_{root_attr}"
            m2m_table = index.resolve_table(raw_m2m, ctx, strict_whitelist=False) or raw_m2m
            return (
                [
                    DjangoModelInfo(
                        name=f"{base_model.name}_{root_attr}",
                        app_label=base_model.app_label,
                        table=m2m_table,
                    )
                ],
                True,
                False,
            )
        target_name = index.reverse_relations.get(
            (base_model.name, root_attr)
        ) or base_model.m2m_targets.get(root_attr)
        if target_name and target_name in index.django_models:
            return [index.django_models[target_name]], True, False
    return [], False, False


def _try_instance_write(
    root: Node,
    step_names: list[str],
    dj_ctx: DjangoCallContext,
) -> bool:
    instance_model = resolve_expr_model(
        root, dj_ctx.src, dj_ctx.scope, dj_ctx.index, ctx=dj_ctx.ctx
    )
    if instance_model is None or instance_model.abstract:
        return False
    first_step = step_names[0]
    if first_step in ("save", "delete", "refresh_from_db") or (
        first_step in dj_ctx.index.django_write_methods.get(instance_model.name, ())
        and first_step.startswith(("save_", "delete_"))
    ):
        table = dj_ctx.index.resolve_table(instance_model.table, dj_ctx.ctx)
        if table:
            op = "read" if first_step == "refresh_from_db" else "write"
            dj_ctx.accesses.append(
                DbAccess(
                    file=dj_ctx.rel_path,
                    line=dj_ctx.line,
                    function=dj_ctx.fn,
                    op=op,
                    table=table,
                )
            )
        else:
            dj_ctx.unresolved.append(
                UnresolvedItem(
                    file=dj_ctx.rel_path,
                    line=dj_ctx.line,
                    kind="db_access",
                    reason=f"Table '{instance_model.table}' not in --tables whitelist",
                )
            )
        return True
    return False


def resolve_django_target(
    root: Node,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    node: Node,
    dj_ctx: DjangoCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve a chained call's root to Django model(s) or emit an unresolved/instance write."""
    src, scope, index, ctx = dj_ctx.src, dj_ctx.scope, dj_ctx.index, dj_ctx.ctx
    dj_models: list[DjangoModelInfo] = []
    is_dj_chain = False

    if root.type == "attribute":
        dj_models, is_dj_chain, handled = _resolve_manager_target(root, step_names, node, dj_ctx)
        if handled:
            return [], True

    if not is_dj_chain and len(steps) == 1:
        if _try_instance_write(root, step_names, dj_ctx):
            return [], True

    if not is_dj_chain and root.type == "call":
        root_fn_node = root.child_by_field_name("function")
        root_fn = node_text(root_fn_node, src).split(".")[-1]
        if (
            root_fn_node is not None
            and root_fn_node.type == "attribute"
            and node_text(root_fn_node.child_by_field_name("object"), src) in ("self", "cls")
        ):
            cls_name = enclosing_class_name(node, src)
            model_name = index.class_qs_factories.get((cls_name, root_fn), "")
            if model_name in index.django_models:
                return [index.django_models[model_name]], False
        elif root_fn in index.qs_factories:
            model_name = index.qs_factories[root_fn]
            if model_name in index.django_models:
                return [index.django_models[model_name]], False

    if not is_dj_chain and root.type == "identifier":
        root_ident = node_text(root, src)
        if root_ident == "self":
            cls_name = enclosing_class_name(node, src)
            model_name = index.queryset_models.get(cls_name, "")
            if model_name and model_name in index.django_models:
                return [index.django_models[model_name]], False
        if any(m in DJANGO_READ_OPS or m in DJANGO_WRITE_OPS for m in step_names):
            if len(steps) == 1:
                step0_name, _, step0_pos, step0_kw = steps[0]
                if step0_name == "get" and not step0_kw:
                    if not step0_pos or not any(iter_q_calls(a, src) for a in step0_pos):
                        return [], False
                elif step0_name == "values" and not step0_pos and not step0_kw:
                    if root_ident.endswith(("_map", "map", "dict", "mapping")):
                        return [], False
            expr_model = resolve_expr_model(
                root, src, scope, index, allow_guess=False, ctx=ctx, for_queryset=True
            )
            if expr_model is not None:
                return [expr_model], False

    return (dj_models if is_dj_chain else []), False
