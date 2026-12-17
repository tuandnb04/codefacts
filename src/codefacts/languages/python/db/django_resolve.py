"""Django ORM target model resolution across managers, QuerySets, and relations."""

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    CallStep,
    FunctionScope,
    ImportMap,
    call_args,
    callee_text,
    enclosing_class_name,
    eval_string_expr,
    field_text,
    node_text,
    quoted_text,
    unwind_call_chain,
    unwrap_parens,
)
from codefacts.languages.python.db.common import DbCallContext
from codefacts.languages.python.indexing import DjangoModelInfo, RepoIndex
from codefacts.languages.python.indexing.models import is_django_manager_attr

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
        "aget",
        "afirst",
        "alast",
        "aexists",
        "acount",
        "aaggregate",
        "ain_bulk",
        "aearliest",
        "alatest",
        "aexplain",
        "acontains",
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
        "acreate",
        "abulk_create",
        "aupdate",
        "abulk_update",
        "adelete",
        "asave",
        "aadd",
        "aremove",
        "aset",
        "aclear",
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
        "ain_bulk",
        "acount",
        "aexists",
        "aaggregate",
        "adelete",
        "aupdate",
        "abulk_update",
    }
)
_DICT_LIKE_CALLS = frozenset({"dict", "defaultdict", "OrderedDict", "model_to_dict"})
# Cap inherited bindings to avoid exploding on broad base-view mixins.
_MAX_INHERITED_MODEL_BINDINGS = 20
_NON_ORM_GUESS_VARS = frozenset(
    {
        "cache",
        "caches",
        "storage",
        "default_storage",
        "session",
        "cookies",
        "headers",
        "form",
        "serializer",
        "redis",
    }
)


def _can_global_guess_django(call: DbCallContext) -> bool:
    return bool(
        call.index.get_scoped_django_models(call.rel_path, call.imap)
    ) or call.imap.has_package("django")


def iter_q_calls(node: Node, src: bytes) -> list[tuple[Node, bool]]:
    """Return all (Q(...) call, is_negated) pairs nested within node."""
    results: list[tuple[Node, bool]] = []
    stack: list[tuple[Node, bool]] = [(node, False)]
    while stack:
        cur, negated = stack.pop()
        if cur.type == "unary_operator" and field_text(cur, "operator", src) == "~":
            for child in reversed(cur.named_children):
                stack.append((child, not negated))
            continue
        if cur.type == "call" and callee_text(cur, src).split(".")[-1] == "Q":
            results.append((cur, negated))
        for child in reversed(cur.named_children):
            stack.append((child, negated))
    return results


def _is_non_queryset_rhs(rhs: Node, src: bytes) -> bool:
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
            fn_short = callee_text(rhs, src).split(".")[-1]
            if fn_short in _DICT_LIKE_CALLS:
                return True
    return False


def _make_m2m_model(
    base_model: DjangoModelInfo,
    m2m_field: str,
    ctx: AnalyzerContext | None = None,
) -> DjangoModelInfo:
    raw_table = f"{base_model.table}_{m2m_field}"
    table = ctx.resolve_table(raw_table, strict_whitelist=False) if ctx is not None else raw_table
    return DjangoModelInfo(
        name=f"{base_model.name}_{m2m_field}",
        app_label=base_model.app_label,
        table=table or raw_table,
        rel_path=base_model.rel_path,
    )


def _resolve_through_model(
    expr_node: Node,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext | None = None,
    *,
    rel_path: str = "",
    imap: ImportMap | None = None,
) -> DjangoModelInfo | None:
    """Resolve Model.m2m_field.through to a synthetic DjangoModelInfo."""
    if expr_node.type != "attribute":
        return None
    if field_text(expr_node, "attribute", src) != "through":
        return None
    m2m_attr = expr_node.child_by_field_name("object")
    if m2m_attr is None or m2m_attr.type != "attribute":
        return None
    m2m_field = field_text(m2m_attr, "attribute", src)
    model_node = m2m_attr.child_by_field_name("object")
    if model_node is None:
        return None
    base_model = index.resolve_django_model(node_text(model_node, src), rel_path, imap)
    return _make_m2m_model(base_model, m2m_field, ctx) if base_model is not None else None


def _lookup_class_qs_factory(
    cls_rel: str, cls_name: str, method_name: str, index: RepoIndex
) -> DjangoModelInfo | None:
    model_key = index.resolve_class_member(
        cls_rel, cls_name, method_name, index.orm.class_qs_factories_by_file
    )
    if model_key is not None:
        return index.orm.django_models_by_file.get(model_key)
    return None


def _resolve_get_model_call(
    pos_args: list[Node],
    src: bytes,
    index: RepoIndex,
    rel_path: str,
    imap: ImportMap | None,
) -> DjangoModelInfo | None:
    if not pos_args:
        return None
    if len(pos_args) >= 2:
        app_arg = quoted_text(pos_args[0], src)
        model_arg = quoted_text(pos_args[1], src)
        allow_fallback = True
    else:
        arg0 = quoted_text(pos_args[0], src)
        if "." not in arg0:
            return None
        app_arg, model_arg = arg0.rsplit(".", 1)
        allow_fallback = False
    found = index.find_django_model_by_app(app_arg, model_arg)
    if found is not None:
        return found
    return index.resolve_django_model(model_arg, rel_path, imap) if allow_fallback else None


def _resolve_qs_factory(
    fn_node: Node | None,
    fn_short: str,
    expr_node: Node,
    call: DbCallContext,
    depth: int,
    *,
    resolve_receiver: bool = True,
) -> DjangoModelInfo | None:
    src, index, rel_path, imap = call.src, call.index, call.rel_path, call.imap
    if fn_node is not None and fn_node.type == "attribute":
        fn_obj = fn_node.child_by_field_name("object")
        fn_obj_text = node_text(fn_obj, src)
        if fn_obj_text in ("self", "cls"):
            cls_name = enclosing_class_name(expr_node, src)
            return _lookup_class_qs_factory(rel_path, cls_name, fn_short, index)
        if resolve_receiver:
            obj_model = resolve_expr_model(fn_obj, call, allow_guess=False, _depth=depth + 1)
            if obj_model is not None:
                found = _lookup_class_qs_factory(
                    obj_model.rel_path, obj_model.name, fn_short, index
                )
                if found is not None:
                    return found
            cls_type = call.scope.param_types.get(fn_obj_text, "")
            if cls_type:
                type_target = index.resolve_class_target(rel_path, cls_type, imap)
                if type_target is not None:
                    found = _lookup_class_qs_factory(
                        type_target[0], type_target[1], fn_short, index
                    )
                    if found is not None:
                        return found
    if fn_node is not None:
        fn_ref = node_text(fn_node, src)
        hit = index.resolve_from_map(rel_path, fn_ref, index.orm.qs_factories_by_file, imap)
        if hit is not None:
            return index.orm.django_models_by_file.get(hit[1])
    return None


def _resolve_attr_call_chain(
    expr_node: Node,
    call: DbCallContext,
    depth: int,
    visited: frozenset[str],
) -> DjangoModelInfo | None:
    src, index, rel_path, imap = call.src, call.index, call.rel_path, call.imap
    root, _steps = unwind_call_chain(expr_node, src)
    if root.type != "attribute":
        return (
            resolve_expr_model(root, call, _depth=depth + 1, _visited=visited)
            if root != expr_node
            else None
        )
    root_obj = root.child_by_field_name("object")
    root_attr = field_text(root, "attribute", src)
    root_obj_ref = node_text(root_obj, src)
    if root_attr == "objects" and root_obj is not None:
        through_model = _resolve_through_model(
            root_obj, src, index, call.ctx, rel_path=rel_path, imap=imap
        )
        if through_model is not None:
            return through_model
    mgr_model = index.resolve_django_model(root_obj_ref, rel_path, imap)
    if mgr_model is not None and is_django_manager_attr(mgr_model, root_attr):
        return mgr_model
    base_model = resolve_expr_model(
        root_obj, call, allow_guess=False, _depth=depth + 1, _visited=visited
    )
    if base_model is not None:
        return index.resolve_django_relation_target(base_model, root_attr)
    return None


def _resolve_call_expr(
    expr_node: Node,
    call: DbCallContext,
    *,
    for_queryset: bool,
    depth: int,
    visited: frozenset[str],
) -> DjangoModelInfo | None:
    src, index, rel_path, imap = call.src, call.index, call.rel_path, call.imap
    fn_node = expr_node.child_by_field_name("function")
    fn_ref = node_text(fn_node, src)
    fn_short = fn_ref.split(".")[-1]
    pos_args, _ = call_args(expr_node)
    if fn_short == "super":
        cls_name = enclosing_class_name(expr_node, src)
        if (rel_path, cls_name) in index.orm.django_models_by_file:
            return index.orm.django_models_by_file[(rel_path, cls_name)]
        if (rel_path, cls_name) in index.orm.queryset_models_by_file:
            model_key = index.orm.queryset_models_by_file[(rel_path, cls_name)]
            return index.orm.django_models_by_file.get(model_key)
        return None

    if (
        not for_queryset
        and fn_node is not None
        and (
            fn_node.type == "identifier"
            or (
                fn_node.type == "attribute"
                and field_text(fn_node, "object", src) not in ("self", "cls")
            )
        )
    ):
        direct_model = index.resolve_django_model(fn_ref, rel_path, imap)
        if direct_model is not None:
            return direct_model

    qs_model = _resolve_qs_factory(fn_node, fn_short, expr_node, call, depth)
    if qs_model is not None:
        return qs_model

    if fn_short in ("list", "tuple", "set") and pos_args:
        return resolve_expr_model(pos_args[0], call, _depth=depth + 1, _visited=visited)
    if fn_short == "get_model":
        return _resolve_get_model_call(pos_args, src, index, rel_path, imap)

    if fn_node is not None and fn_node.type == "attribute":
        return _resolve_attr_call_chain(expr_node, call, depth, visited)
    return None


def _resolve_identifier_expr(
    expr_node: Node,
    call: DbCallContext,
    *,
    allow_guess: bool,
    for_queryset: bool,
    depth: int,
    visited: frozenset[str],
) -> DjangoModelInfo | None:
    src, scope, index, rel_path, imap = (
        call.src,
        call.scope,
        call.index,
        call.rel_path,
        call.imap,
    )
    var_name = node_text(expr_node, src)
    if var_name == "self":
        cls_name = enclosing_class_name(expr_node, src)
        if (rel_path, cls_name) in index.orm.django_models_by_file:
            return index.orm.django_models_by_file[(rel_path, cls_name)]
        if (rel_path, cls_name) in index.orm.queryset_models_by_file:
            model_key = index.orm.queryset_models_by_file[(rel_path, cls_name)]
            return index.orm.django_models_by_file.get(model_key)
    if var_name in scope.param_types:
        target_name = scope.param_types[var_name]
        # Handle typed params such as qs: QuerySet[Order] or order: Order
        resolved = index.resolve_django_model(target_name, rel_path, imap)
        if resolved is not None:
            return resolved
    if var_name in scope.for_iterables and not for_queryset and var_name not in visited:
        iter_model = resolve_expr_model(
            scope.for_iterables[var_name],
            call,
            _depth=depth + 1,
            _visited=visited | {var_name},
        )
        if iter_model is not None:
            return iter_model
    if var_name in scope.var_exprs and var_name not in visited:
        rhs_list = scope.var_exprs[var_name]
        if for_queryset and all(_is_non_queryset_rhs(rhs, src) for rhs in rhs_list):
            return None
        next_visited = visited | {var_name}
        for rhs in rhs_list:
            if for_queryset and _is_non_queryset_rhs(rhs, src):
                continue
            rhs_model = resolve_expr_model(
                rhs,
                call,
                allow_guess=False,
                for_queryset=for_queryset,
                _depth=depth + 1,
                _visited=next_visited,
            )
            if rhs_model is not None:
                return rhs_model
            if not for_queryset:
                model_ref = ""
                if rhs.type == "call":
                    model_ref = callee_text(rhs, src)
                elif rhs.type in ("identifier", "attribute"):
                    model_ref = node_text(rhs, src)
                if model_ref and ".through" not in model_ref and not _is_non_queryset_rhs(rhs, src):
                    resolved = index.resolve_django_model(model_ref, rel_path, imap)
                    if resolved is not None:
                        return resolved
    if allow_guess:
        return index.guess_django_model(
            var_name,
            rel_path,
            imap,
            allow_global_fallback=(
                var_name not in _NON_ORM_GUESS_VARS and _can_global_guess_django(call)
            ),
        )
    return None


def _resolve_attribute_expr(
    expr_node: Node,
    call: DbCallContext,
    *,
    allow_guess: bool,
    for_queryset: bool,
    depth: int,
    visited: frozenset[str],
) -> DjangoModelInfo | None:
    src, scope, index, rel_path, imap = (
        call.src,
        call.scope,
        call.index,
        call.rel_path,
        call.imap,
    )
    attr = field_text(expr_node, "attribute", src)
    obj = expr_node.child_by_field_name("object")
    obj_name = node_text(obj, src) if obj is not None else ""
    if obj is not None and (
        attr in ("objects", "_default_manager")
        or obj_name.split(".")[-1] in index.orm.django_models_by_name
    ):
        mgr_owner = index.resolve_django_model(
            obj_name, rel_path, imap, allow_unique_fallback=False
        )
        if mgr_owner is not None and is_django_manager_attr(mgr_owner, attr):
            return mgr_owner
    base_model = resolve_expr_model(obj, call, _depth=depth + 1, _visited=visited)
    if base_model is not None:
        rel_target = index.resolve_django_relation_target(base_model, attr)
        if rel_target is not None:
            return rel_target
    if obj is not None and obj.type == "identifier" and not for_queryset:
        cls_type = scope.param_types.get(obj_name, "")
        if cls_type:
            type_target = index.resolve_class_target(rel_path, cls_type, imap)
            if type_target is not None:
                attr_type = index.resolve_class_member(
                    type_target[0],
                    type_target[1],
                    attr,
                    index.class_attr_types_by_file,
                )
                if attr_type:
                    resolved = index.resolve_django_model(attr_type, type_target[0])
                    if resolved is not None:
                        return resolved
    if allow_guess and not for_queryset:
        return index.guess_django_model(
            attr,
            rel_path,
            imap,
            allow_global_fallback=(
                attr not in _NON_ORM_GUESS_VARS and _can_global_guess_django(call)
            ),
        )
    return None


def resolve_expr_model(
    expr_node: Node | None,
    call: DbCallContext,
    *,
    allow_guess: bool = True,
    for_queryset: bool = False,
    _depth: int = 0,
    _visited: frozenset[str] = frozenset(),
) -> DjangoModelInfo | None:
    """Resolve an AST expression to its DjangoModelInfo if statically known."""
    unwrapped = unwrap_parens(expr_node)
    # Bound recursion depth for chained attribute/variable lookups.
    if unwrapped is None or _depth > 5:
        return None
    if unwrapped.type == "call":
        return _resolve_call_expr(
            unwrapped, call, for_queryset=for_queryset, depth=_depth, visited=_visited
        )
    if unwrapped.type == "identifier":
        return _resolve_identifier_expr(
            unwrapped,
            call,
            allow_guess=allow_guess,
            for_queryset=for_queryset,
            depth=_depth,
            visited=_visited,
        )
    if unwrapped.type == "attribute":
        return _resolve_attribute_expr(
            unwrapped,
            call,
            allow_guess=allow_guess,
            for_queryset=for_queryset,
            depth=_depth,
            visited=_visited,
        )
    return None


def resolve_relation_path_models(
    start_model: DjangoModelInfo,
    path_str: str,
    index: RepoIndex,
) -> list[DjangoModelInfo]:
    """Walk a Django '__' relation path and return all traversed concrete models."""
    models: list[DjangoModelInfo] = []
    cur: DjangoModelInfo | None = start_model
    for seg in path_str.split("__"):
        if cur is None or not seg:
            break
        cur = index.resolve_django_relation_target(cur, seg)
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
            fn_short = callee_text(arg, src).split(".")[-1]
            if fn_short == "Prefetch":
                pos_args, kw_args = call_args(arg)
                lookup_node = pos_args[0] if pos_args else kw_args.get("lookup")
                if lookup_node is not None:
                    lookup_str = eval_string_expr(lookup_node, src, consts)
                    if lookup_str:
                        out.append(lookup_str)
    return out


def _resolve_unresolved_objects_attr(
    root_obj: Node | None,
    root_obj_text: str,
    root_obj_short: str,
    step_names: list[str],
    call: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    rel_path, src, imap, index, ctx = (
        call.rel_path,
        call.src,
        call.imap,
        call.index,
        call.ctx,
    )
    if root_obj is None:
        return [], False
    through_direct = _resolve_through_model(root_obj, src, index, ctx, rel_path=rel_path, imap=imap)
    if through_direct is not None:
        return [through_direct], False
    for rhs in call.scope.var_exprs.get(root_obj_short, []):
        through_model = _resolve_through_model(rhs, src, index, ctx, rel_path=rel_path, imap=imap)
        if through_model is not None:
            return [through_model], False
    has_django_ctx = bool(index.orm.django_models_by_file) or imap.has_package("django")
    is_upper = bool(root_obj_short and root_obj_short[0].isupper())
    if is_upper and imap.symbols.get(root_obj_short, ("", ""))[0].startswith("django."):
        return [], True
    has_django_ops = any(s in DJANGO_READ_OPS or s in DJANGO_WRITE_OPS for s in step_names)
    if (is_upper and (has_django_ctx or has_django_ops)) or (
        root_obj.type == "identifier" and has_django_ctx
    ):
        reason = (
            f"Django model '{root_obj_text}' is not defined in indexed sources"
            if is_upper
            else f"Django model variable '{root_obj_text}' has no static type"
        )
        call.add_unresolved(reason)
        return [], True
    return [], False


def _resolve_manager_target(
    root: Node,
    step_names: list[str],
    node: Node,
    call: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve Model.objects... or instance.rel_set... attribute roots.

    Returns (models, handled).
    """
    rel_path, src, imap, index = call.rel_path, call.src, call.imap, call.index
    root_obj = root.child_by_field_name("object")
    root_attr = field_text(root, "attribute", src)
    root_obj_text = node_text(root_obj, src)
    if root_obj_text == "cls":
        cls_name = enclosing_class_name(node, src)
        if cls_name:
            root_obj_text = cls_name
    root_obj_short = root_obj_text.split(".")[-1]

    if root_obj_text == "self.model" and root_attr == "objects":
        cls_name = enclosing_class_name(node, src)
        self_models: list[DjangoModelInfo] = []
        direct_keys = index.orm.class_model_bindings_by_file.get((rel_path, cls_name), [])
        cls_keys = (
            [(rel_path, cls_name)] if direct_keys else index.iter_class_mro(rel_path, cls_name)
        )
        for cls_key in cls_keys:
            for model_key in index.orm.class_model_bindings_by_file.get(cls_key, []):
                m_info = index.orm.django_models_by_file.get(model_key)
                if m_info is not None and m_info not in self_models:
                    self_models.append(m_info)
        if len(self_models) > _MAX_INHERITED_MODEL_BINDINGS:
            call.add_unresolved("self.model.objects resolves to too many inherited models")
            return [], True
        if self_models:
            return self_models, False

    resolved_mgr_model = index.resolve_django_model(root_obj_text, rel_path, imap)
    if is_django_manager_attr(resolved_mgr_model, root_attr):
        if resolved_mgr_model is not None:
            return [resolved_mgr_model], False
        if root_attr == "objects":
            return _resolve_unresolved_objects_attr(
                root_obj, root_obj_text, root_obj_short, step_names, call
            )
        return [], False

    base_model = resolve_expr_model(root_obj, call)
    if base_model is not None:
        if (
            root_attr in base_model.m2m_targets
            and step_names
            and all(
                s in ("add", "remove", "set", "clear", "aadd", "aremove", "aset", "aclear")
                for s in step_names
            )
        ):
            return [_make_m2m_model(base_model, root_attr, call.ctx)], False
        if root_attr not in base_model.fk_targets:
            rel_target = index.resolve_django_relation_target(base_model, root_attr)
            if rel_target is not None:
                return [rel_target], False
    return [], False


def _extract_instance_write(
    root: Node,
    step_names: list[str],
    step0_pos: list[Node],
    call: DbCallContext,
) -> bool:
    first_step = step_names[0]
    if first_step in ("delete", "adelete") and step0_pos:
        instance_model = resolve_expr_model(root, call, allow_guess=False)
    else:
        instance_model = resolve_expr_model(root, call)
    if instance_model is None or instance_model.abstract:
        return False
    model_writes = call.index.resolve_django_write_methods(instance_model)
    if (
        first_step in ("save", "asave", "delete", "adelete", "refresh_from_db", "arefresh_from_db")
        or first_step in model_writes
    ):
        op = "read" if first_step in ("refresh_from_db", "arefresh_from_db") else "write"
        call.emit_table(instance_model.table, op)
        return True
    return False


def resolve_django_target(
    root: Node,
    steps: list[CallStep],
    step_names: list[str],
    node: Node,
    call: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve a chained call's root to Django model(s) or emit an unresolved/instance write."""
    rel_path, src, index = call.rel_path, call.src, call.index

    if root.type == "attribute":
        dj_models, handled = _resolve_manager_target(root, step_names, node, call)
        if handled:
            return [], True
        if dj_models:
            return dj_models, False

    if len(steps) == 1 and _extract_instance_write(root, step_names, steps[0][2], call):
        return [], True

    if root.type == "call":
        root_fn_node = root.child_by_field_name("function")
        root_fn = node_text(root_fn_node, src).split(".")[-1]
        if root_fn == "super":
            super_model = resolve_expr_model(root, call, allow_guess=False)
            if super_model is not None:
                return [super_model], False
        found = _resolve_qs_factory(root_fn_node, root_fn, node, call, 0, resolve_receiver=False)
        if found is not None:
            return [found], False

    if root.type == "identifier":
        root_ident = node_text(root, src)
        if root_ident == "self":
            cls_name = enclosing_class_name(node, src)
            model_key = index.orm.queryset_models_by_file.get((rel_path, cls_name))
            if model_key is not None and model_key in index.orm.django_models_by_file:
                return [index.orm.django_models_by_file[model_key]], False
        if any(m in DJANGO_READ_OPS or m in DJANGO_WRITE_OPS for m in step_names):
            # A bare .get(key) without kwargs or Q(...) is usually dict.get(), not QuerySet.get()
            if len(steps) == 1:
                step0_name, _, step0_pos, step0_kw = steps[0]
                if step0_name in ("get", "aget") and not step0_kw:
                    if not step0_pos or not any(iter_q_calls(a, src) for a in step0_pos):
                        return [], False
            expr_model = resolve_expr_model(root, call, allow_guess=False, for_queryset=True)
            if expr_model is not None:
                return [expr_model], False

    return [], False
