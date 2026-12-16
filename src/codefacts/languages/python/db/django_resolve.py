"""Django ORM model, queryset, and call-target resolution helpers."""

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
from codefacts.languages.python.db.common import DbCallContext, snake_to_model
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
    *,
    rel_path: str = "",
    imap: ImportMap | None = None,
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
    model_ref = node_text(model_node, src)
    base_model = index.resolve_django_model(model_ref, rel_path, imap)
    if base_model is None:
        return None
    raw_table = f"{base_model.table}_{m2m_field}"
    table = (
        index.resolve_table(raw_table, ctx, strict_whitelist=False)
        if ctx is not None
        else raw_table
    )
    return DjangoModelInfo(
        name=f"{base_model.name}_{m2m_field}",
        app_label=base_model.app_label,
        table=table or raw_table,
        rel_path=base_model.rel_path,
    )


def _lookup_class_qs_factory(
    cls_rel: str, cls_name: str, method_name: str, index: RepoIndex
) -> DjangoModelInfo | None:
    model_key = index.resolve_class_member(
        cls_rel, cls_name, method_name, index.class_qs_factories_by_file
    )
    if model_key is not None:
        return index.django_models_by_file.get(model_key)
    return None


def _guess_django_model(
    var_name: str, rel_path: str, imap: ImportMap | None, index: RepoIndex
) -> DjangoModelInfo | None:
    if not index.django_models_by_file:
        return None
    scoped = index.get_scoped_django_models(rel_path, imap)
    if scoped:
        guessed = snake_to_model(var_name, scoped)
        if guessed:
            return scoped[guessed]
    unique_models = {
        name: cands[0] for name, cands in index.django_models_by_name.items() if len(cands) == 1
    }
    guessed = snake_to_model(var_name, unique_models)
    return unique_models[guessed] if guessed else None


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
        app_arg = strip_quotes(node_text(pos_args[0], src))
        model_arg = strip_quotes(node_text(pos_args[1], src))
        for cand in index.django_models_by_name.get(model_arg, ()):
            if cand.app_label == app_arg:
                return cand
        return index.resolve_django_model(model_arg, rel_path, imap)
    arg0 = strip_quotes(node_text(pos_args[0], src))
    if "." in arg0:
        app_arg, model_arg = arg0.rsplit(".", 1)
        for cand in index.django_models_by_name.get(model_arg, ()):
            if cand.app_label == app_arg:
                return cand
    return None


class _ExprResolver:
    def __init__(
        self,
        src: bytes,
        scope: FunctionScope,
        index: RepoIndex,
        *,
        ctx: AnalyzerContext | None = None,
        rel_path: str = "",
        imap: ImportMap | None = None,
    ) -> None:
        self.src = src
        self.scope = scope
        self.index = index
        self.ctx = ctx
        self.rel_path = rel_path
        self.imap = imap

    def resolve(
        self,
        expr_node: Node | None,
        *,
        allow_guess: bool = True,
        depth: int = 0,
        for_queryset: bool = False,
        visited: frozenset[str] = frozenset(),
    ) -> DjangoModelInfo | None:
        if expr_node is None or depth > 5:
            return None
        if expr_node.type == "parenthesized_expression" and expr_node.named_children:
            return self.resolve(
                expr_node.named_children[0],
                allow_guess=allow_guess,
                depth=depth + 1,
                for_queryset=for_queryset,
                visited=visited,
            )
        if expr_node.type == "call":
            return self._resolve_call(
                expr_node,
                allow_guess=allow_guess,
                depth=depth,
                for_queryset=for_queryset,
                visited=visited,
            )
        if expr_node.type == "identifier":
            return self._resolve_identifier(
                expr_node,
                allow_guess=allow_guess,
                depth=depth,
                for_queryset=for_queryset,
                visited=visited,
            )
        if expr_node.type == "attribute":
            return self._resolve_attribute(
                expr_node,
                allow_guess=allow_guess,
                depth=depth,
                for_queryset=for_queryset,
                visited=visited,
            )
        return None

    def _resolve_qs_factory(
        self, fn_node: Node | None, fn_short: str, expr_node: Node, depth: int
    ) -> DjangoModelInfo | None:
        if fn_node is not None and fn_node.type == "attribute":
            fn_obj = fn_node.child_by_field_name("object")
            fn_obj_text = node_text(fn_obj, self.src)
            if fn_obj_text in ("self", "cls"):
                cls_name = enclosing_class_name(expr_node, self.src)
                return _lookup_class_qs_factory(self.rel_path, cls_name, fn_short, self.index)
            obj_model = self.resolve(fn_obj, allow_guess=False, depth=depth + 1)
            if obj_model is not None:
                found = _lookup_class_qs_factory(
                    obj_model.rel_path, obj_model.name, fn_short, self.index
                )
                if found is not None:
                    return found
            cls_type = self.scope.param_types.get(fn_obj_text, "")
            if cls_type:
                type_target = self.index.resolve_symbol_target(
                    self.rel_path,
                    cls_type,
                    self.imap,
                    predicate=lambda f, s: s in self.index.defined_classes_by_file.get(f, ()),
                )
                if type_target is not None:
                    found = _lookup_class_qs_factory(
                        type_target[0], type_target[1], fn_short, self.index
                    )
                    if found is not None:
                        return found
            fn_ref = node_text(fn_node, self.src)
            hit = self.index.resolve_from_map(
                self.rel_path, fn_ref, self.index.qs_factories_by_file, self.imap
            )
            if hit is not None:
                return self.index.django_models_by_file.get(hit[1])
            return None
        if fn_node is not None:
            fn_ref = node_text(fn_node, self.src)
            hit = self.index.resolve_from_map(
                self.rel_path, fn_ref, self.index.qs_factories_by_file, self.imap
            )
            if hit is not None:
                return self.index.django_models_by_file.get(hit[1])
        return None

    def _resolve_attr_call_chain(
        self,
        expr_node: Node,
        *,
        allow_guess: bool,
        depth: int,
        for_queryset: bool,
        visited: frozenset[str],
    ) -> DjangoModelInfo | None:
        root, _steps = unwind_call_chain(expr_node, self.src)
        if root.type != "attribute":
            if root != expr_node:
                return self.resolve(
                    root,
                    allow_guess=allow_guess,
                    depth=depth + 1,
                    for_queryset=for_queryset,
                    visited=visited,
                )
            return None
        root_obj = root.child_by_field_name("object")
        root_attr = node_text(root.child_by_field_name("attribute"), self.src)
        root_obj_ref = node_text(root_obj, self.src)
        if root_attr == "objects" and root_obj is not None:
            through_model = resolve_through_model(
                root_obj, self.src, self.index, self.ctx, rel_path=self.rel_path, imap=self.imap
            )
            if through_model is not None:
                return through_model
        mgr_model = self.index.resolve_django_model(root_obj_ref, self.rel_path, self.imap)
        if mgr_model is not None and (
            root_attr in ("objects", "_default_manager") or root_attr in mgr_model.custom_managers
        ):
            return mgr_model
        base_model = self.resolve(
            root_obj, allow_guess=False, depth=depth + 1, visited=visited
        )
        if base_model is not None:
            return self.index.resolve_django_relation_target(base_model, root_attr)
        return None

    def _resolve_call(
        self,
        expr_node: Node,
        *,
        allow_guess: bool,
        depth: int,
        for_queryset: bool,
        visited: frozenset[str],
    ) -> DjangoModelInfo | None:
        fn_node = expr_node.child_by_field_name("function")
        fn_ref = node_text(fn_node, self.src)
        fn_short = fn_ref.split(".")[-1]
        pos_args, _ = call_args(expr_node)
        if fn_short == "super":
            cls_name = enclosing_class_name(expr_node, self.src)
            return self.index.django_models_by_file.get((self.rel_path, cls_name))

        if (
            not for_queryset
            and fn_node is not None
            and (
                fn_node.type == "identifier"
                or (
                    fn_node.type == "attribute"
                    and node_text(fn_node.child_by_field_name("object"), self.src)
                    not in ("self", "cls")
                )
            )
        ):
            direct_model = self.index.resolve_django_model(fn_ref, self.rel_path, self.imap)
            if direct_model is not None:
                return direct_model

        qs_model = self._resolve_qs_factory(fn_node, fn_short, expr_node, depth)
        if qs_model is not None:
            return qs_model

        if fn_short in ("list", "tuple", "set") and pos_args:
            return self.resolve(
                pos_args[0],
                allow_guess=allow_guess,
                depth=depth + 1,
                for_queryset=for_queryset,
                visited=visited,
            )
        if fn_short == "get_model":
            return _resolve_get_model_call(pos_args, self.src, self.index, self.rel_path, self.imap)

        if fn_node is not None and fn_node.type == "attribute":
            return self._resolve_attr_call_chain(
                expr_node,
                allow_guess=allow_guess,
                depth=depth,
                for_queryset=for_queryset,
                visited=visited,
            )
        return None

    def _resolve_identifier(
        self,
        expr_node: Node,
        *,
        allow_guess: bool,
        depth: int,
        for_queryset: bool,
        visited: frozenset[str],
    ) -> DjangoModelInfo | None:
        var_name = node_text(expr_node, self.src)
        if var_name == "self":
            cls_name = enclosing_class_name(expr_node, self.src)
            if (self.rel_path, cls_name) in self.index.django_models_by_file:
                return self.index.django_models_by_file[(self.rel_path, cls_name)]
            if (self.rel_path, cls_name) in self.index.queryset_models_by_file:
                model_key = self.index.queryset_models_by_file[(self.rel_path, cls_name)]
                return self.index.django_models_by_file.get(model_key)
        if var_name in self.scope.param_types:
            target_name = self.scope.param_types[var_name]
            # Note: if parameter is typed `qs: QuerySet[Order]` or `order: Order`, resolve it.
            resolved = self.index.resolve_django_model(target_name, self.rel_path, self.imap)
            if resolved is not None:
                return resolved
        if var_name in self.scope.for_iterables and not for_queryset and var_name not in visited:
            iter_model = self.resolve(
                self.scope.for_iterables[var_name],
                allow_guess=allow_guess,
                depth=depth + 1,
                for_queryset=for_queryset,
                visited=visited | {var_name},
            )
            if iter_model is not None:
                return iter_model
        if var_name in self.scope.var_exprs and var_name not in visited:
            rhs_list = self.scope.var_exprs[var_name]
            if for_queryset and all(is_non_queryset_rhs(rhs, self.src) for rhs in rhs_list):
                return None
            next_visited = visited | {var_name}
            for rhs in rhs_list:
                if for_queryset and is_non_queryset_rhs(rhs, self.src):
                    continue
                rhs_model = self.resolve(
                    rhs,
                    allow_guess=False,
                    depth=depth + 1,
                    for_queryset=for_queryset,
                    visited=next_visited,
                )
                if rhs_model is not None:
                    return rhs_model
                if not for_queryset:
                    rhs_text = node_text(rhs, self.src)
                    if ".through" not in rhs_text and not is_non_queryset_rhs(rhs, self.src):
                        model_ref = rhs_text.split("(")[0].strip()
                        resolved = self.index.resolve_django_model(
                            model_ref, self.rel_path, self.imap
                        )
                        if resolved is not None:
                            return resolved
        if allow_guess:
            return _guess_django_model(var_name, self.rel_path, self.imap, self.index)
        return None

    def _resolve_attribute(
        self,
        expr_node: Node,
        *,
        allow_guess: bool,
        depth: int,
        for_queryset: bool,
        visited: frozenset[str],
    ) -> DjangoModelInfo | None:
        attr = node_text(expr_node.child_by_field_name("attribute"), self.src)
        obj = expr_node.child_by_field_name("object")
        obj_name = node_text(obj, self.src) if obj is not None else ""
        if obj is not None and (
            attr in ("objects", "_default_manager")
            or obj_name.split(".")[-1] in self.index.django_models_by_name
        ):
            mgr_owner = self.index.resolve_django_model(
                obj_name, self.rel_path, self.imap, allow_unique_fallback=False
            )
            if mgr_owner is not None and (
                attr in ("objects", "_default_manager") or attr in mgr_owner.custom_managers
            ):
                return mgr_owner
        base_model = self.resolve(
            obj,
            allow_guess=allow_guess,
            depth=depth + 1,
            for_queryset=for_queryset,
            visited=visited,
        )
        if base_model is not None:
            rel_target = self.index.resolve_django_relation_target(base_model, attr)
            if rel_target is not None:
                return rel_target
        if obj is not None and obj.type == "identifier" and not for_queryset:
            cls_type = self.scope.param_types.get(obj_name, "")
            if cls_type:
                type_target = self.index.resolve_symbol_target(
                    self.rel_path,
                    cls_type,
                    self.imap,
                    predicate=lambda f, s: s in self.index.defined_classes_by_file.get(f, ()),
                )
                if type_target is not None:
                    attr_type = self.index.resolve_class_member(
                        type_target[0],
                        type_target[1],
                        attr,
                        self.index.class_attr_types_by_file,
                    )
                    if attr_type:
                        resolved = self.index.resolve_django_model(attr_type, type_target[0])
                        if resolved is not None:
                            return resolved
        if allow_guess and not for_queryset:
            return _guess_django_model(attr, self.rel_path, self.imap, self.index)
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
    rel_path: str = "",
    imap: ImportMap | None = None,
    visited: frozenset[str] = frozenset(),
) -> DjangoModelInfo | None:
    """Resolve an AST expression to its DjangoModelInfo if statically known."""
    return _ExprResolver(
        src, scope, index, ctx=ctx, rel_path=rel_path, imap=imap
    ).resolve(
        expr_node,
        allow_guess=allow_guess,
        depth=depth,
        for_queryset=for_queryset,
        visited=visited,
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
            fn_short = node_text(arg.child_by_field_name("function"), src).split(".")[-1]
            if fn_short == "Prefetch":
                pos_args, kw_args = call_args(arg)
                lookup_node = pos_args[0] if pos_args else kw_args.get("lookup")
                if lookup_node is not None:
                    lookup_str = eval_string_expr(lookup_node, src, consts)
                    if lookup_str:
                        out.append(lookup_str)
    return out


def _emit_dynamic_model_unresolved(dj_ctx: DbCallContext, model_ref: str) -> None:
    dj_ctx.unresolved.append(
        UnresolvedItem(
            file=dj_ctx.rel_path,
            line=dj_ctx.line,
            kind="db_access",
            reason=f"Dynamic Django model '{model_ref}' cannot be statically resolved",
        )
    )


def _resolve_self_model_manager(
    root_attr: str, node: Node, dj_ctx: DbCallContext
) -> list[DjangoModelInfo]:
    if root_attr != "objects":
        return []
    cls_name = enclosing_class_name(node, dj_ctx.src)
    dj_models: list[DjangoModelInfo] = []
    for cls_key in dj_ctx.index.iter_class_mro(dj_ctx.rel_path, cls_name):
        for model_key in dj_ctx.index.class_model_bindings_by_file.get(cls_key, []):
            m_info = dj_ctx.index.django_models_by_file.get(model_key)
            if m_info is not None and m_info not in dj_models:
                dj_models.append(m_info)
    return dj_models


def _resolve_unresolved_objects_attr(
    root_obj: Node | None,
    root_obj_text: str,
    root_obj_short: str,
    step_names: list[str],
    dj_ctx: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool, bool]:
    rel_path, src, scope, imap, index, ctx = (
        dj_ctx.rel_path,
        dj_ctx.src,
        dj_ctx.scope,
        dj_ctx.imap,
        dj_ctx.index,
        dj_ctx.ctx,
    )
    if root_obj is None:
        return [], False, False
    through_direct = resolve_through_model(root_obj, src, index, ctx, rel_path=rel_path, imap=imap)
    if through_direct is not None:
        return [through_direct], True, False
    for rhs in scope.var_exprs.get(root_obj_short, []):
        through_model = resolve_through_model(rhs, src, index, ctx, rel_path=rel_path, imap=imap)
        if through_model is not None:
            return [through_model], True, False
    has_django_ctx = bool(index.django_models_by_file) or imap.has_package("django")
    if root_obj_short and root_obj_short[0].isupper():
        if imap.symbols.get(root_obj_short, ("", ""))[0].startswith("django."):
            return [], False, True
        if has_django_ctx or any(s in DJANGO_READ_OPS or s in DJANGO_WRITE_OPS for s in step_names):
            _emit_dynamic_model_unresolved(dj_ctx, root_obj_text)
            return [], False, True
    if root_obj.type == "identifier" and has_django_ctx:
        _emit_dynamic_model_unresolved(dj_ctx, root_obj_text)
        return [], False, True
    return [], False, False


def _resolve_manager_target(
    root: Node,
    step_names: list[str],
    node: Node,
    dj_ctx: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool, bool]:
    """Resolve `Model.objects...` or `instance.rel_set...` attribute roots.

    Returns (models, is_dj_chain, handled).
    """
    rel_path, src, scope, imap, index, ctx = (
        dj_ctx.rel_path,
        dj_ctx.src,
        dj_ctx.scope,
        dj_ctx.imap,
        dj_ctx.index,
        dj_ctx.ctx,
    )
    root_obj = root.child_by_field_name("object")
    root_attr = node_text(root.child_by_field_name("attribute"), src)
    root_obj_text = node_text(root_obj, src)
    if root_obj_text == "cls":
        cls_name = enclosing_class_name(node, src)
        if cls_name:
            root_obj_text = cls_name
    root_obj_short = root_obj_text.split(".")[-1]

    if root_obj_text == "self.model":
        self_models = _resolve_self_model_manager(root_attr, node, dj_ctx)
        if self_models:
            return self_models, True, False

    resolved_mgr_model = index.resolve_django_model(root_obj_text, rel_path, imap)
    if root_attr in ("objects", "_default_manager") or (
        resolved_mgr_model is not None and root_attr in resolved_mgr_model.custom_managers
    ):
        if resolved_mgr_model is not None:
            return [resolved_mgr_model], True, False
        if root_attr == "objects":
            return _resolve_unresolved_objects_attr(
                root_obj, root_obj_text, root_obj_short, step_names, dj_ctx
            )
        return [], False, False

    base_model = resolve_expr_model(
        root_obj, src, scope, index, ctx=ctx, rel_path=rel_path, imap=imap
    )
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
                        rel_path=base_model.rel_path,
                    )
                ],
                True,
                False,
            )
        rel_target = index.resolve_django_relation_target(base_model, root_attr)
        if rel_target is not None:
            return [rel_target], True, False
    return [], False, False


def _extract_instance_write(
    root: Node,
    step_names: list[str],
    dj_ctx: DbCallContext,
) -> bool:
    instance_model = resolve_expr_model(
        root,
        dj_ctx.src,
        dj_ctx.scope,
        dj_ctx.index,
        ctx=dj_ctx.ctx,
        rel_path=dj_ctx.rel_path,
        imap=dj_ctx.imap,
    )
    if instance_model is None or instance_model.abstract:
        return False
    first_step = step_names[0]
    model_writes = dj_ctx.index.resolve_django_write_methods(instance_model)
    if first_step in ("save", "delete", "refresh_from_db") or (
        first_step in model_writes and first_step.startswith(("save_", "delete_"))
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
    dj_ctx: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve a chained call's root to Django model(s) or emit an unresolved/instance write."""
    rel_path, src, scope, imap, index, ctx = (
        dj_ctx.rel_path,
        dj_ctx.src,
        dj_ctx.scope,
        dj_ctx.imap,
        dj_ctx.index,
        dj_ctx.ctx,
    )
    dj_models: list[DjangoModelInfo] = []
    is_dj_chain = False

    if root.type == "attribute":
        dj_models, is_dj_chain, handled = _resolve_manager_target(root, step_names, node, dj_ctx)
        if handled:
            return [], True

    if not is_dj_chain and len(steps) == 1:
        if _extract_instance_write(root, step_names, dj_ctx):
            return [], True

    if not is_dj_chain and root.type == "call":
        root_fn_node = root.child_by_field_name("function")
        root_fn_ref = node_text(root_fn_node, src)
        root_fn = root_fn_ref.split(".")[-1]
        if (
            root_fn_node is not None
            and root_fn_node.type == "attribute"
            and node_text(root_fn_node.child_by_field_name("object"), src) in ("self", "cls")
        ):
            cls_name = enclosing_class_name(node, src)
            found = _lookup_class_qs_factory(rel_path, cls_name, root_fn, index)
            if found is not None:
                return [found], False
        else:
            hit = index.resolve_from_map(rel_path, root_fn_ref, index.qs_factories_by_file, imap)
            if hit is not None:
                found = index.django_models_by_file.get(hit[1])
                if found is not None:
                    return [found], False

    if not is_dj_chain and root.type == "identifier":
        root_ident = node_text(root, src)
        if root_ident == "self":
            cls_name = enclosing_class_name(node, src)
            model_key = index.queryset_models_by_file.get((rel_path, cls_name))
            if model_key is not None and model_key in index.django_models_by_file:
                return [index.django_models_by_file[model_key]], False
        if any(m in DJANGO_READ_OPS or m in DJANGO_WRITE_OPS for m in step_names):
            if len(steps) == 1:
                step0_name, _, step0_pos, step0_kw = steps[0]
                if step0_name == "get" and not step0_kw:
                    if not step0_pos or not any(iter_q_calls(a, src) for a in step0_pos):
                        return [], False
            expr_model = resolve_expr_model(
                root,
                src,
                scope,
                index,
                allow_guess=False,
                ctx=ctx,
                for_queryset=True,
                rel_path=rel_path,
                imap=imap,
            )
            if expr_model is not None:
                return [expr_model], False

    return (dj_models if is_dj_chain else []), False
