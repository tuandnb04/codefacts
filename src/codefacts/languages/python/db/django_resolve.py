"""Django ORM model, queryset, and call-target resolution helpers."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Self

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
    walk,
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
        if cur.type == "call" and callee_text(cur, src).split(".")[-1] == "Q"
    ]


def _is_non_queryset_rhs(rhs: Node, src: bytes) -> bool:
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
            fn_short = callee_text(rhs, src).split(".")[-1]
            if fn_short in _DICT_LIKE_CALLS:
                return True
    return False


def _make_m2m_model(
    base_model: DjangoModelInfo,
    m2m_field: str,
    index: RepoIndex,
    ctx: AnalyzerContext | None = None,
) -> DjangoModelInfo:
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


def _resolve_through_model(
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
    return _make_m2m_model(base_model, m2m_field, index, ctx) if base_model is not None else None


def _lookup_class_qs_factory(
    cls_rel: str, cls_name: str, method_name: str, index: RepoIndex
) -> DjangoModelInfo | None:
    model_key = index.resolve_class_member(
        cls_rel, cls_name, method_name, index.class_qs_factories_by_file
    )
    if model_key is not None:
        return index.django_models_by_file.get(model_key)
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


@dataclass(frozen=True)
class _ResolveState:
    allow_guess: bool = True
    depth: int = 0
    for_queryset: bool = False
    visited: frozenset[str] = frozenset()

    def step(self, **changes: object) -> Self:
        return replace(self, depth=self.depth + 1, **changes)  # type: ignore[arg-type]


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
        self, expr_node: Node | None, state: _ResolveState = _ResolveState()
    ) -> DjangoModelInfo | None:
        unwrapped = unwrap_parens(expr_node)
        if unwrapped is None or state.depth > 5:
            return None
        if unwrapped.type == "call":
            return self._resolve_call(unwrapped, state)
        if unwrapped.type == "identifier":
            return self._resolve_identifier(unwrapped, state)
        if unwrapped.type == "attribute":
            return self._resolve_attribute(unwrapped, state)
        return None

    def resolve_qs_factory(
        self,
        fn_node: Node | None,
        fn_short: str,
        expr_node: Node,
        depth: int,
        *,
        resolve_receiver: bool = True,
    ) -> DjangoModelInfo | None:
        if fn_node is not None and fn_node.type == "attribute":
            fn_obj = fn_node.child_by_field_name("object")
            fn_obj_text = node_text(fn_obj, self.src)
            if fn_obj_text in ("self", "cls"):
                cls_name = enclosing_class_name(expr_node, self.src)
                return _lookup_class_qs_factory(self.rel_path, cls_name, fn_short, self.index)
            if resolve_receiver:
                obj_model = self.resolve(
                    fn_obj, _ResolveState(allow_guess=False, depth=depth + 1)
                )
                if obj_model is not None:
                    found = _lookup_class_qs_factory(
                        obj_model.rel_path, obj_model.name, fn_short, self.index
                    )
                    if found is not None:
                        return found
                cls_type = self.scope.param_types.get(fn_obj_text, "")
                if cls_type:
                    type_target = self.index.resolve_class_target(
                        self.rel_path, cls_type, self.imap
                    )
                    if type_target is not None:
                        found = _lookup_class_qs_factory(
                            type_target[0], type_target[1], fn_short, self.index
                        )
                        if found is not None:
                            return found
        if fn_node is not None:
            fn_ref = node_text(fn_node, self.src)
            hit = self.index.resolve_from_map(
                self.rel_path, fn_ref, self.index.qs_factories_by_file, self.imap
            )
            if hit is not None:
                return self.index.django_models_by_file.get(hit[1])
        return None

    def _resolve_attr_call_chain(
        self, expr_node: Node, state: _ResolveState
    ) -> DjangoModelInfo | None:
        root, _steps = unwind_call_chain(expr_node, self.src)
        if root.type != "attribute":
            return self.resolve(root, state.step()) if root != expr_node else None
        root_obj = root.child_by_field_name("object")
        root_attr = field_text(root, "attribute", self.src)
        root_obj_ref = node_text(root_obj, self.src)
        if root_attr == "objects" and root_obj is not None:
            through_model = _resolve_through_model(
                root_obj, self.src, self.index, self.ctx, rel_path=self.rel_path, imap=self.imap
            )
            if through_model is not None:
                return through_model
        mgr_model = self.index.resolve_django_model(root_obj_ref, self.rel_path, self.imap)
        if mgr_model is not None and is_django_manager_attr(mgr_model, root_attr):
            return mgr_model
        base_model = self.resolve(
            root_obj, _ResolveState(allow_guess=False, depth=state.depth + 1, visited=state.visited)
        )
        if base_model is not None:
            return self.index.resolve_django_relation_target(base_model, root_attr)
        return None

    def _resolve_call(self, expr_node: Node, state: _ResolveState) -> DjangoModelInfo | None:
        fn_node = expr_node.child_by_field_name("function")
        fn_ref = node_text(fn_node, self.src)
        fn_short = fn_ref.split(".")[-1]
        pos_args, _ = call_args(expr_node)
        if fn_short == "super":
            cls_name = enclosing_class_name(expr_node, self.src)
            return self.index.django_models_by_file.get((self.rel_path, cls_name))

        if (
            not state.for_queryset
            and fn_node is not None
            and (
                fn_node.type == "identifier"
                or (
                    fn_node.type == "attribute"
                    and field_text(fn_node, "object", self.src) not in ("self", "cls")
                )
            )
        ):
            direct_model = self.index.resolve_django_model(fn_ref, self.rel_path, self.imap)
            if direct_model is not None:
                return direct_model

        qs_model = self.resolve_qs_factory(fn_node, fn_short, expr_node, state.depth)
        if qs_model is not None:
            return qs_model

        if fn_short in ("list", "tuple", "set") and pos_args:
            return self.resolve(pos_args[0], state.step())
        if fn_short == "get_model":
            return _resolve_get_model_call(pos_args, self.src, self.index, self.rel_path, self.imap)

        if fn_node is not None and fn_node.type == "attribute":
            return self._resolve_attr_call_chain(expr_node, state)
        return None

    def _resolve_identifier(self, expr_node: Node, state: _ResolveState) -> DjangoModelInfo | None:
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
            # Handle typed params such as qs: QuerySet[Order] or order: Order
            resolved = self.index.resolve_django_model(target_name, self.rel_path, self.imap)
            if resolved is not None:
                return resolved
        if (
            var_name in self.scope.for_iterables
            and not state.for_queryset
            and var_name not in state.visited
        ):
            iter_model = self.resolve(
                self.scope.for_iterables[var_name],
                state.step(visited=state.visited | {var_name}),
            )
            if iter_model is not None:
                return iter_model
        if var_name in self.scope.var_exprs and var_name not in state.visited:
            rhs_list = self.scope.var_exprs[var_name]
            if state.for_queryset and all(_is_non_queryset_rhs(rhs, self.src) for rhs in rhs_list):
                return None
            next_state = state.step(allow_guess=False, visited=state.visited | {var_name})
            for rhs in rhs_list:
                if state.for_queryset and _is_non_queryset_rhs(rhs, self.src):
                    continue
                rhs_model = self.resolve(rhs, next_state)
                if rhs_model is not None:
                    return rhs_model
                if not state.for_queryset:
                    rhs_text = node_text(rhs, self.src)
                    if ".through" not in rhs_text and not _is_non_queryset_rhs(rhs, self.src):
                        model_ref = rhs_text.split("(")[0].strip()
                        resolved = self.index.resolve_django_model(
                            model_ref, self.rel_path, self.imap
                        )
                        if resolved is not None:
                            return resolved
        if state.allow_guess:
            return self.index.guess_django_model(var_name, self.rel_path, self.imap)
        return None

    def _resolve_attribute(self, expr_node: Node, state: _ResolveState) -> DjangoModelInfo | None:
        attr = field_text(expr_node, "attribute", self.src)
        obj = expr_node.child_by_field_name("object")
        obj_name = node_text(obj, self.src) if obj is not None else ""
        if obj is not None and (
            attr in ("objects", "_default_manager")
            or obj_name.split(".")[-1] in self.index.django_models_by_name
        ):
            mgr_owner = self.index.resolve_django_model(
                obj_name, self.rel_path, self.imap, allow_unique_fallback=False
            )
            if mgr_owner is not None and is_django_manager_attr(mgr_owner, attr):
                return mgr_owner
        base_model = self.resolve(obj, state.step())
        if base_model is not None:
            rel_target = self.index.resolve_django_relation_target(base_model, attr)
            if rel_target is not None:
                return rel_target
        if obj is not None and obj.type == "identifier" and not state.for_queryset:
            cls_type = self.scope.param_types.get(obj_name, "")
            if cls_type:
                type_target = self.index.resolve_class_target(self.rel_path, cls_type, self.imap)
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
        if state.allow_guess and not state.for_queryset:
            return self.index.guess_django_model(attr, self.rel_path, self.imap)
        return None


def _make_resolver(dj_ctx: DbCallContext) -> _ExprResolver:
    return _ExprResolver(
        dj_ctx.src,
        dj_ctx.scope,
        dj_ctx.index,
        ctx=dj_ctx.ctx,
        rel_path=dj_ctx.rel_path,
        imap=dj_ctx.imap,
    )


def resolve_expr_model(
    expr_node: Node | None,
    dj_ctx: DbCallContext,
    *,
    allow_guess: bool = True,
    for_queryset: bool = False,
) -> DjangoModelInfo | None:
    """Resolve an AST expression to its DjangoModelInfo if statically known."""
    return _make_resolver(dj_ctx).resolve(
        expr_node,
        _ResolveState(allow_guess=allow_guess, for_queryset=for_queryset),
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
            fn_short = callee_text(arg, src).split(".")[-1]
            if fn_short == "Prefetch":
                pos_args, kw_args = call_args(arg)
                lookup_node = pos_args[0] if pos_args else kw_args.get("lookup")
                if lookup_node is not None:
                    lookup_str = eval_string_expr(lookup_node, src, consts)
                    if lookup_str:
                        out.append(lookup_str)
    return out


def _emit_dynamic_model_unresolved(dj_ctx: DbCallContext, model_ref: str) -> None:
    dj_ctx.add_unresolved(f"Dynamic Django model '{model_ref}' cannot be statically resolved")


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
) -> tuple[list[DjangoModelInfo], bool]:
    rel_path, src, imap, index, ctx = (
        dj_ctx.rel_path,
        dj_ctx.src,
        dj_ctx.imap,
        dj_ctx.index,
        dj_ctx.ctx,
    )
    if root_obj is None:
        return [], False
    through_direct = _resolve_through_model(root_obj, src, index, ctx, rel_path=rel_path, imap=imap)
    if through_direct is not None:
        return [through_direct], False
    for rhs in dj_ctx.scope.var_exprs.get(root_obj_short, []):
        through_model = _resolve_through_model(rhs, src, index, ctx, rel_path=rel_path, imap=imap)
        if through_model is not None:
            return [through_model], False
    has_django_ctx = bool(index.django_models_by_file) or imap.has_package("django")
    if root_obj_short and root_obj_short[0].isupper():
        if imap.symbols.get(root_obj_short, ("", ""))[0].startswith("django."):
            return [], True
        if has_django_ctx or any(s in DJANGO_READ_OPS or s in DJANGO_WRITE_OPS for s in step_names):
            _emit_dynamic_model_unresolved(dj_ctx, root_obj_text)
            return [], True
    if root_obj.type == "identifier" and has_django_ctx:
        _emit_dynamic_model_unresolved(dj_ctx, root_obj_text)
        return [], True
    return [], False


def _resolve_manager_target(
    root: Node,
    step_names: list[str],
    node: Node,
    dj_ctx: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve `Model.objects...` or `instance.rel_set...` attribute roots.

    Returns (models, handled).
    """
    rel_path, src, imap, index = dj_ctx.rel_path, dj_ctx.src, dj_ctx.imap, dj_ctx.index
    root_obj = root.child_by_field_name("object")
    root_attr = field_text(root, "attribute", src)
    root_obj_text = node_text(root_obj, src)
    if root_obj_text == "cls":
        cls_name = enclosing_class_name(node, src)
        if cls_name:
            root_obj_text = cls_name
    root_obj_short = root_obj_text.split(".")[-1]

    if root_obj_text == "self.model":
        self_models = _resolve_self_model_manager(root_attr, node, dj_ctx)
        if self_models:
            return self_models, False

    resolved_mgr_model = index.resolve_django_model(root_obj_text, rel_path, imap)
    if is_django_manager_attr(resolved_mgr_model, root_attr):
        if resolved_mgr_model is not None:
            return [resolved_mgr_model], False
        if root_attr == "objects":
            return _resolve_unresolved_objects_attr(
                root_obj, root_obj_text, root_obj_short, step_names, dj_ctx
            )
        return [], False

    base_model = resolve_expr_model(root_obj, dj_ctx)
    if base_model is not None:
        if (
            root_attr in base_model.m2m_targets
            and step_names
            and all(s in ("add", "remove", "set", "clear") for s in step_names)
        ):
            return [_make_m2m_model(base_model, root_attr, index, dj_ctx.ctx)], False
        rel_target = index.resolve_django_relation_target(base_model, root_attr)
        if rel_target is not None:
            return [rel_target], False
    return [], False


def _extract_instance_write(
    root: Node,
    step_names: list[str],
    dj_ctx: DbCallContext,
) -> bool:
    instance_model = resolve_expr_model(root, dj_ctx)
    if instance_model is None or instance_model.abstract:
        return False
    first_step = step_names[0]
    model_writes = dj_ctx.index.resolve_django_write_methods(instance_model)
    if first_step in ("save", "delete", "refresh_from_db") or (
        first_step in model_writes and first_step.startswith(("save_", "delete_"))
    ):
        op = "read" if first_step == "refresh_from_db" else "write"
        dj_ctx.emit_table(instance_model.table, op)
        return True
    return False


def resolve_django_target(
    root: Node,
    steps: list[CallStep],
    step_names: list[str],
    node: Node,
    dj_ctx: DbCallContext,
) -> tuple[list[DjangoModelInfo], bool]:
    """Resolve a chained call's root to Django model(s) or emit an unresolved/instance write."""
    rel_path, src, index = dj_ctx.rel_path, dj_ctx.src, dj_ctx.index

    if root.type == "attribute":
        dj_models, handled = _resolve_manager_target(root, step_names, node, dj_ctx)
        if handled:
            return [], True
        if dj_models:
            return dj_models, False

    if len(steps) == 1 and _extract_instance_write(root, step_names, dj_ctx):
        return [], True

    if root.type == "call":
        root_fn_node = root.child_by_field_name("function")
        root_fn = node_text(root_fn_node, src).split(".")[-1]
        found = _make_resolver(dj_ctx).resolve_qs_factory(
            root_fn_node, root_fn, node, 0, resolve_receiver=False
        )
        if found is not None:
            return [found], False

    if root.type == "identifier":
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
            expr_model = resolve_expr_model(root, dj_ctx, allow_guess=False, for_queryset=True)
            if expr_model is not None:
                return [expr_model], False

    return [], False
