"""Django ORM QuerySet and manager call-chain extraction."""

from dataclasses import dataclass, field

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    CallStep,
    ImportMap,
    call_args,
    callee_text,
    eval_string_expr,
)
from codefacts.languages.python.db.common import DbCallContext, literal_str
from codefacts.languages.python.db.django_resolve import (
    DJANGO_READ_OPS,
    DJANGO_WRITE_OPS,
    extract_lookup_strings,
    iter_q_calls,
    resolve_relation_path_models,
)
from codefacts.languages.python.db.sql import describe_unresolved_sql, extract_sql, resolve_sql_expr
from codefacts.languages.python.indexing import DjangoModelInfo
from codefacts.ts_utils import (
    node_text,
    walk,
)

_DJANGO_BOTH_OPS = frozenset(
    {"get_or_create", "update_or_create", "aget_or_create", "aupdate_or_create"}
)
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


@dataclass(slots=True)
class _PendingAccess:
    table: str
    filter_columns: list[str] = field(default_factory=list)
    join_columns: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _DjangoChainState:
    filter_cols: list[str] = field(default_factory=list)
    join_cols: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    extra_accesses: list[_PendingAccess] = field(default_factory=list)
    annotated_aliases: set[str] = field(default_factory=set)


def _append_literal_condition(
    col: str, lookup: str, rhs_node: Node | None, src: bytes, conditions: list[str]
) -> None:
    if lookup in ("", "exact"):
        lit = literal_str(rhs_node, src)
        if lit is not None:
            conditions.append(f"{col} = {lit}")


def _map_django_relation_field(
    model: DjangoModelInfo,
    segments: list[str],
    lookup: str,
    rhs_node: Node | None,
    call: DbCallContext,
    state: _DjangoChainState,
    *,
    negated: bool = False,
) -> None:
    # Filtering by fk__id or fk__pk uses the local FK column without joining.
    # Deeper traversal (fk__col) requires a join and emits a separate read on the target table.
    first_seg = segments[0]
    if first_seg in model.fk_targets and len(segments) == 2 and segments[1] in ("pk", "id"):
        real_col = model.fk_columns.get(first_seg, f"{first_seg}_id")
        state.filter_cols.append(real_col)
        if not negated:
            _append_literal_condition(real_col, lookup, rhs_node, call.src, state.conditions)
        return

    if first_seg in model.fk_columns:
        state.join_cols.append(model.fk_columns[first_seg])
    cur_model: DjangoModelInfo | None = model
    prev_model: DjangoModelInfo | None = None
    prev_seg = ""
    for idx, rel_seg in enumerate(segments[:-1]):
        if cur_model is None:
            break
        next_model = call.index.resolve_django_relation_target(cur_model, rel_seg)
        if next_model is not None and not next_model.abstract and idx < len(segments) - 2:
            inter_joins: list[str] = []
            if rel_seg in cur_model.fk_columns:
                inter_joins.append(next_model.pk_column)
            next_seg = segments[idx + 1]
            if next_seg in next_model.fk_columns:
                inter_joins.append(next_model.fk_columns[next_seg])
            state.extra_accesses.append(_PendingAccess(next_model.table, join_columns=inter_joins))
        prev_model = cur_model
        prev_seg = rel_seg
        cur_model = next_model

    if cur_model is not None and not cur_model.abstract:
        leaf = segments[-1]
        target_col = cur_model.pk_column if leaf == "pk" else cur_model.fk_columns.get(leaf, leaf)
        target_conds: list[str] = []
        if not negated:
            _append_literal_condition(target_col, lookup, rhs_node, call.src, target_conds)
        target_join_cols = (
            [cur_model.pk_column]
            if (prev_model is not None and prev_seg in prev_model.fk_columns)
            else []
        )
        state.extra_accesses.append(
            _PendingAccess(cur_model.table, [target_col], target_join_cols, target_conds)
        )


def _map_django_field(
    model: DjangoModelInfo,
    raw_key: str,
    rhs_node: Node | None,
    call: DbCallContext,
    state: _DjangoChainState,
    *,
    negated: bool = False,
) -> None:
    if raw_key in ("defaults", "create_defaults"):
        return
    segments = raw_key.split("__")
    popped_lookups: list[str] = []
    while len(segments) > 1 and segments[-1] in _DJANGO_LOOKUPS:
        popped_lookups.append(segments.pop())
    lookup = popped_lookups[0] if popped_lookups else ""
    allow_exact_cond = len(popped_lookups) == 0 or popped_lookups == ["exact"]

    if len(segments) > 1:
        first_seg = segments[0]
        is_local_non_rel = (
            first_seg in model.fields
            and first_seg not in model.fk_targets
            and first_seg not in model.m2m_targets
            and not (
                model.rel_path
                and (model.rel_path, model.name, first_seg) in call.index.orm.reverse_relation_keys
            )
        )
        if is_local_non_rel:
            state.filter_cols.append(first_seg)
            return
        _map_django_relation_field(
            model,
            segments,
            lookup if allow_exact_cond else "__non_exact__",
            rhs_node,
            call,
            state,
            negated=negated,
        )
        return

    field_name = segments[0]
    # Ignore .annotate() aliases unless they shadow a real model field
    if (
        state.annotated_aliases
        and field_name in state.annotated_aliases
        and field_name not in model.fields
        and field_name != model.pk_column
    ):
        return
    is_reverse = bool(
        model.rel_path
        and (model.rel_path, model.name, field_name) in call.index.orm.reverse_relation_keys
    )
    if field_name in model.m2m_targets or is_reverse:
        if is_reverse and (
            lookup == "isnull" or (rhs_node is not None and node_text(rhs_node, call.src) == "None")
        ):
            target_model = call.index.resolve_django_relation_target(model, field_name)
            if target_model is not None and not target_model.abstract:
                state.extra_accesses.append(_PendingAccess(target_model.table))
        return
    if field_name == "pk":
        real_col = model.pk_column
    else:
        real_col = model.fk_columns.get(field_name, field_name)
    state.filter_cols.append(real_col)
    if not negated:
        _append_literal_condition(real_col, lookup, rhs_node, call.src, state.conditions)


def _extract_raw_django_steps(
    steps: list[CallStep],
    call: DbCallContext,
) -> None:
    for method_name, _, pos_args, _ in steps:
        if method_name != "raw" or not pos_args:
            continue
        sql_str = resolve_sql_expr(pos_args[0], call)
        if sql_str:
            extract_sql(sql_str, call)
        elif sql_str is None:
            call.add_unresolved(describe_unresolved_sql(pos_args[0], call, label="raw SQL"))


def _collect_f_expr_relations(
    arg_nodes: list[Node],
    dj_model: DjangoModelInfo,
    call: DbCallContext,
    extra_accesses: list[_PendingAccess],
) -> None:
    for arg_node in arg_nodes:
        for sub_call in walk(arg_node):
            if sub_call.type != "call":
                continue
            fn_short = callee_text(sub_call, call.src).split(".")[-1]
            if fn_short != "F":
                continue
            f_pos, _ = call_args(sub_call)
            if not f_pos:
                continue
            f_path = eval_string_expr(f_pos[0], call.src, call.consts)
            if f_path and "__" in f_path:
                for rel_model in resolve_relation_path_models(
                    dj_model, "__".join(f_path.split("__")[:-1]), call.index
                ):
                    extra_accesses.append(_PendingAccess(rel_model.table))


def _is_django_raw_sql_call(node: Node, src: bytes, imap: ImportMap) -> bool:
    if node.type != "call":
        return False
    fn_text = callee_text(node, src)
    if fn_text.split(".")[-1] == "RawSQL":
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    return mod.startswith("django.db.models") and orig == "RawSQL"


def _step_has_raw_sql(arg_nodes: list[Node], call: DbCallContext) -> bool:
    for arg_node in arg_nodes:
        for sub in walk(arg_node):
            if _is_django_raw_sql_call(sub, call.src, call.imap):
                return True
        if arg_node.type == "identifier":
            for rhs in call.scope.var_exprs.get(node_text(arg_node, call.src), ()):
                if _is_django_raw_sql_call(rhs, call.src, call.imap):
                    return True
    return False


def _process_django_filter_step(
    dj_model: DjangoModelInfo,
    method_name: str,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    call: DbCallContext,
    state: _DjangoChainState,
) -> None:
    is_exclude = method_name == "exclude"
    for key, value_node in kw_args.items():
        _map_django_field(dj_model, key, value_node, call, state, negated=is_exclude)
    for pos_arg in pos_args:
        for q_node, q_negated in iter_q_calls(pos_arg, call.src):
            q_pos, q_kwargs = call_args(q_node)
            for q_arg in q_pos:
                if q_arg.type != "tuple" or len(q_arg.named_children) != 2:
                    continue
                k_node, v_node = q_arg.named_children
                if k_node.type == "string":
                    tuple_key = eval_string_expr(k_node, call.src, call.consts)
                    if tuple_key:
                        _map_django_field(
                            dj_model,
                            tuple_key,
                            v_node,
                            call,
                            state,
                            negated=is_exclude ^ q_negated,
                        )
            for key, value_node in q_kwargs.items():
                _map_django_field(
                    dj_model,
                    key,
                    value_node,
                    call,
                    state,
                    negated=is_exclude ^ q_negated,
                )


def _emit_django_extra_accesses(
    extra_accesses: list[_PendingAccess],
    call: DbCallContext,
) -> None:
    merged_extra: dict[str, _PendingAccess] = {}
    for item in extra_accesses:
        resolved_table = call.ctx.resolve_table(item.table)
        if resolved_table:
            acc = merged_extra.setdefault(resolved_table, _PendingAccess(resolved_table))
            acc.filter_columns.extend(item.filter_columns)
            acc.join_columns.extend(item.join_columns)
            acc.conditions.extend(item.conditions)
    for resolved_table, acc in merged_extra.items():
        call.add_access(
            "read",
            resolved_table,
            filter_columns=acc.filter_columns,
            join_columns=acc.join_columns,
            conditions=acc.conditions,
        )


_DJANGO_FILTER_METHODS = frozenset(
    {
        "filter",
        "exclude",
        "get",
        "aget",
        "get_or_create",
        "update_or_create",
        "aget_or_create",
        "aupdate_or_create",
    }
)


def extract_django_chain(
    dj_model: DjangoModelInfo,
    steps: list[CallStep],
    step_names: list[str],
    call: DbCallContext,
) -> None:
    if dj_model.abstract or step_names == ["none"]:
        return
    if "raw" in step_names:
        _extract_raw_django_steps(steps, call)
        return

    table = call.ctx.resolve_table(dj_model.table)
    if table is None:
        call.add_unresolved(f"Table '{dj_model.table}' not in --tables whitelist")
        return

    state = _DjangoChainState(
        annotated_aliases={
            k for method_name, _, _, kw_args in steps if method_name == "annotate" for k in kw_args
        }
    )

    has_extra = False
    has_raw_sql = False
    for method_name, _, pos_args, kw_args in steps:
        if method_name == "extra":
            has_extra = True
        if not has_raw_sql and _step_has_raw_sql(list(pos_args) + list(kw_args.values()), call):
            has_raw_sql = True
        if method_name in _DJANGO_FILTER_METHODS:
            _process_django_filter_step(dj_model, method_name, pos_args, kw_args, call, state)
        elif method_name in ("select_related", "prefetch_related"):
            for lookup_path in extract_lookup_strings(pos_args, call.src, call.scope, call.consts):
                for rel_model in resolve_relation_path_models(dj_model, lookup_path, call.index):
                    state.extra_accesses.append(_PendingAccess(rel_model.table))
        elif method_name in ("values", "values_list", "annotate"):
            _collect_f_expr_relations(
                list(pos_args) + list(kw_args.values()), dj_model, call, state.extra_accesses
            )

    has_both = any(m in _DJANGO_BOTH_OPS for m in step_names)
    model_writes = call.index.resolve_django_write_methods(dj_model)
    has_write = any(m in DJANGO_WRITE_OPS or m in model_writes for m in step_names)
    has_read = any(m in DJANGO_READ_OPS for m in step_names) or (
        len(step_names) >= 1 and not has_write and not has_both
    )

    if has_both:
        # get_or_create / update_or_create first query by filters, then insert/update a row
        call.add_access(
            "read",
            table,
            filter_columns=state.filter_cols,
            join_columns=state.join_cols,
            conditions=state.conditions,
        )
        call.add_access("write", table)
    elif has_write or has_read:
        call.add_access(
            "write" if has_write else "read",
            table,
            filter_columns=state.filter_cols,
            join_columns=state.join_cols,
            conditions=state.conditions,
        )

    _emit_django_extra_accesses(state.extra_accesses, call)
    if has_extra:
        call.add_unresolved(
            "Django QuerySet .extra(...) SQL fragment could not be statically resolved"
        )
    if has_raw_sql:
        call.add_unresolved("Django RawSQL(...) expression could not be statically resolved")
