"""Django ORM db_accesses extraction."""

from dataclasses import dataclass

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    call_args,
    callee_text,
    eval_string_expr,
    node_text,
    walk,
)
from codefacts.languages.python.db.common import DbCallContext, literal_str
from codefacts.languages.python.db.django_resolve import (
    DJANGO_READ_OPS,
    DJANGO_WRITE_OPS,
    extract_lookup_strings,
    iter_q_calls,
    resolve_relation_path_models,
)
from codefacts.languages.python.db.sql import extract_sql, resolve_sql_expr
from codefacts.languages.python.indexing import DjangoModelInfo, RepoIndex
from codefacts.schema import DbAccess, UnresolvedItem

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


@dataclass
class _DjangoChainState:
    filter_cols: list[str]
    join_cols: list[str]
    conditions: list[str]
    extra_accesses: list[tuple[str, list[str], list[str], list[str]]]
    annotated_aliases: set[str]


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
    src: bytes,
    index: RepoIndex,
    state: _DjangoChainState,
) -> None:
    first_seg = segments[0]
    if first_seg in model.fk_targets and len(segments) == 2 and segments[1] in ("pk", "id"):
        real_col = model.fk_columns.get(first_seg, f"{first_seg}_id")
        state.filter_cols.append(real_col)
        _append_literal_condition(real_col, lookup, rhs_node, src, state.conditions)
        return

    if first_seg in model.fk_columns:
        state.join_cols.append(model.fk_columns[first_seg])
    cur_model: DjangoModelInfo | None = model
    for rel_seg in segments[:-1]:
        if cur_model is None:
            break
        cur_model = index.resolve_django_relation_target(cur_model, rel_seg)
        if cur_model is not None and not cur_model.abstract and rel_seg != segments[-2]:
            state.extra_accesses.append((cur_model.table, [], [], []))

    if cur_model is not None and not cur_model.abstract:
        leaf = segments[-1]
        target_col = cur_model.pk_column if leaf == "pk" else cur_model.fk_columns.get(leaf, leaf)
        target_conds: list[str] = []
        _append_literal_condition(target_col, lookup, rhs_node, src, target_conds)
        target_join_cols = [cur_model.pk_column] if first_seg in model.fk_columns else []
        state.extra_accesses.append((cur_model.table, [target_col], target_join_cols, target_conds))


def _map_django_field(
    model: DjangoModelInfo,
    raw_key: str,
    rhs_node: Node | None,
    src: bytes,
    index: RepoIndex,
    state: _DjangoChainState,
) -> None:
    if raw_key in ("defaults", "create_defaults"):
        return
    segments = raw_key.split("__")
    lookup = segments.pop() if len(segments) > 1 and segments[-1] in _DJANGO_LOOKUPS else ""

    if len(segments) > 1:
        _map_django_relation_field(model, segments, lookup, rhs_node, src, index, state)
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
        model.rel_path and (model.rel_path, model.name, field_name) in index.reverse_relation_keys
    )
    if field_name in model.m2m_targets or is_reverse:
        if is_reverse and (
            lookup == "isnull" or (rhs_node is not None and node_text(rhs_node, src) == "None")
        ):
            target_model = index.resolve_django_relation_target(model, field_name)
            if target_model is not None and not target_model.abstract:
                state.extra_accesses.append((target_model.table, [], [], []))
        return
    if field_name == "pk":
        real_col = model.pk_column
    else:
        real_col = model.fk_columns.get(field_name, field_name)
    state.filter_cols.append(real_col)
    _append_literal_condition(real_col, lookup, rhs_node, src, state.conditions)


def _extract_q_filters(
    q_node: Node,
    src: bytes,
    model: DjangoModelInfo,
    index: RepoIndex,
    state: _DjangoChainState,
) -> None:
    for node in iter_q_calls(q_node, src):
        _, q_kwargs = call_args(node)
        for key, value_node in q_kwargs.items():
            _map_django_field(model, key, value_node, src, index, state)


def _extract_raw_django_steps(
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    dj_ctx: DbCallContext,
) -> None:
    for method_name, _, pos_args, _ in steps:
        if method_name != "raw" or not pos_args:
            continue
        sql_str = resolve_sql_expr(
            pos_args[0],
            dj_ctx.src,
            dj_ctx.scope,
            dj_ctx.consts,
            dj_ctx.index,
            rel_path=dj_ctx.rel_path,
            imap=dj_ctx.imap,
        )
        if sql_str:
            extract_sql(
                sql_str,
                dj_ctx.rel_path,
                dj_ctx.line,
                dj_ctx.fn,
                dj_ctx.ctx,
                dj_ctx.index,
                dj_ctx.accesses,
                dj_ctx.unresolved,
            )
        elif sql_str is None:
            dj_ctx.unresolved.append(
                UnresolvedItem(
                    file=dj_ctx.rel_path,
                    line=dj_ctx.line,
                    kind="db_access",
                    reason="Dynamic raw SQL expression could not be resolved statically",
                )
            )


def _collect_f_expr_relations(
    arg_nodes: list[Node],
    dj_model: DjangoModelInfo,
    dj_ctx: DbCallContext,
    state: _DjangoChainState,
) -> None:
    for arg_node in arg_nodes:
        for sub_call in walk(arg_node):
            if sub_call.type != "call":
                continue
            fn_short = callee_text(sub_call, dj_ctx.src).split(".")[-1]
            if fn_short != "F":
                continue
            f_pos, _ = call_args(sub_call)
            if not f_pos:
                continue
            f_path = eval_string_expr(f_pos[0], dj_ctx.src, dj_ctx.consts)
            if f_path and "__" in f_path:
                for rel_model in resolve_relation_path_models(
                    dj_model, "__".join(f_path.split("__")[:-1]), dj_ctx.index
                ):
                    state.extra_accesses.append((rel_model.table, [], [], []))


def _collect_django_chain_state(
    dj_model: DjangoModelInfo,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    dj_ctx: DbCallContext,
) -> _DjangoChainState:
    state = _DjangoChainState(
        filter_cols=[],
        join_cols=[],
        conditions=[],
        extra_accesses=[],
        annotated_aliases={
            k for method_name, _, _, kw_args in steps if method_name == "annotate" for k in kw_args
        },
    )
    for method_name, _, pos_args, kw_args in steps:
        if method_name in ("filter", "exclude", "get", "get_or_create", "update_or_create"):
            for key, value_node in kw_args.items():
                _map_django_field(dj_model, key, value_node, dj_ctx.src, dj_ctx.index, state)
            for pos_arg in pos_args:
                _extract_q_filters(pos_arg, dj_ctx.src, dj_model, dj_ctx.index, state)
        elif method_name in ("select_related", "prefetch_related"):
            for lookup_path in extract_lookup_strings(
                pos_args, dj_ctx.src, dj_ctx.scope, dj_ctx.consts
            ):
                for rel_model in resolve_relation_path_models(dj_model, lookup_path, dj_ctx.index):
                    state.extra_accesses.append((rel_model.table, [], [], []))
        elif method_name in ("values", "values_list", "annotate"):
            _collect_f_expr_relations(
                list(pos_args) + list(kw_args.values()), dj_model, dj_ctx, state
            )
    return state


def _emit_django_accesses(
    table: str,
    step_names: list[str],
    dj_model: DjangoModelInfo,
    state: _DjangoChainState,
    dj_ctx: DbCallContext,
) -> None:
    has_both = any(m in _DJANGO_BOTH_OPS for m in step_names)
    model_writes = dj_ctx.index.resolve_django_write_methods(dj_model)
    has_write = any(
        m in DJANGO_WRITE_OPS or m.startswith(_DJANGO_WRITE_PREFIXES) or m in model_writes
        for m in step_names
    )
    has_read = any(m in DJANGO_READ_OPS for m in step_names) or (
        len(step_names) >= 1 and not has_write and not has_both
    )

    if has_both:
        # `get_or_create` / `update_or_create` first query by filters, then insert/update a row
        dj_ctx.accesses.append(
            DbAccess(
                file=dj_ctx.rel_path,
                line=dj_ctx.line,
                function=dj_ctx.fn,
                op="read",
                table=table,
                filter_columns=state.filter_cols,
                join_columns=state.join_cols,
                conditions=state.conditions,
            )
        )
        dj_ctx.accesses.append(
            DbAccess(
                file=dj_ctx.rel_path, line=dj_ctx.line, function=dj_ctx.fn, op="write", table=table
            )
        )
    elif has_write or has_read:
        dj_ctx.accesses.append(
            DbAccess(
                file=dj_ctx.rel_path,
                line=dj_ctx.line,
                function=dj_ctx.fn,
                op="write" if has_write else "read",
                table=table,
                filter_columns=state.filter_cols,
                join_columns=state.join_cols,
                conditions=state.conditions,
            )
        )

    merged_extra: dict[str, tuple[list[str], list[str], list[str]]] = {}
    for extra_table, extra_fc, extra_jc, extra_conds in state.extra_accesses:
        resolved_table = dj_ctx.index.resolve_table(extra_table, dj_ctx.ctx)
        if resolved_table:
            fc_acc, jc_acc, cond_acc = merged_extra.setdefault(resolved_table, ([], [], []))
            fc_acc.extend(extra_fc)
            jc_acc.extend(extra_jc)
            cond_acc.extend(extra_conds)
    for resolved_table, (fc_acc, jc_acc, cond_acc) in merged_extra.items():
        dj_ctx.accesses.append(
            DbAccess(
                file=dj_ctx.rel_path,
                line=dj_ctx.line,
                function=dj_ctx.fn,
                op="read",
                table=resolved_table,
                filter_columns=fc_acc,
                join_columns=jc_acc,
                conditions=cond_acc,
            )
        )


def extract_django_chain(
    dj_model: DjangoModelInfo,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    dj_ctx: DbCallContext,
) -> None:
    """Emit DbAccess facts for a resolved Django ORM call chain."""
    if dj_model.abstract or step_names == ["none"]:
        return
    if "raw" in step_names:
        _extract_raw_django_steps(steps, dj_ctx)
        return

    state = _collect_django_chain_state(dj_model, steps, dj_ctx)
    table = dj_ctx.index.resolve_table(dj_model.table, dj_ctx.ctx)
    if table is None:
        dj_ctx.unresolved.append(
            UnresolvedItem(
                file=dj_ctx.rel_path,
                line=dj_ctx.line,
                kind="db_access",
                reason=f"Table '{dj_model.table}' not in --tables whitelist",
            )
        )
        return
    _emit_django_accesses(table, step_names, dj_model, state, dj_ctx)
