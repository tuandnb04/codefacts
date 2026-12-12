"""Django ORM db_accesses extraction."""

from __future__ import annotations

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    call_args,
    eval_string_expr,
    node_text,
    walk,
)
from codefacts.languages.python.db.common import literal_str
from codefacts.languages.python.db.django_resolve import (
    DJANGO_READ_OPS,
    DJANGO_WRITE_OPS,
    extract_lookup_strings,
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
    segments = raw_key.split("__")
    lookup = ""
    if len(segments) > 1 and segments[-1] in _DJANGO_LOOKUPS:
        lookup = segments.pop()

    if len(segments) == 1:
        field_name = segments[0]
        if (
            annotated_aliases
            and field_name in annotated_aliases
            and field_name not in model.fields
            and field_name != model.pk_column
        ):
            return
        if field_name in model.m2m_targets or (model.name, field_name) in index.reverse_relations:
            if (model.name, field_name) in index.reverse_relations and (
                lookup == "isnull" or (rhs_node is not None and node_text(rhs_node, src) == "None")
            ):
                target_name = index.reverse_relations.get((model.name, field_name))
                target_model = index.django_models.get(target_name) if target_name else None
                if target_model is not None and not target_model.abstract:
                    extra_accesses.append((target_model.table, [], [], []))
            return
        if field_name == "pk":
            real_col = model.pk_column
        elif field_name in model.fk_columns:
            real_col = model.fk_columns[field_name]
        else:
            real_col = field_name
        filter_cols.append(real_col)
        if lookup in ("", "exact"):
            lit = literal_str(rhs_node, src)
            if lit is not None:
                conditions.append(f"{real_col} = {lit}")
        return

    first_seg = segments[0]
    if first_seg in model.fk_targets and len(segments) == 2 and segments[1] in ("pk", "id"):
        real_col = model.fk_columns.get(first_seg, f"{first_seg}_id")
        filter_cols.append(real_col)
        if lookup in ("", "exact"):
            lit = literal_str(rhs_node, src)
            if lit is not None:
                conditions.append(f"{real_col} = {lit}")
        return

    if first_seg in model.fk_columns:
        join_cols.append(model.fk_columns[first_seg])
    cur_model: DjangoModelInfo | None = model
    for rel_seg in segments[:-1]:
        if cur_model is None:
            break
        target_name = (
            cur_model.fk_targets.get(rel_seg)
            or cur_model.m2m_targets.get(rel_seg)
            or index.reverse_relations.get((cur_model.name, rel_seg))
        )
        cur_model = index.django_models.get(target_name) if target_name else None
        if cur_model is not None and not cur_model.abstract and rel_seg != segments[-2]:
            extra_accesses.append((cur_model.table, [], [], []))

    if cur_model is not None and not cur_model.abstract:
        leaf = segments[-1]
        target_col = cur_model.pk_column if leaf == "pk" else cur_model.fk_columns.get(leaf, leaf)
        target_conds: list[str] = []
        if lookup in ("", "exact"):
            lit = literal_str(rhs_node, src)
            if lit is not None:
                target_conds.append(f"{target_col} = {lit}")
        target_join_cols = [cur_model.pk_column] if first_seg in model.fk_columns else []
        extra_accesses.append((cur_model.table, [target_col], target_join_cols, target_conds))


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
            _, q_kwargs = call_args(node)
            for key, value_node in q_kwargs.items():
                _map_django_field(
                    model,
                    key,
                    value_node,
                    src,
                    index,
                    filter_cols,
                    join_cols,
                    conditions,
                    extra_accesses,
                    annotated_aliases=annotated_aliases,
                )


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
        for method_name, _, pos_args, _ in steps:
            if method_name == "raw" and pos_args:
                sql_str = resolve_sql_expr(pos_args[0], src, scope, consts, index)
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
        m in DJANGO_WRITE_OPS or m.startswith(_DJANGO_WRITE_PREFIXES) or m in model_writes
        for m in step_names
    )
    has_read = any(m in DJANGO_READ_OPS for m in step_names) or (
        len(step_names) >= 1 and not has_write and not has_both
    )

    filter_cols: list[str] = []
    join_cols: list[str] = []
    conditions: list[str] = []
    extra_accesses: list[tuple[str, list[str], list[str], list[str]]] = []
    annotated_aliases: set[str] = {
        k for method_name, _, _, kw_args in steps if method_name == "annotate" for k in kw_args
    }

    for method_name, _, pos_args, kw_args in steps:
        if method_name in ("filter", "exclude", "get", "get_or_create", "update_or_create"):
            for key, value_node in kw_args.items():
                _map_django_field(
                    dj_model,
                    key,
                    value_node,
                    src,
                    index,
                    filter_cols,
                    join_cols,
                    conditions,
                    extra_accesses,
                    annotated_aliases=annotated_aliases,
                )
            for pos_arg in pos_args:
                _extract_q_filters(
                    pos_arg,
                    src,
                    dj_model,
                    index,
                    filter_cols,
                    join_cols,
                    conditions,
                    extra_accesses,
                    annotated_aliases=annotated_aliases,
                )
        elif method_name in ("select_related", "prefetch_related"):
            for lookup_path in extract_lookup_strings(pos_args, src, scope, consts):
                for rel_model in resolve_relation_path_models(dj_model, lookup_path, index):
                    extra_accesses.append((rel_model.table, [], [], []))
        elif method_name in ("values", "values_list", "annotate"):
            for arg_node in list(pos_args) + list(kw_args.values()):
                for sub_call in walk(arg_node):
                    if (
                        sub_call.type == "call"
                        and node_text(sub_call.child_by_field_name("function"), src).split(".")[-1]
                        == "F"
                    ):
                        f_pos, _ = call_args(sub_call)
                        if f_pos:
                            f_path = eval_string_expr(f_pos[0], src, consts)
                            if f_path and "__" in f_path:
                                for rel_model in resolve_relation_path_models(
                                    dj_model, "__".join(f_path.split("__")[:-1]), index
                                ):
                                    extra_accesses.append((rel_model.table, [], [], []))

    table = index.resolve_table(dj_model.table, ctx)
    if table is None:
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
                table=table,
                filter_columns=filter_cols,
                join_columns=join_cols,
                conditions=conditions,
            )
        )
        accesses.append(DbAccess(file=rel_path, line=line, function=fn, op="write", table=table))
    elif has_write or has_read:
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op="write" if has_write else "read",
                table=table,
                filter_columns=filter_cols,
                join_columns=join_cols,
                conditions=conditions,
            )
        )

    merged_extra: dict[str, tuple[list[str], list[str], list[str]]] = {}
    for extra_table, extra_fc, extra_jc, extra_conds in extra_accesses:
        resolved_table = index.resolve_table(extra_table, ctx)
        if resolved_table:
            fc_acc, jc_acc, cond_acc = merged_extra.setdefault(resolved_table, ([], [], []))
            fc_acc.extend(extra_fc)
            jc_acc.extend(extra_jc)
            cond_acc.extend(extra_conds)
    for resolved_table, (fc_acc, jc_acc, cond_acc) in merged_extra.items():
        accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn,
                op="read",
                table=resolved_table,
                filter_columns=fc_acc,
                join_columns=jc_acc,
                conditions=cond_acc,
            )
        )
