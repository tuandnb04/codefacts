"""Python db_accesses extractor (Django ORM, SQLAlchemy, Raw SQL, VectorStore)."""

from __future__ import annotations

from collections import ChainMap

from tree_sitter import Node, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    call_args,
    collect_scope,
    enclosing_function,
    enclosing_scope_node,
    is_outermost_chain_call,
    node_text,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.db.django import extract_django_chain
from codefacts.languages.python.db.django_resolve import (
    extract_lookup_strings,
    resolve_django_target,
    resolve_expr_model,
    resolve_relation_path_models,
)
from codefacts.languages.python.db.sql import SQL_KEYWORDS, extract_sql, resolve_sql_expr
from codefacts.languages.python.db.sqlalchemy import try_sqlalchemy_chain
from codefacts.languages.python.indexing import RepoIndex
from codefacts.schema import DbAccess, UnresolvedItem

__all__ = ["extract_db_accesses"]


def _is_sql_receiver(root_text: str, scope: FunctionScope, src: bytes) -> bool:
    if any(
        tok in root_text.lower()
        for tok in ("cursor", "cur", "conn", "connection", "db", "pool")
    ):
        return True
    for rhs in scope.var_exprs.get(root_text, []):
        if rhs.type == "call":
            fn_text = node_text(rhs.child_by_field_name("function"), src)
            if fn_text.endswith((".cursor", ".connect")) or fn_text in ("cursor", "connect"):
                return True
    return False


def _extract_prefetch_related_objects(
    node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    consts: ChainMap[str, str],
    index: RepoIndex,
    ctx: AnalyzerContext,
    accesses: list[DbAccess],
) -> None:
    pos_args, _ = call_args(node)
    if len(pos_args) < 2:
        return
    obj_node = pos_args[0]
    if obj_node.type == "list" and obj_node.named_children:
        obj_node = obj_node.named_children[0]
    base_model = resolve_expr_model(obj_node, src, scope, index, allow_guess=False)
    if base_model is None:
        return
    for lookup_path in extract_lookup_strings(pos_args[1:], src, scope, consts):
        for rel_model in resolve_relation_path_models(base_model, lookup_path, index):
            resolved_table = index.resolve_table(rel_model.table, ctx)
            if resolved_table:
                accesses.append(
                    DbAccess(
                        file=rel_path,
                        line=line,
                        function=fn,
                        op="read",
                        table=resolved_table,
                    )
                )


_RAW_SQL_METHODS = frozenset(
    {"execute", "executemany", "executescript", "fetch", "fetchrow", "fetchval", "fetchmany"}
)
_VECTORSTORE_METHODS = frozenset(
    {
        "similarity_search",
        "asimilarity_search",
        "max_marginal_relevance_search",
        "add_texts",
        "add_documents",
    }
)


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
        scope_node = enclosing_scope_node(node) or tree.root_node
        scope_id = scope_node.start_byte
        if scope_id not in scope_cache:
            scope_cache[scope_id] = collect_scope(scope_node, src, consts)
        return scope_cache[scope_id]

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
                _extract_prefetch_related_objects(
                    node, rel_path, line, fn, src, scope, consts, index, ctx, accesses
                )
            continue

        root_text = node_text(root, src)
        step_names = [step[0] for step in steps]

        dj_models, handled = resolve_django_target(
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
                extract_django_chain(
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

        if try_sqlalchemy_chain(
            root_text,
            steps,
            step_names,
            rel_path,
            line,
            fn,
            src,
            scope,
            imap,
            consts,
            index,
            ctx,
            accesses,
            unresolved,
        ):
            continue

        if len(steps) == 1 and step_names[0] in _RAW_SQL_METHODS:
            pos_args = steps[0][2]
            if pos_args and _is_sql_receiver(root_text, scope, src):
                sql_str = resolve_sql_expr(pos_args[0], src, scope, consts, index)
                is_fetch = step_names[0].startswith("fetch")
                if sql_str and SQL_KEYWORDS.search(sql_str):
                    extract_sql(sql_str, rel_path, line, fn, ctx, index, accesses, unresolved)
                elif sql_str is None and (not is_fetch or imap.has_package("asyncpg")):
                    unresolved.append(
                        UnresolvedItem(
                            file=rel_path,
                            line=line,
                            kind="db_access",
                            reason="Dynamic SQL expression could not be resolved statically",
                        )
                    )
            continue

        if (
            len(steps) == 1
            and step_names[0] in _VECTORSTORE_METHODS
            and (
                imap.has_package("langchain_google_alloydb_pg")
                or imap.has_package("langchain_postgres")
            )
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
