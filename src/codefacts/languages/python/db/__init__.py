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
                ppos, _ = call_args(node)
                if len(ppos) >= 2:
                    obj_n = ppos[0]
                    if obj_n.type == "list" and obj_n.named_children:
                        obj_n = obj_n.named_children[0]
                    base_m = resolve_expr_model(obj_n, src, scope, index, allow_guess=False)
                    if base_m is not None:
                        for lpath in extract_lookup_strings(ppos[1:], src, scope, consts):
                            for rm in resolve_relation_path_models(base_m, lpath, index):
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
            continue

        root_text = node_text(root, src)
        step_names = [s[0] for s in steps]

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

        if len(steps) == 1 and step_names[0] in (
            "execute",
            "executemany",
            "executescript",
            "fetch",
            "fetchrow",
            "fetchval",
            "fetchmany",
        ):
            pos = steps[0][2]
            if pos and _is_sql_receiver(root_text, scope, src):
                sql_str = resolve_sql_expr(pos[0], src, scope, consts, index)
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
