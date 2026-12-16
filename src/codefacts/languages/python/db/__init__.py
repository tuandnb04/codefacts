"""Python db_accesses extractor (Django ORM, SQLAlchemy, Raw SQL, VectorStore)."""

from __future__ import annotations

from collections import ChainMap

from tree_sitter import Node, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    ScopeCache,
    call_args,
    enclosing_function,
    eval_string_expr,
    ident_tokens,
    is_outermost_chain_call,
    node_text,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.client_specs import is_http_client_ctor
from codefacts.languages.python.db.common import DbCallContext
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

_SQL_RECEIVER_TOKENS = frozenset({"cursor", "cur", "conn", "connection", "db", "pool"})
_RAW_SQL_METHODS = frozenset(
    {"execute", "executemany", "executescript", "fetch", "fetchrow", "fetchval", "fetchmany"}
)
_VECTORSTORE_READ_METHODS = frozenset(
    {
        "similarity_search",
        "asimilarity_search",
        "similarity_search_with_score",
        "max_marginal_relevance_search",
    }
)
_VECTORSTORE_WRITE_METHODS = frozenset(
    {"add_texts", "add_documents", "aadd_texts", "aadd_documents"}
)
_VECTORSTORE_METHODS = _VECTORSTORE_READ_METHODS | _VECTORSTORE_WRITE_METHODS
_VECTORSTORE_PACKAGES = frozenset(
    {
        "langchain_google_alloydb_pg",
        "langchain_postgres",
        "langchain_chroma",
        "langchain_qdrant",
        "langchain_pinecone",
        "pgvector",
        "qdrant_client",
        "chromadb",
    }
)


def _is_sql_receiver(
    root_text: str, scope: FunctionScope, imap: ImportMap, src: bytes
) -> bool:
    for rhs in scope.var_exprs.get(root_text, []):
        if rhs.type == "call":
            fn_text = node_text(rhs.child_by_field_name("function"), src)
            if is_http_client_ctor(fn_text, imap):
                return False
            if fn_text.endswith((".cursor", ".connect")) or fn_text in ("cursor", "connect"):
                return True
    # token-level match so names like "security" or "currency" don't trip on "cur"
    return bool(ident_tokens(root_text) & _SQL_RECEIVER_TOKENS)


def _extract_prefetch_related_objects(
    node: Node,
    rel_path: str,
    line: int,
    fn: str,
    src: bytes,
    scope: FunctionScope,
    imap: ImportMap,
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
    base_model = resolve_expr_model(
        obj_node, src, scope, index, allow_guess=False, rel_path=rel_path, imap=imap
    )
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


def _handle_raw_sql_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    db_call: DbCallContext,
) -> bool:
    if len(steps) != 1 or step_names[0] not in _RAW_SQL_METHODS:
        return False
    pos_args = steps[0][2]
    if pos_args and _is_sql_receiver(root_text, db_call.scope, db_call.imap, db_call.src):
        sql_str = resolve_sql_expr(
            pos_args[0],
            db_call.src,
            db_call.scope,
            db_call.consts,
            db_call.index,
            rel_path=db_call.rel_path,
            imap=db_call.imap,
        )
        is_fetch = step_names[0].startswith("fetch")
        if sql_str and SQL_KEYWORDS.search(sql_str):
            extract_sql(
                sql_str,
                db_call.rel_path,
                db_call.line,
                db_call.fn,
                db_call.ctx,
                db_call.index,
                db_call.accesses,
                db_call.unresolved,
            )
        elif sql_str is None and (not is_fetch or db_call.imap.has_package("asyncpg")):
            db_call.unresolved.append(
                UnresolvedItem(
                    file=db_call.rel_path,
                    line=db_call.line,
                    kind="db_access",
                    reason="Dynamic SQL expression could not be resolved statically",
                )
            )
    return True


def _resolve_vectorstore_table(
    root_text: str, db_call: DbCallContext
) -> tuple[str | None, bool]:
    """Return (resolved_static_table, comes_from_config) for a VectorStore receiver."""
    cfg_vars, _ = db_call.index.resolve_config_scope(db_call.rel_path, db_call.imap, set())
    lookup = ChainMap(db_call.scope.var_strings, dict(db_call.consts))
    for rhs in reversed(db_call.scope.var_exprs.get(root_text, [])):
        if rhs.type != "call":
            continue
        _, kw_args = call_args(rhs)
        tbl_node = kw_args.get("table_name") or kw_args.get("collection_name")
        if tbl_node is None:
            continue
        if tbl_node.type == "identifier" and node_text(tbl_node, db_call.src) in cfg_vars:
            return None, True
        static_tbl = eval_string_expr(tbl_node, db_call.src, lookup)
        if static_tbl:
            return static_tbl, False
        return None, False
    return None, False


def _handle_vectorstore_call(
    root_text: str,
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]],
    step_names: list[str],
    db_call: DbCallContext,
) -> bool:
    if len(steps) != 1 or step_names[0] not in _VECTORSTORE_METHODS:
        return False
    if not any(db_call.imap.has_package(pkg) for pkg in _VECTORSTORE_PACKAGES):
        return False
    static_tbl, from_cfg = _resolve_vectorstore_table(root_text, db_call)
    if static_tbl is not None:
        resolved = db_call.index.resolve_table(static_tbl, db_call.ctx)
        if resolved:
            op = "write" if step_names[0] in _VECTORSTORE_WRITE_METHODS else "read"
            db_call.accesses.append(
                DbAccess(
                    file=db_call.rel_path,
                    line=db_call.line,
                    function=db_call.fn,
                    op=op,
                    table=resolved,
                )
            )
            return True
    reason = (
        "VectorStore table_name comes from configuration variable"
        if from_cfg
        else "Dynamic VectorStore table_name could not be statically resolved"
    )
    db_call.unresolved.append(
        UnresolvedItem(
            file=db_call.rel_path,
            line=db_call.line,
            kind="db_access",
            reason=reason,
        )
    )
    return True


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

    consts = index.resolve_consts_for_file(rel_path, imap)
    scopes = ScopeCache(tree, src, consts)

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        scope = scopes.get(node)
        root, steps = unwind_call_chain(node, src)
        if not steps:
            fn_short = node_text(node.child_by_field_name("function"), src).split(".")[-1]
            if fn_short == "prefetch_related_objects":
                _extract_prefetch_related_objects(
                    node, rel_path, line, fn, src, scope, imap, consts, index, ctx, accesses
                )
            continue

        root_text = node_text(root, src)
        step_names = [step[0] for step in steps]
        db_call = DbCallContext(
            rel_path=rel_path,
            line=line,
            fn=fn,
            src=src,
            scope=scope,
            imap=imap,
            consts=consts,
            index=index,
            ctx=ctx,
            accesses=accesses,
            unresolved=unresolved,
        )
        dj_models, handled = resolve_django_target(root, steps, step_names, node, db_call)
        if handled:
            continue
        if dj_models:
            for dj_model in dj_models:
                extract_django_chain(dj_model, steps, step_names, db_call)
            continue
        if try_sqlalchemy_chain(root_text, steps, step_names, db_call):
            continue
        if _handle_raw_sql_call(root_text, steps, step_names, db_call):
            continue
        _handle_vectorstore_call(root_text, steps, step_names, db_call)

    return accesses, unresolved
