"""Python db_accesses extractor (Django ORM, SQLAlchemy, Raw SQL, VectorStore)."""

from collections import ChainMap

from tree_sitter import Node, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    CallStep,
    FunctionScope,
    ImportMap,
    ScopeCache,
    call_args,
    callee_text,
    enclosing_function,
    eval_string_expr,
    ident_tokens,
    is_outermost_chain_call,
    node_text,
    unwind_call_chain,
    unwrap_await,
    walk,
)
from codefacts.languages.python.db.common import DbCallContext
from codefacts.languages.python.db.django import extract_django_chain
from codefacts.languages.python.db.django_resolve import (
    extract_lookup_strings,
    resolve_django_target,
    resolve_expr_model,
    resolve_relation_path_models,
)
from codefacts.languages.python.db.sql import describe_unresolved_sql, extract_sql, resolve_sql_expr
from codefacts.languages.python.db.sqlalchemy import try_sqlalchemy_chain
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.patterns import is_http_client_ctor
from codefacts.schema import DbAccess, UnresolvedItem
from codefacts.sql_extract import SQL_KEYWORDS

__all__ = ["extract_db_accesses"]

_SQL_RECEIVER_TOKENS = frozenset({"cursor", "cur", "conn", "connection", "db", "pool"})
_RAW_SQL_METHODS = frozenset(
    {"execute", "executemany", "executescript", "fetch", "fetchrow", "fetchval", "fetchmany"}
)
_RAW_SQL_FETCH_SUFFIXES = frozenset(
    {
        "fetchall",
        "fetchone",
        "fetchmany",
        "scalar",
        "scalars",
        "all",
        "first",
        "one",
        "close",
        "mappings",
    }
)
_RAW_SQL_CTOR_STEPS = frozenset({"cursor", "connect", "acquire"})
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
        "chromadb",
        "langchain_chroma",
        "langchain_google_alloydb_pg",
        "langchain_pinecone",
        "langchain_postgres",
        "langchain_qdrant",
        "pgvector",
        "qdrant_client",
    }
)


def _is_sql_receiver(root_text: str, scope: FunctionScope, imap: ImportMap, src: bytes) -> bool:
    for raw_rhs in scope.var_exprs.get(root_text, []):
        rhs = unwrap_await(raw_rhs)
        if rhs is not None and rhs.type == "call":
            fn_text = callee_text(rhs, src)
            if is_http_client_ctor(fn_text, imap):
                return False
            if fn_text.endswith((".cursor", ".connect", ".acquire")) or fn_text in (
                "cursor",
                "connect",
                "acquire",
            ):
                return True
    # Match whole identifier tokens to avoid false positives like "currency" matching "cur".
    return bool(ident_tokens(root_text) & _SQL_RECEIVER_TOKENS)


def _extract_prefetch_related_objects(node: Node, call: DbCallContext) -> None:
    pos_args, _ = call_args(node)
    if len(pos_args) < 2:
        return
    obj_node = pos_args[0]
    if obj_node.type == "list" and obj_node.named_children:
        obj_node = obj_node.named_children[0]
    base_model = resolve_expr_model(obj_node, call, allow_guess=False)
    if base_model is None:
        return
    for lookup_path in extract_lookup_strings(
        pos_args[1:], call.src, call.scope, call.consts
    ):
        for rel_model in resolve_relation_path_models(base_model, lookup_path, call.index):
            call.emit_table(rel_model.table, "read", emit_unresolved=False)


def _handle_raw_sql_call(
    root_text: str,
    steps: list[CallStep],
    step_names: list[str],
    call: DbCallContext,
) -> bool:
    exec_idx = next((i for i, m in enumerate(step_names) if m in _RAW_SQL_METHODS), -1)
    if exec_idx == -1:
        return False
    prefix = step_names[:exec_idx]
    suffix = step_names[exec_idx + 1 :]
    if prefix and prefix[-1] not in _RAW_SQL_CTOR_STEPS:
        return False
    if any(s not in _RAW_SQL_FETCH_SUFFIXES for s in suffix):
        return False
    is_receiver = _is_sql_receiver(root_text, call.scope, call.imap, call.src)
    if exec_idx == 0 and not is_receiver:
        return False
    if exec_idx > 0 and not (is_receiver or any(s in _RAW_SQL_CTOR_STEPS for s in prefix)):
        return False
    pos_args, kw_args = steps[exec_idx][2], steps[exec_idx][3]
    sql_arg = (
        pos_args[0]
        if pos_args
        else (
            kw_args.get("query")
            or kw_args.get("sql")
            or kw_args.get("statement")
            or kw_args.get("operation")
        )
    )
    if sql_arg is not None:
        sql_str = resolve_sql_expr(sql_arg, call)
        is_fetch = step_names[exec_idx].startswith("fetch")
        if sql_str and SQL_KEYWORDS.search(sql_str):
            extract_sql(sql_str, call)
        elif sql_str is None and (not is_fetch or call.imap.has_package("asyncpg")):
            call.add_unresolved(describe_unresolved_sql(sql_arg, call))
    return True


def _resolve_vectorstore_table(root_text: str, call: DbCallContext) -> tuple[str | None, bool]:
    """Return (resolved_static_table, comes_from_config) for a VectorStore receiver."""
    cfg_vars, _ = call.index.resolve_config_scope(call.rel_path, call.imap, set())
    lookup = ChainMap(call.scope.var_strings, dict(call.consts))
    for rhs in reversed(call.scope.var_exprs.get(root_text, [])):
        if rhs.type != "call":
            continue
        _, kw_args = call_args(rhs)
        tbl_node = kw_args.get("table_name") or kw_args.get("collection_name")
        if tbl_node is None:
            continue
        if tbl_node.type == "identifier" and node_text(tbl_node, call.src) in cfg_vars:
            return None, True
        static_tbl = eval_string_expr(tbl_node, call.src, lookup)
        if static_tbl:
            return static_tbl, False
        return None, False
    return None, False


def _handle_vectorstore_call(
    root_text: str,
    steps: list[CallStep],
    step_names: list[str],
    call: DbCallContext,
) -> bool:
    if len(steps) != 1 or step_names[0] not in _VECTORSTORE_METHODS:
        return False
    if not call.imap.has_any_package(_VECTORSTORE_PACKAGES):
        return False
    static_tbl, from_cfg = _resolve_vectorstore_table(root_text, call)
    if static_tbl is not None:
        op = "write" if step_names[0] in _VECTORSTORE_WRITE_METHODS else "read"
        if call.emit_table(static_tbl, op, emit_unresolved=False):
            return True
    reason = (
        "VectorStore table_name comes from configuration variable"
        if from_cfg
        else "Dynamic VectorStore table_name could not be statically resolved"
    )
    call.add_unresolved(reason)
    return True


def extract_db_accesses(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    ctx: AnalyzerContext,
    scopes: ScopeCache | None = None,
) -> tuple[list[DbAccess], list[UnresolvedItem]]:
    accesses: list[DbAccess] = []
    unresolved: list[UnresolvedItem] = []

    consts = index.resolve_consts_for_file(rel_path, imap)
    if scopes is None:
        scopes = ScopeCache(tree, src, consts)

    for node in walk(tree.root_node):
        if not is_outermost_chain_call(node):
            continue
        line = node.start_point[0] + 1
        fn = enclosing_function(node, src)
        scope = scopes.get(node)
        call = DbCallContext(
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
        root, steps = unwind_call_chain(node, src)
        if not steps:
            fn_short = callee_text(node, src).split(".")[-1]
            if fn_short == "prefetch_related_objects":
                _extract_prefetch_related_objects(node, call)
            continue

        root_text = node_text(root, src)
        step_names = [step[0] for step in steps]
        dj_models, handled = resolve_django_target(root, steps, step_names, node, call)
        if handled:
            continue
        if dj_models:
            for dj_model in dj_models:
                extract_django_chain(dj_model, steps, step_names, call)
            continue
        if try_sqlalchemy_chain(root_text, steps, step_names, call):
            continue
        if _handle_raw_sql_call(root_text, steps, step_names, call):
            continue
        _handle_vectorstore_call(root_text, steps, step_names, call)

    return accesses, unresolved
