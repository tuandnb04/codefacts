"""VectorStore collection/table access extraction for Python."""

from codefacts.languages.python.ast_utils import (
    CallStep,
    call_args,
    eval_string_expr,
)
from codefacts.languages.python.db.common import DbCallContext
from codefacts.ts_utils import (
    node_text,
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
        "chromadb",
        "langchain_chroma",
        "langchain_community",
        "langchain_google_alloydb_pg",
        "langchain_milvus",
        "langchain_pinecone",
        "langchain_postgres",
        "langchain_qdrant",
        "langchain_weaviate",
        "pgvector",
        "pymilvus",
        "qdrant_client",
        "weaviate",
    }
)


def _resolve_vectorstore_table(root_text: str, call: DbCallContext) -> tuple[str | None, bool]:
    cfg_vars, _ = call.index.resolve_config_scope(call.rel_path, call.imap, set())
    lookup = call.consts.new_child(call.scope.var_strings)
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


def try_vectorstore_call(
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
