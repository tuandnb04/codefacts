"""Optional LLM resolution helpers and hook loaders."""

from pathlib import Path

from codefacts.analyzer import hash_python_tree
from codefacts.llm.resolver import LlmStats, load_complete_fn_hook, resolve_with_llm
from codefacts.llm.snippets import (
    SnippetLanguageSpec,
    register_snippet_language,
    unregister_snippet_language,
)


def load_llm_blob() -> bytes:
    """Return normalized bytes of all llm/*.py files for analyzer_version hashing."""
    return hash_python_tree(Path(__file__).parent)


__all__ = [
    "LlmStats",
    "SnippetLanguageSpec",
    "load_complete_fn_hook",
    "load_llm_blob",
    "register_snippet_language",
    "resolve_with_llm",
    "unregister_snippet_language",
]
