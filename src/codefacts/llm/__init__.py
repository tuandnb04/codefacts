"""Optional LLM resolution package for codefacts."""

from codefacts.llm.prompts import load_prompt_blob
from codefacts.llm.resolver import LlmStats, load_complete_fn_hook, resolve_with_llm
from codefacts.llm.snippets import SnippetLanguageSpec, register_snippet_language

__all__ = [
    "LlmStats",
    "SnippetLanguageSpec",
    "load_complete_fn_hook",
    "load_prompt_blob",
    "register_snippet_language",
    "resolve_with_llm",
]
