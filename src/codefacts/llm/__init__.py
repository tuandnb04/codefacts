"""Optional LLM resolution package for codefacts."""

from codefacts.llm.prompts import load_prompt_blob
from codefacts.llm.resolver import LlmStats, load_complete_fn_hook, resolve_with_llm

__all__ = ["LlmStats", "load_complete_fn_hook", "load_prompt_blob", "resolve_with_llm"]
