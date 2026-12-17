from pathlib import Path

from codefacts.llm.resolver import LlmStats, load_complete_fn_hook, resolve_with_llm
from codefacts.llm.snippets import (
    SnippetLanguageSpec,
    register_snippet_language,
    unregister_snippet_language,
)


def load_llm_blob() -> bytes:
    """Return normalized bytes of all llm/*.py files for analyzer_version hashing."""
    llm_dir = Path(__file__).parent
    parts: list[bytes] = []
    for py_file in sorted(llm_dir.rglob("*.py"), key=lambda p: p.relative_to(llm_dir).as_posix()):
        rel = py_file.relative_to(llm_dir).as_posix().encode("utf-8")
        content = py_file.read_bytes().replace(b"\r\n", b"\n")
        parts.append(rel + b"\0" + content + b"\0")
    return b"".join(parts) if parts else b"empty"


__all__ = [
    "LlmStats",
    "SnippetLanguageSpec",
    "load_complete_fn_hook",
    "load_llm_blob",
    "register_snippet_language",
    "resolve_with_llm",
    "unregister_snippet_language",
]
