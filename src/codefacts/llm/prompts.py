"""Prompt templates and prompt_blob loader for optional LLM resolution."""

from __future__ import annotations

from pathlib import Path

SYSTEM_PROMPT = (
    "Return a JSON array only (no markdown fences or commentary). "
    "Only reference tables and columns present in the provided schema; return [] if unsure."
)

DB_RESOLVE_PROMPT = """Resolve the unresolved database access at line {line} of {file}.

File: {file}:{line}
Function: {function}
Reason: {reason}

Schema:
{schema}

Code:
{snippet}

Return a JSON array of objects:
[{{"op": "read" | "write", "table": "<schema.table from schema>",
  "filter_columns": ["col"], "join_columns": ["col"], "conditions": ["cond"]}}]
Return [] if uncertain."""

LOG_LINEAGE_PROMPT = """Resolve log fields and table.column lineage at line {line} of {file}.

File: {file}:{line}
Function: {function}
Detail: {task_detail}
Existing fields: {existing_fields}

Schema:
{schema}

Code:
{snippet}

Return a JSON array of objects:
[{{"name": "<field_name>", "from": "<table.column from schema or empty string>"}}]
Return [] if uncertain."""


def load_prompt_blob() -> bytes:
    """Return normalized prompt file bytes for deterministic analyzer_version hashing."""
    return Path(__file__).read_bytes().replace(b"\r\n", b"\n")
