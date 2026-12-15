"""Prompt templates and prompt_blob loader for optional LLM resolution."""

from __future__ import annotations

from pathlib import Path

SYSTEM_PROMPT = """You are a static code-facts resolver.
Output ONLY a valid JSON array. No markdown fences, prose, or explanations.
Use ONLY tables and columns listed in <schema>. Never invent table or column names.
If you are uncertain or the evidence is insufficient, return []."""

DB_RESOLVE_PROMPT = """Resolve the unresolved database access at line {line} of {file}.

<context>
<function>{function}</function>
<reason>{reason}</reason>
</context>

<schema>
{schema}
</schema>

<code>
{snippet}
</code>

Return a JSON array of objects with this exact flat shape:
[{{"op": "read" | "write", "table": "<schema.table from schema>",
  "filter_columns": ["col"], "join_columns": ["col"], "conditions": ["cond"]}}]
Return [] if uncertain."""

LOG_LINEAGE_PROMPT = """Resolve log fields and table.column lineage at line {line} of {file}.

<context>
<function>{function}</function>
<detail>{task_detail}</detail>
<existing_fields>{existing_fields}</existing_fields>
</context>

<schema>
{schema}
</schema>

<code>
{snippet}
</code>

Return a JSON array of objects with this exact flat shape:
[{{"name": "<field_name>", "from": "<table.column from schema or empty string>"}}]
Return [] if uncertain."""


def load_prompt_blob() -> bytes:
    """Return normalized prompt file bytes for deterministic analyzer_version hashing."""
    return Path(__file__).read_bytes().replace(b"\r\n", b"\n")
