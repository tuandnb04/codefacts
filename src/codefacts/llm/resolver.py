"""Optional LLM resolver for unresolved db_access/log_write items and missing log lineage."""

from __future__ import annotations

import importlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from codefacts.analyzer import AnalyzerContext, CompleteFn
from codefacts.llm.prompts import DB_RESOLVE_PROMPT, LOG_LINEAGE_PROMPT, SYSTEM_PROMPT
from codefacts.llm.snippets import SnippetCutter
from codefacts.schema import CodeFactsReport, DbAccess, LogField, LogWrite, UnresolvedItem

DEFAULT_TOKEN_BUDGET = 2_000_000
MAX_SCHEMA_TABLES = 40

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_COND_COL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=")


@dataclass
class LlmStats:
    prompts_sent: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    resolved_db: int = 0
    resolved_logs: int = 0
    enriched_log_fields: int = 0
    budget_exceeded: bool = False
    errors: int = 0

    @property
    def estimated_total_tokens(self) -> int:
        return self.estimated_input_tokens + self.estimated_output_tokens


def _apply_task_response(
    task: _Task,
    parsed: list[dict[str, Any]],
    fn_name: str,
    allowed: dict[str, set[str]],
    report: CodeFactsReport,
    existing_db: set[tuple[str, int, str, str]],
    existing_log_locs: set[tuple[str, int]],
    resolved_unresolved: set[tuple[str, int, str, str]],
    stats: LlmStats,
) -> None:
    # Only accept LLM outputs whose tables/columns exist in `allowed` to prevent hallucinations.
    if task.kind == "db_access" and task.unresolved is not None:
        added = _apply_db_items(
            parsed, task.file, task.line, fn_name, allowed, report, existing_db
        )
        if added > 0:
            stats.resolved_db += added
            resolved_unresolved.add(
                (
                    task.unresolved.file,
                    task.unresolved.line,
                    task.unresolved.kind,
                    task.unresolved.reason,
                )
            )
    elif task.kind == "log_write" and task.unresolved is not None:
        if _apply_log_write(
            parsed, task.file, task.line, fn_name, allowed, report, existing_log_locs
        ):
            stats.resolved_logs += 1
            resolved_unresolved.add(
                (
                    task.unresolved.file,
                    task.unresolved.line,
                    task.unresolved.kind,
                    task.unresolved.reason,
                )
            )
    elif task.kind == "log_lineage" and task.log_write is not None:
        stats.enriched_log_fields += _enrich_log_lineage(parsed, task.log_write, allowed, report)


def resolve_with_llm(
    report: CodeFactsReport,
    ctx: AnalyzerContext,
    complete: CompleteFn,
    *,
    changed_files: set[str] | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
) -> LlmStats:
    """Resolve db_access/log_write unresolved items and missing log_write lineage via LLM."""
    stats = LlmStats()
    scope_files = set(report.files) if changed_files is None else changed_files
    allowed = _build_allowed_schema(ctx)
    cutter = SnippetCutter(ctx.root)

    existing_db = {(d.file, d.line, d.op, d.table) for d in report.db_accesses}
    existing_log_locs = {(lw.file, lw.line) for lw in report.log_writes}
    tasks = _collect_tasks(report, scope_files)
    resolved_unresolved: set[tuple[str, int, str, str]] = set()

    for task in tasks:
        fn_name, snippet = cutter.cut(task.file, task.line)
        same_file_tables = {d.table for d in report.db_accesses if d.file == task.file}
        schema_str = _format_relevant_schema(
            allowed, task.file, snippet, same_file_tables=same_file_tables
        )
        user_prompt = _build_user_prompt(task, fn_name, snippet, schema_str)
        if user_prompt is None:
            continue

        in_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_prompt)
        if stats.estimated_total_tokens + in_tokens > token_budget:
            stats.budget_exceeded = True
            break

        stats.prompts_sent += 1
        stats.estimated_input_tokens += in_tokens
        try:
            raw_resp = complete(SYSTEM_PROMPT, user_prompt)
        except Exception:
            stats.errors += 1
            continue
        if not isinstance(raw_resp, str):
            stats.errors += 1
            continue
        stats.estimated_output_tokens += estimate_tokens(raw_resp)

        parsed = _parse_json_array(raw_resp)
        if parsed:
            _apply_task_response(
                task,
                parsed,
                fn_name,
                allowed,
                report,
                existing_db,
                existing_log_locs,
                resolved_unresolved,
                stats,
            )

    if resolved_unresolved:
        report.unresolved = [
            u
            for u in report.unresolved
            if (u.file, u.line, u.kind, u.reason) not in resolved_unresolved
        ]

    return stats


def load_complete_fn_hook(hook_spec: str | None = None) -> CompleteFn | None:
    """Load `module:attr` from CODEFACTS_LLM_HOOK (or hook_spec) via importlib."""
    raw_spec = hook_spec if hook_spec is not None else os.environ.get("CODEFACTS_LLM_HOOK", "")
    spec = raw_spec.strip()
    if not spec:
        return None
    if ":" not in spec:
        raise ValueError(f"Invalid CODEFACTS_LLM_HOOK '{spec}'; expected 'module:callable'")
    mod_name, attr_path = spec.split(":", 1)
    if not mod_name or not attr_path:
        raise ValueError(f"Invalid CODEFACTS_LLM_HOOK '{spec}'; expected 'module:callable'")
    obj: Any = importlib.import_module(mod_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"CODEFACTS_LLM_HOOK '{spec}' is not callable")
    return obj  # type: ignore[no-any-return]


def estimate_tokens(text: str) -> int:
    """Estimate token count using ~4 characters per token."""
    return len(text) // 4


@dataclass(frozen=True)
class _Task:
    file: str
    line: int
    kind: str  # "db_access" | "log_write" | "log_lineage"
    unresolved: UnresolvedItem | None = None
    log_write: LogWrite | None = None


def _collect_tasks(report: CodeFactsReport, scope_files: set[str]) -> list[_Task]:
    tasks: list[_Task] = []
    for item in report.unresolved:
        if item.file in scope_files and item.kind in ("db_access", "log_write"):
            tasks.append(_Task(file=item.file, line=item.line, kind=item.kind, unresolved=item))
    for lw in report.log_writes:
        if lw.file in scope_files and any(not f.from_ for f in lw.fields):
            tasks.append(_Task(file=lw.file, line=lw.line, kind="log_lineage", log_write=lw))
    tasks.sort(key=lambda t: (t.file, t.line, t.kind))
    return tasks


def _build_user_prompt(task: _Task, fn_name: str, snippet: str, schema_str: str) -> str | None:
    if task.kind == "db_access" and task.unresolved is not None:
        return DB_RESOLVE_PROMPT.format(
            file=task.file,
            line=task.line,
            function=fn_name,
            reason=task.unresolved.reason,
            schema=schema_str,
            snippet=snippet,
        )
    if task.kind == "log_write" and task.unresolved is not None:
        return LOG_LINEAGE_PROMPT.format(
            file=task.file,
            line=task.line,
            function=fn_name,
            task_detail=task.unresolved.reason,
            existing_fields="[]",
            schema=schema_str,
            snippet=snippet,
        )
    if task.kind == "log_lineage" and task.log_write is not None:
        missing = [f.name for f in task.log_write.fields if not f.from_]
        return LOG_LINEAGE_PROMPT.format(
            file=task.file,
            line=task.line,
            function=task.log_write.function,
            task_detail="Infer table.column lineage for existing log fields",
            existing_fields=json.dumps(missing),
            schema=schema_str,
            snippet=snippet,
        )
    return None


def _build_allowed_schema(ctx: AnalyzerContext) -> dict[str, set[str]]:
    if ctx.tables:
        return {tbl: set(ctx.table_schemas.get(tbl, set())) for tbl in ctx.tables}
    return {tbl: set(cols) for tbl, cols in ctx.table_schemas.items()}


def _format_relevant_schema(
    allowed: dict[str, set[str]],
    rel_path: str,
    snippet: str,
    *,
    same_file_tables: set[str] | None = None,
) -> str:
    if not allowed:
        return "(no schema available)"
    raw_tokens = _IDENT_RE.findall(rel_path + " " + snippet)
    tokens: set[str] = set()
    for tok in raw_tokens:
        tokens.add(tok.lower())
        snake = _CAMEL_SPLIT_RE.sub(r"\1_\2", tok).lower()
        tokens.update(p for p in snake.split("_") if p)

    co_tables = same_file_tables or set()
    scored: list[tuple[int, str]] = []
    for tbl in sorted(allowed):
        bare = tbl.split(".")[-1].lower()
        score = 4 if tbl in co_tables else 0
        no_app = bare.split("_", 1)[-1] if "_" in bare else bare
        if bare in tokens or bare.replace("_", "") in tokens or no_app in tokens:
            score += 3
        else:
            part_hits = sum(1 for p in bare.split("_") if len(p) > 2 and p in tokens)
            if part_hits:
                score += min(2, part_hits)
        if score > 0:
            scored.append((score, tbl))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = [tbl for _, tbl in scored[:MAX_SCHEMA_TABLES]]
    if not chosen:
        chosen = sorted(allowed)[:MAX_SCHEMA_TABLES]
    lines: list[str] = []
    for tbl in chosen:
        cols = sorted(allowed[tbl])
        lines.append(f"{tbl}({', '.join(cols)})" if cols else tbl)
    return "\n".join(lines)


def _resolve_table_name(raw_table: str, allowed: dict[str, set[str]]) -> str | None:
    cleaned = raw_table.strip()
    if not cleaned:
        return None
    if cleaned in allowed:
        return cleaned
    bare = cleaned.split(".")[-1]
    matches = [t for t in allowed if t.split(".")[-1] == bare]
    if len(matches) == 1:
        return matches[0]
    return None


def _resolve_column_lineage(raw_from: str, allowed: dict[str, set[str]]) -> str:
    cleaned = raw_from.strip()
    if not cleaned or "." not in cleaned:
        return ""
    raw_table, col = cleaned.rsplit(".", 1)
    col = col.strip()
    if not col:
        return ""
    resolved_table = _resolve_table_name(raw_table, allowed)
    if resolved_table is None:
        return ""
    cols = allowed[resolved_table]
    if not _IDENT_RE.fullmatch(col) or (cols and col not in cols):
        return ""
    return f"{resolved_table}.{col}"


def _parse_json_array(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        return []
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end <= start:
            return []
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _valid_columns(raw: object, known_cols: set[str]) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            col = item.strip()
            if col and _IDENT_RE.fullmatch(col) and (not known_cols or col in known_cols):
                out.append(col)
    return out


def _valid_conditions(raw: object, known_cols: set[str]) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        cond = item.strip()
        if not cond:
            continue
        m = _COND_COL_RE.match(cond)
        if m and known_cols and m.group(1) not in known_cols:
            continue
        out.append(cond)
    return out


def _apply_db_items(
    items: list[dict[str, Any]],
    rel_path: str,
    line: int,
    fn_name: str,
    allowed: dict[str, set[str]],
    report: CodeFactsReport,
    existing_keys: set[tuple[str, int, str, str]],
) -> int:
    added = 0
    for item in items:
        op = item.get("op")
        raw_table = item.get("table")
        if op not in ("read", "write") or not isinstance(raw_table, str):
            continue
        table = _resolve_table_name(raw_table, allowed)
        if table is None:
            continue
        key = (rel_path, line, op, table)
        if key in existing_keys:
            continue
        known_cols = allowed[table]
        filter_cols = _valid_columns(item.get("filter_columns"), known_cols)
        join_cols = _valid_columns(item.get("join_columns"), known_cols)
        conditions = _valid_conditions(item.get("conditions"), known_cols)
        report.db_accesses.append(
            DbAccess(
                file=rel_path,
                line=line,
                function=fn_name,
                op=op,
                table=table,
                filter_columns=filter_cols,
                join_columns=join_cols,
                conditions=conditions,
                found_by="llm",
            )
        )
        existing_keys.add(key)
        added += 1
    return added


def _apply_log_write(
    items: list[dict[str, Any]],
    rel_path: str,
    line: int,
    fn_name: str,
    allowed: dict[str, set[str]],
    report: CodeFactsReport,
    existing_log_locs: set[tuple[str, int]],
) -> bool:
    if (rel_path, line) in existing_log_locs:
        return False
    new_fields: list[LogField] = []
    for entry in items:
        name = entry.get("name")
        raw_from = entry.get("from", "")
        if isinstance(name, str) and name.strip():
            lineage = (
                _resolve_column_lineage(raw_from, allowed) if isinstance(raw_from, str) else ""
            )
            new_fields.append(LogField(name=name.strip(), from_=lineage))
    if not new_fields:
        return False
    report.log_writes.append(
        LogWrite(file=rel_path, line=line, function=fn_name, fields=new_fields, found_by="llm")
    )
    existing_log_locs.add((rel_path, line))
    return True


def _enrich_log_lineage(
    items: list[dict[str, Any]],
    log_write: LogWrite,
    allowed: dict[str, set[str]],
    report: CodeFactsReport,
) -> int:
    lineage_map: dict[str, str] = {}
    for entry in items:
        name = entry.get("name")
        raw_from = entry.get("from", "")
        if isinstance(name, str) and name.strip() and isinstance(raw_from, str) and raw_from:
            resolved = _resolve_column_lineage(raw_from, allowed)
            if resolved:
                lineage_map[name.strip()] = resolved
    if not lineage_map:
        return 0
    enriched = 0
    updated_fields: list[LogField] = []
    for f in log_write.fields:
        if not f.from_ and f.name in lineage_map:
            updated_fields.append(LogField(name=f.name, from_=lineage_map[f.name]))
            enriched += 1
        else:
            updated_fields.append(f)
    if enriched == 0:
        return 0
    idx = report.log_writes.index(log_write)
    report.log_writes[idx] = LogWrite(
        file=log_write.file,
        line=log_write.line,
        function=log_write.function,
        fields=updated_fields,
        found_by=log_write.found_by,
    )
    return enriched
