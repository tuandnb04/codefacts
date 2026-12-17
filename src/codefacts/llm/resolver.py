"""Optional LLM resolver for unresolved db_access/log_write items and missing log lineage."""

import importlib
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Any

from codefacts.analyzer import AnalyzerContext, CompleteFn
from codefacts.llm.prompts import DB_RESOLVE_PROMPT, LOG_LINEAGE_PROMPT, SYSTEM_PROMPT
from codefacts.llm.snippets import SnippetCutter
from codefacts.schema import CodeFactsReport, DbAccess, LogField, LogWrite, UnresolvedItem
from codefacts.ts_utils import ident_tokens

DEFAULT_TOKEN_BUDGET = 2_000_000
# Limit per-prompt schema context to stay well within the 2.3M repo token budget.
MAX_SCHEMA_TABLES = 40

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_COND_COL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


@dataclass(slots=True)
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
    allowed = (
        {tbl: set(ctx.table_schemas.get(tbl, set())) for tbl in ctx.tables}
        if ctx.tables
        else {tbl: set(cols) for tbl, cols in ctx.table_schemas.items()}
    )
    schema_ctx = AnalyzerContext(root=ctx.root, tables=sorted(allowed))
    cutter = SnippetCutter(ctx.root)

    existing_db = {(d.file, d.line, d.op, d.table) for d in report.db_accesses}
    existing_log_locs = {(lw.file, lw.line) for lw in report.log_writes}
    tables_by_file: dict[str, set[str]] = {}
    for d in report.db_accesses:
        tables_by_file.setdefault(d.file, set()).add(d.table)
    tasks = _collect_tasks(report, scope_files)
    resolved_unresolved: set[UnresolvedItem] = set()

    for task in tasks:
        t_file = task.item.file if isinstance(task, _UnresolvedTask) else task.log_write.file
        t_line = task.item.line if isinstance(task, _UnresolvedTask) else task.log_write.line
        fn_name, snippet = cutter.cut(t_file, t_line)
        schema_str = _format_relevant_schema(
            allowed, t_file, snippet, same_file_tables=tables_by_file.get(t_file)
        )
        user_prompt = _build_user_prompt(task, fn_name, snippet, schema_str)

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
            # Drop anything outside the indexed schema to avoid hallucinations
            if isinstance(task, _UnresolvedTask):
                if task.item.kind == "db_access":
                    new_items = _build_db_items(
                        parsed, task.item, fn_name, allowed, schema_ctx, existing_db
                    )
                    if new_items:
                        report.db_accesses.extend(new_items)
                        file_tables = tables_by_file.setdefault(t_file, set())
                        file_tables.update(d.table for d in new_items)
                        stats.resolved_db += len(new_items)
                        resolved_unresolved.add(task.item)
                elif task.item.kind == "log_write":
                    new_lw = _build_log_write(
                        parsed, task.item, fn_name, allowed, schema_ctx, existing_log_locs
                    )
                    if new_lw is not None:
                        report.log_writes.append(new_lw)
                        stats.resolved_logs += 1
                        resolved_unresolved.add(task.item)
            else:
                stats.enriched_log_fields += _enrich_log_lineage(
                    parsed, task.index, task.log_write, allowed, schema_ctx, report
                )

    if resolved_unresolved:
        report.unresolved = [u for u in report.unresolved if u not in resolved_unresolved]

    return stats


def load_complete_fn_hook(hook_spec: str | None = None) -> CompleteFn | None:
    """Load module:attr from CODEFACTS_LLM_HOOK (or hook_spec) via importlib."""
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
    return (len(text) + 2) // 3


@dataclass(frozen=True, slots=True)
class _UnresolvedTask:
    item: UnresolvedItem


@dataclass(frozen=True, slots=True)
class _LineageTask:
    index: int
    log_write: LogWrite


_Task = _UnresolvedTask | _LineageTask


def _collect_tasks(report: CodeFactsReport, scope_files: set[str]) -> list[_Task]:
    tasks: list[_Task] = []
    for item in report.unresolved:
        if item.file in scope_files and item.kind in ("db_access", "log_write"):
            tasks.append(_UnresolvedTask(item=item))
    for idx, lw in enumerate(report.log_writes):
        if lw.file in scope_files and any(not f.from_ for f in lw.fields):
            tasks.append(_LineageTask(index=idx, log_write=lw))
    tasks.sort(
        key=lambda t: (
            (t.item.file, t.item.line, t.item.kind)
            if isinstance(t, _UnresolvedTask)
            else (t.log_write.file, t.log_write.line, "log_lineage")
        )
    )
    return tasks


def _build_user_prompt(task: _Task, fn_name: str, snippet: str, schema_str: str) -> str:
    if isinstance(task, _UnresolvedTask):
        item = task.item
        if item.kind == "db_access":
            return DB_RESOLVE_PROMPT.format(
                file=item.file,
                line=item.line,
                function=fn_name,
                reason=item.reason,
                schema=schema_str,
                snippet=snippet,
            )
        return LOG_LINEAGE_PROMPT.format(
            file=item.file,
            line=item.line,
            function=fn_name,
            task_detail=item.reason,
            existing_fields="[]",
            schema=schema_str,
            snippet=snippet,
        )
    lw = task.log_write
    missing = [f.name for f in lw.fields if not f.from_]
    return LOG_LINEAGE_PROMPT.format(
        file=lw.file,
        line=lw.line,
        function=lw.function,
        task_detail="Infer table.column lineage for existing log fields",
        existing_fields=json.dumps(missing),
        schema=schema_str,
        snippet=snippet,
    )


def _format_relevant_schema(
    allowed: dict[str, set[str]],
    rel_path: str,
    snippet: str,
    *,
    same_file_tables: set[str] | None = None,
) -> str:
    if not allowed:
        return "(no schema available)"
    tokens = ident_tokens(rel_path + " " + snippet)

    co_tables = same_file_tables or set()
    scored: list[tuple[int, str]] = []
    for tbl in sorted(allowed):
        bare = tbl.split(".")[-1].lower()
        score = 4 if tbl in co_tables else 0
        if bare in tokens or bare.replace("_", "") in tokens:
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


def _resolve_table_name(
    raw_table: str, allowed: dict[str, set[str]], schema_ctx: AnalyzerContext
) -> str | None:
    cleaned = raw_table.strip()
    if not cleaned or not allowed:
        return None
    return schema_ctx.resolve_table(cleaned, strict_whitelist=True)


def _resolve_column_lineage(
    raw_from: str, allowed: dict[str, set[str]], schema_ctx: AnalyzerContext
) -> str:
    cleaned = raw_from.strip()
    if not cleaned or "." not in cleaned:
        return ""
    raw_table, col = cleaned.rsplit(".", 1)
    col = col.strip()
    if not col:
        return ""
    resolved_table = _resolve_table_name(raw_table, allowed, schema_ctx)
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
        if not m or not cond.split("=", 1)[1].strip():
            continue
        if known_cols and m.group(1) not in known_cols:
            continue
        out.append(cond)
    return out


def _build_db_items(
    items: list[dict[str, Any]],
    unresolved_item: UnresolvedItem,
    fn_name: str,
    allowed: dict[str, set[str]],
    schema_ctx: AnalyzerContext,
    existing_keys: set[tuple[str, int, str, str]],
) -> list[DbAccess]:
    built: list[DbAccess] = []
    for item in items:
        op = item.get("op")
        raw_table = item.get("table")
        if op not in ("read", "write") or not isinstance(raw_table, str):
            continue
        table = _resolve_table_name(raw_table, allowed, schema_ctx)
        if table is None:
            continue
        key = (unresolved_item.file, unresolved_item.line, op, table)
        if key in existing_keys:
            continue
        known_cols = allowed[table]
        built.append(
            DbAccess(
                file=unresolved_item.file,
                line=unresolved_item.line,
                function=fn_name,
                op=op,
                table=table,
                filter_columns=_valid_columns(item.get("filter_columns"), known_cols),
                join_columns=_valid_columns(item.get("join_columns"), known_cols),
                conditions=_valid_conditions(item.get("conditions"), known_cols),
                found_by="llm",
            )
        )
        existing_keys.add(key)
    return built


def _parse_log_fields(
    items: list[dict[str, Any]],
    allowed: dict[str, set[str]],
    schema_ctx: AnalyzerContext,
) -> list[LogField]:
    fields: list[LogField] = []
    idx_by_name: dict[str, int] = {}
    for entry in items:
        name = entry.get("name")
        raw_from = entry.get("from", "")
        if isinstance(name, str) and name.strip():
            cleaned_name = name.strip()
            lineage = (
                _resolve_column_lineage(raw_from, allowed, schema_ctx)
                if isinstance(raw_from, str)
                else ""
            )
            if cleaned_name not in idx_by_name:
                idx_by_name[cleaned_name] = len(fields)
                fields.append(LogField(name=cleaned_name, from_=lineage))
            elif not fields[idx_by_name[cleaned_name]].from_ and lineage:
                fields[idx_by_name[cleaned_name]] = LogField(name=cleaned_name, from_=lineage)
    return fields


def _build_log_write(
    items: list[dict[str, Any]],
    unresolved_item: UnresolvedItem,
    fn_name: str,
    allowed: dict[str, set[str]],
    schema_ctx: AnalyzerContext,
    existing_log_locs: set[tuple[str, int]],
) -> LogWrite | None:
    if (unresolved_item.file, unresolved_item.line) in existing_log_locs:
        return None
    new_fields = _parse_log_fields(items, allowed, schema_ctx)
    if not new_fields:
        return None
    existing_log_locs.add((unresolved_item.file, unresolved_item.line))
    return LogWrite(
        file=unresolved_item.file,
        line=unresolved_item.line,
        function=fn_name,
        fields=new_fields,
        found_by="llm",
    )


def _enrich_log_lineage(
    items: list[dict[str, Any]],
    log_idx: int,
    log_write: LogWrite,
    allowed: dict[str, set[str]],
    schema_ctx: AnalyzerContext,
    report: CodeFactsReport,
) -> int:
    lineage_map = {
        f.name: f.from_ for f in _parse_log_fields(items, allowed, schema_ctx) if f.from_
    }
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
    report.log_writes[log_idx] = replace(log_write, fields=updated_fields)
    return enriched
