"""Optional LLM resolver for unresolved db_access/log_write items and missing log lineage."""

from __future__ import annotations

import importlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tree_sitter import Node, Parser, Tree

from codefacts.analyzer import AnalyzerContext, CompleteFn
from codefacts.languages.python.ast_utils import PY_LANGUAGE, enclosing_function, walk
from codefacts.llm.prompts import DB_RESOLVE_PROMPT, LOG_LINEAGE_PROMPT, SYSTEM_PROMPT
from codefacts.schema import CodeFactsReport, DbAccess, LogField, LogWrite, UnresolvedItem

DEFAULT_TOKEN_BUDGET = 2_000_000
MAX_SNIPPET_LINES = 120
MAX_IMPORT_LINES = 30
MAX_SCHEMA_TABLES = 40

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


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


def estimate_tokens(text: str) -> int:
    return len(text) // 4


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


class _SnippetCutter:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._parser = Parser(PY_LANGUAGE)
        self._cache: dict[str, tuple[bytes, Tree | None, list[str]]] = {}

    def _load(self, rel_path: str) -> tuple[bytes, Tree | None, list[str]]:
        if rel_path in self._cache:
            return self._cache[rel_path]
        abs_path = self._root / rel_path
        try:
            src = abs_path.read_bytes()
        except OSError:
            entry: tuple[bytes, Tree | None, list[str]] = (b"", None, [])
            self._cache[rel_path] = entry
            return entry
        lines = src.decode("utf-8", errors="ignore").splitlines()
        tree = self._parser.parse(src) if abs_path.suffix == ".py" else None
        entry = (src, tree, lines)
        self._cache[rel_path] = entry
        return entry

    def cut(self, rel_path: str, target_line: int) -> tuple[str, str]:
        """Return (enclosing_function_name, numbered_snippet_within_budget)."""
        src, tree, lines = self._load(rel_path)
        if not lines:
            return "<module>", ""

        if tree is None:
            half = MAX_SNIPPET_LINES // 2
            start = max(1, target_line - half)
            end = min(len(lines), start + MAX_SNIPPET_LINES - 1)
            return "<module>", self._format_lines(lines, [(start, end)])

        import_ranges: list[tuple[int, int]] = []
        import_count = 0
        for child in tree.root_node.named_children:
            if child.type in ("import_statement", "import_from_statement"):
                s_ln = child.start_point[0] + 1
                e_ln = child.end_point[0] + 1
                span = e_ln - s_ln + 1
                if import_count + span > MAX_IMPORT_LINES:
                    break
                import_ranges.append((s_ln, e_ln))
                import_count += span

        fn_node = self._find_enclosing_function(tree.root_node, target_line - 1)
        if fn_node is not None:
            fn_name = enclosing_function(fn_node.child_by_field_name("body") or fn_node, src)
            outer = (
                fn_node.parent
                if fn_node.parent is not None and fn_node.parent.type == "decorated_definition"
                else fn_node
            )
            fn_start = outer.start_point[0] + 1
            fn_end = outer.end_point[0] + 1
        else:
            fn_name = "<module>"
            fn_start = max(1, target_line - 40)
            fn_end = min(len(lines), target_line + 40)

        remaining = max(20, MAX_SNIPPET_LINES - import_count)
        if fn_end - fn_start + 1 > remaining:
            half = remaining // 2
            fn_start = max(fn_start, target_line - half)
            fn_end = min(fn_end, fn_start + remaining - 1)

        ranges = self._merge_ranges(import_ranges + [(fn_start, fn_end)])
        return fn_name, self._format_lines(lines, ranges)

    @staticmethod
    def _find_enclosing_function(root: Node, zero_line: int) -> Node | None:
        best: Node | None = None
        for node in walk(root):
            if node.type == "function_definition":
                if node.start_point[0] <= zero_line <= node.end_point[0]:
                    best = node
        return best

    @staticmethod
    def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not ranges:
            return []
        ordered = sorted(ranges)
        merged: list[tuple[int, int]] = [ordered[0]]
        for start, end in ordered[1:]:
            prev_s, prev_e = merged[-1]
            if start <= prev_e + 1:
                merged[-1] = (prev_s, max(prev_e, end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _format_lines(lines: list[str], ranges: list[tuple[int, int]]) -> str:
        out: list[str] = []
        for idx, (start, end) in enumerate(ranges):
            if idx > 0:
                out.append("...")
            for ln in range(max(1, start), min(len(lines), end) + 1):
                out.append(f"{ln}: {lines[ln - 1]}")
        return "\n".join(out)


def _build_allowed_schema(ctx: AnalyzerContext) -> dict[str, set[str]]:
    if ctx.tables:
        return {tbl: set(ctx.table_schemas.get(tbl, set())) for tbl in ctx.tables}
    return {tbl: set(cols) for tbl, cols in ctx.table_schemas.items()}


def _resolve_table_name(raw_table: str, allowed: dict[str, set[str]]) -> str | None:
    if not raw_table:
        return None
    if raw_table in allowed:
        return raw_table
    bare = raw_table.split(".")[-1]
    matches = [t for t in allowed if t.split(".")[-1] == bare]
    if len(matches) == 1:
        return matches[0]
    return None


def _resolve_column_lineage(raw_from: str, allowed: dict[str, set[str]]) -> str:
    if not raw_from or "." not in raw_from:
        return ""
    raw_table, col = raw_from.rsplit(".", 1)
    if not col:
        return ""
    resolved_table = _resolve_table_name(raw_table, allowed)
    if resolved_table is None:
        return ""
    cols = allowed[resolved_table]
    if cols and col not in cols:
        return ""
    return f"{resolved_table}.{col}"


def _format_relevant_schema(
    allowed: dict[str, set[str]], rel_path: str, snippet: str
) -> str:
    if not allowed:
        return "(no schema available)"
    tokens = {tok.lower() for tok in _IDENT_RE.findall(rel_path + " " + snippet)}
    scored: list[tuple[int, str]] = []
    for tbl in sorted(allowed):
        bare = tbl.split(".")[-1].lower()
        score = 2 if bare in tokens else (1 if any(p in tokens for p in bare.split("_")) else 0)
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
        filter_cols = [
            c
            for c in item.get("filter_columns", [])
            if isinstance(c, str) and (not known_cols or c in known_cols)
        ]
        join_cols = [
            c
            for c in item.get("join_columns", [])
            if isinstance(c, str) and (not known_cols or c in known_cols)
        ]
        conditions = [c for c in item.get("conditions", []) if isinstance(c, str) and c]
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
        if isinstance(name, str) and name:
            lineage = (
                _resolve_column_lineage(raw_from, allowed) if isinstance(raw_from, str) else ""
            )
            new_fields.append(LogField(name=name, from_=lineage))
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
        if isinstance(name, str) and isinstance(raw_from, str) and raw_from:
            resolved = _resolve_column_lineage(raw_from, allowed)
            if resolved:
                lineage_map[name] = resolved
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
    idx = report.log_writes.index(log_write)
    report.log_writes[idx] = LogWrite(
        file=log_write.file,
        line=log_write.line,
        function=log_write.function,
        fields=updated_fields,
        found_by=log_write.found_by,
    )
    return enriched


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
    cutter = _SnippetCutter(ctx.root)

    existing_db = {(d.file, d.line, d.op, d.table) for d in report.db_accesses}
    existing_log_locs = {(lw.file, lw.line) for lw in report.log_writes}

    tasks: list[tuple[str, int, str, UnresolvedItem | None, LogWrite | None]] = []
    for item in report.unresolved:
        if item.file in scope_files and item.kind in ("db_access", "log_write"):
            tasks.append((item.file, item.line, item.kind, item, None))
    for lw in report.log_writes:
        if lw.file in scope_files and any(not f.from_ for f in lw.fields):
            tasks.append((lw.file, lw.line, "log_lineage", None, lw))
    tasks.sort(key=lambda t: (t[0], t[1], t[2]))

    resolved_unresolved: set[tuple[str, int, str, str]] = set()

    for rel_path, line, task_kind, unres_item, log_write in tasks:
        fn_name, snippet = cutter.cut(rel_path, line)
        schema_str = _format_relevant_schema(allowed, rel_path, snippet)

        if task_kind == "db_access" and unres_item is not None:
            user_prompt = DB_RESOLVE_PROMPT.format(
                file=rel_path,
                line=line,
                function=fn_name,
                reason=unres_item.reason,
                schema=schema_str,
                snippet=snippet,
            )
        elif task_kind == "log_write" and unres_item is not None:
            user_prompt = LOG_LINEAGE_PROMPT.format(
                file=rel_path,
                line=line,
                function=fn_name,
                task_detail=unres_item.reason,
                existing_fields="[]",
                schema=schema_str,
                snippet=snippet,
            )
        elif task_kind == "log_lineage" and log_write is not None:
            missing = [f.name for f in log_write.fields if not f.from_]
            user_prompt = LOG_LINEAGE_PROMPT.format(
                file=rel_path,
                line=line,
                function=log_write.function,
                task_detail="Infer table.column lineage for existing log fields",
                existing_fields=json.dumps(missing),
                schema=schema_str,
                snippet=snippet,
            )
        else:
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
        stats.estimated_output_tokens += estimate_tokens(raw_resp)

        parsed = _parse_json_array(raw_resp)
        if not parsed:
            continue

        if task_kind == "db_access" and unres_item is not None:
            added = _apply_db_items(
                parsed, rel_path, line, fn_name, allowed, report, existing_db
            )
            if added > 0:
                stats.resolved_db += added
                resolved_unresolved.add(
                    (unres_item.file, unres_item.line, unres_item.kind, unres_item.reason)
                )
        elif task_kind == "log_write" and unres_item is not None:
            if _apply_log_write(
                parsed, rel_path, line, fn_name, allowed, report, existing_log_locs
            ):
                stats.resolved_logs += 1
                resolved_unresolved.add(
                    (unres_item.file, unres_item.line, unres_item.kind, unres_item.reason)
                )
        elif task_kind == "log_lineage" and log_write is not None:
            stats.enriched_log_fields += _enrich_log_lineage(parsed, log_write, allowed, report)

    if resolved_unresolved:
        report.unresolved = [
            u
            for u in report.unresolved
            if (u.file, u.line, u.kind, u.reason) not in resolved_unresolved
        ]

    return stats
