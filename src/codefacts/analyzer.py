"""Core analyzer interfaces and version helpers."""

import hashlib
import importlib.metadata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from codefacts.schema import (
    CodeFactsReport,
    ConfigRead,
    DbAccess,
    LogFormat,
    LogWrite,
    OutboundCall,
    UnresolvedItem,
)

# Pluggable LLM callback: complete(system_prompt, user_prompt) -> response_text
CompleteFn = Callable[[str, str], str]
FileEntry = tuple[str, Path, str]


def _get_pkg_version() -> str:
    try:
        return importlib.metadata.version("codefacts")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


PKG_VERSION = _get_pkg_version()


def compute_analyzer_version(
    rules_blob: bytes = b"empty",
    prompt_blob: bytes | None = None,
    tables_blob: bytes | None = None,
) -> str:
    """Build deterministic version string; changes when code, rules, prompt, or tables change."""
    rules_sha = hashlib.sha256(rules_blob).hexdigest()[:8]
    ver = f"codefacts {PKG_VERSION} rules {rules_sha}"
    if prompt_blob is not None:
        prompt_sha = hashlib.sha256(prompt_blob).hexdigest()[:8]
        ver += f" prompt {prompt_sha}"
    if tables_blob is not None:
        tables_sha = hashlib.sha256(tables_blob).hexdigest()[:8]
        ver += f" tables {tables_sha}"
    return ver


@dataclass
class _TableWhitelistCache:
    key: tuple[str, ...] | None = None
    exact: set[str] = field(default_factory=set)
    by_bare: dict[str, list[str]] = field(default_factory=dict)
    by_norm: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class AnalyzerContext:
    root: Path
    tables: list[str] = field(default_factory=list)
    table_schemas: dict[str, set[str]] = field(default_factory=dict)
    _table_cache: _TableWhitelistCache = field(
        default_factory=_TableWhitelistCache, init=False, repr=False, compare=False
    )

    def _ensure_table_cache(self) -> None:
        key = tuple(self.tables)
        if self._table_cache.key == key:
            return
        exact: set[str] = set()
        by_bare: dict[str, list[str]] = {}
        by_norm: dict[str, list[str]] = {}
        for tbl in dict.fromkeys(self.tables):
            exact.add(tbl)
            bare = tbl.split(".")[-1]
            by_bare.setdefault(bare, []).append(tbl)
            by_norm.setdefault(bare.replace("_", ""), []).append(tbl)
        self._table_cache.key = key
        self._table_cache.exact = exact
        self._table_cache.by_bare = by_bare
        self._table_cache.by_norm = by_norm

    def resolve_table(self, raw_table: str, *, strict_whitelist: bool = True) -> str | None:
        """Resolve a table name against --tables whitelist if provided."""
        if not self.tables:
            return raw_table
        self._ensure_table_cache()
        if raw_table in self._table_cache.exact:
            return raw_table
        raw_bare = raw_table.rsplit(".", maxsplit=1)[-1]
        matches = self._table_cache.by_bare.get(raw_bare, [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raw_schema = raw_table.split(".", maxsplit=1)[0] if "." in raw_table else ""
            if raw_schema:
                for m in matches:
                    if m.startswith(raw_schema + "."):
                        return m
            public_match = f"public.{raw_bare}"
            if public_match in self._table_cache.exact:
                return public_match
            return None if strict_whitelist else raw_table
        raw_norm = raw_bare.replace("_", "")
        norm_matches = self._table_cache.by_norm.get(raw_norm, [])
        if len(norm_matches) == 1:
            return norm_matches[0]
        return None if strict_whitelist else raw_table

    def register_table_schema(
        self, table: str, columns: Iterable[str], *, pk_column: str = ""
    ) -> None:
        """Register discovered table columns for optional LLM schema grounding."""
        if not table:
            return
        cols = self.table_schemas.setdefault(table, set())
        cols.update(columns)
        if pk_column:
            cols.add(pk_column)


@dataclass
class FileFacts:
    db_accesses: list[DbAccess] = field(default_factory=list)
    log_writes: list[LogWrite] = field(default_factory=list)
    log_formats: list[LogFormat] = field(default_factory=list)
    config_reads: list[ConfigRead] = field(default_factory=list)
    outbound_calls: list[OutboundCall] = field(default_factory=list)
    unresolved: list[UnresolvedItem] = field(default_factory=list)


class LanguageAnalyzer(Protocol):
    suffixes: frozenset[str]

    def index_repo(self, files: list[FileEntry], ctx: AnalyzerContext) -> None: ...

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts: ...


def merge_into_report(report: CodeFactsReport, facts: FileFacts) -> None:
    report.db_accesses.extend(facts.db_accesses)
    report.log_writes.extend(facts.log_writes)
    report.log_formats.extend(facts.log_formats)
    report.config_reads.extend(facts.config_reads)
    report.outbound_calls.extend(facts.outbound_calls)
    report.unresolved.extend(facts.unresolved)
