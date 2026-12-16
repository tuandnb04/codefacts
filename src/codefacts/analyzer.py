"""Core analyzer interfaces and version helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
from collections.abc import Callable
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


def _get_pkg_version() -> str:
    try:
        return importlib.metadata.version("codefacts")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


PKG_VERSION = _get_pkg_version()


def compute_analyzer_version(
    rules_blob: bytes = b"m1-init",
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
class AnalyzerContext:
    root: Path
    tables: list[str] = field(default_factory=list)
    table_schemas: dict[str, set[str]] = field(default_factory=dict)
    llm_complete: CompleteFn | None = None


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

    def index_repo(self, files: list[tuple[str, Path, str]], ctx: AnalyzerContext) -> None: ...

    def extract_file(self, rel_path: str, abs_path: Path, ctx: AnalyzerContext) -> FileFacts: ...


def merge_into_report(report: CodeFactsReport, facts: FileFacts) -> None:
    report.db_accesses.extend(facts.db_accesses)
    report.log_writes.extend(facts.log_writes)
    report.log_formats.extend(facts.log_formats)
    report.config_reads.extend(facts.config_reads)
    report.outbound_calls.extend(facts.outbound_calls)
    report.unresolved.extend(facts.unresolved)
