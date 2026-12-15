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
    rules_blob: bytes = b"m1-init", prompt_blob: bytes | None = None
) -> str:
    """Build deterministic version string; changes only when code, rules, or prompt change."""
    rules_sha = hashlib.sha256(rules_blob).hexdigest()[:8]
    ver = f"codefacts {PKG_VERSION} rules {rules_sha}"
    if prompt_blob is not None:
        prompt_sha = hashlib.sha256(prompt_blob).hexdigest()[:8]
        ver += f" prompt {prompt_sha}"
    return ver


@dataclass
class AnalyzerContext:
    root: Path
    tables: list[str] = field(default_factory=lambda: list[str]())
    table_schemas: dict[str, set[str]] = field(default_factory=lambda: dict[str, set[str]]())
    llm_complete: CompleteFn | None = None


@dataclass
class FileFacts:
    db_accesses: list[DbAccess] = field(default_factory=lambda: list[DbAccess]())
    log_writes: list[LogWrite] = field(default_factory=lambda: list[LogWrite]())
    log_formats: list[LogFormat] = field(default_factory=lambda: list[LogFormat]())
    config_reads: list[ConfigRead] = field(default_factory=lambda: list[ConfigRead]())
    outbound_calls: list[OutboundCall] = field(default_factory=lambda: list[OutboundCall]())
    unresolved: list[UnresolvedItem] = field(default_factory=lambda: list[UnresolvedItem]())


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
