"""Core analyzer interfaces and version helpers."""

import hashlib
import importlib.metadata
from collections.abc import Callable, Collection, Iterable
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


def hash_python_tree(
    root_dir: Path,
    *,
    exclude_names: Collection[str] = (),
    exclude_dirs: Collection[str] = (),
) -> bytes:
    """Return normalized bytes of *.py files under root_dir for deterministic version hashing."""
    parts: list[bytes] = []
    for py_file in sorted(root_dir.rglob("*.py"), key=lambda p: p.relative_to(root_dir).as_posix()):
        rel_path = py_file.relative_to(root_dir)
        if py_file.name in exclude_names or any(d in rel_path.parts for d in exclude_dirs):
            continue
        rel = rel_path.as_posix().encode("utf-8")
        content = py_file.read_bytes().replace(b"\r\n", b"\n")
        parts.append(rel + b"\0" + content + b"\0")
    return b"".join(parts) if parts else b"empty"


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


@dataclass(slots=True)
class _WhitelistIndex:
    exact: dict[str, str] = field(default_factory=dict)
    by_bare: dict[str, list[str]] = field(default_factory=dict)
    by_norm: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class AnalyzerContext:
    root: Path
    tables: list[str] = field(default_factory=list)
    table_schemas: dict[str, set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._wl_key: tuple[str, ...] | None = None
        self._wl_exact_idx = _WhitelistIndex()
        self._wl_lower_idx = _WhitelistIndex()

    def _ensure_table_cache(self) -> None:
        key = tuple(self.tables)
        if self._wl_key == key:
            return
        exact_idx = _WhitelistIndex()
        lower_idx = _WhitelistIndex()
        for tbl in dict.fromkeys(self.tables):
            exact_idx.exact[tbl] = tbl
            lower_idx.exact.setdefault(tbl.lower(), tbl)
            bare = tbl.split(".")[-1]
            bare_low = bare.lower()
            exact_idx.by_bare.setdefault(bare, []).append(tbl)
            lower_idx.by_bare.setdefault(bare_low, []).append(tbl)
            exact_idx.by_norm.setdefault(bare.replace("_", ""), []).append(tbl)
            lower_idx.by_norm.setdefault(bare_low.replace("_", ""), []).append(tbl)
        self._wl_key = key
        self._wl_exact_idx = exact_idx
        self._wl_lower_idx = lower_idx

    def _match_whitelist_pass(
        self,
        raw_table: str,
        raw_bare: str,
        idx: _WhitelistIndex,
        *,
        strict_whitelist: bool,
        case_insensitive: bool = False,
    ) -> tuple[bool, str | None]:
        if raw_table in idx.exact:
            return True, idx.exact[raw_table]

        matches = idx.by_bare.get(raw_bare, [])
        if len(matches) == 1:
            return True, matches[0]
        if len(matches) > 1:
            raw_schema = raw_table.split(".", maxsplit=1)[0] if "." in raw_table else ""
            if raw_schema:
                for m in matches:
                    cand = m.lower() if case_insensitive else m
                    if cand.startswith(raw_schema + "."):
                        return True, m
                return False, None
            public_key = f"public.{raw_bare}"
            if public_key in idx.exact:
                return True, idx.exact[public_key]
            return True, None if strict_whitelist else raw_table

        norm_matches = idx.by_norm.get(raw_bare.replace("_", ""), [])
        if len(norm_matches) == 1:
            return True, norm_matches[0]
        return False, None

    def resolve_table(self, raw_table: str, *, strict_whitelist: bool = True) -> str | None:
        """Resolve a table name against the --tables whitelist when provided.

        Falls back to bare-name and underscore-normalized matching when unambiguous,
        preferring public.<bare> if multiple schemas share the same bare name.
        """
        if not self.tables:
            return raw_table
        self._ensure_table_cache()
        raw_bare = raw_table.rsplit(".", maxsplit=1)[-1]
        done, resolved = self._match_whitelist_pass(
            raw_table,
            raw_bare,
            self._wl_exact_idx,
            strict_whitelist=strict_whitelist,
        )
        if done:
            return resolved
        done, resolved = self._match_whitelist_pass(
            raw_table.lower(),
            raw_bare.lower(),
            self._wl_lower_idx,
            strict_whitelist=strict_whitelist,
            case_insensitive=True,
        )
        if done:
            return resolved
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


@dataclass(slots=True)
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
