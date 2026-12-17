"""Extraction pipeline orchestrating repo scanning, caching, and analyzers."""

from collections.abc import Callable
from pathlib import Path

from codefacts.analyzer import (
    AnalyzerContext,
    CompleteFn,
    FileEntry,
    LanguageAnalyzer,
    compute_analyzer_version,
    merge_into_report,
)
from codefacts.cache import load_previous_cache, partition_files, reuse_cached_facts
from codefacts.languages import register_builtin_analyzers
from codefacts.llm import resolve_with_llm
from codefacts.registry import get_analyzers
from codefacts.scanner import collect_files, load_tables
from codefacts.schema import CodeFactsReport


def extract_repo(
    root: Path,
    *,
    tables_path: Path | None = None,
    previous_path: Path | None = None,
    llm_complete: CompleteFn | None = None,
    on_extract_file: Callable[[str], None] | None = None,
) -> CodeFactsReport:
    """Extract code facts from a repository, reusing cached facts when --previous is valid."""
    register_builtin_analyzers()
    tables = load_tables(tables_path)
    ctx = AnalyzerContext(root=root, tables=tables)
    analyzers = get_analyzers()
    active_suffixes: frozenset[str] = frozenset(s for a in analyzers for s in a.suffixes)
    files = collect_files(root, exts=active_suffixes)

    prompt_blob = _load_llm_blob() if llm_complete is not None else None
    tables_blob = "\n".join(sorted(set(tables))).encode("utf-8") if tables else None
    analyzer_version = get_analyzer_version(prompt_blob=prompt_blob, tables_blob=tables_blob)
    previous = load_previous_cache(previous_path, analyzer_version)
    changed_files, unchanged_files = partition_files(files, previous)

    report = CodeFactsReport(
        analyzer_version=analyzer_version,
        complete=True,
        files={rel: digest for rel, _, digest in files},
    )
    if previous is not None and unchanged_files:
        merge_into_report(report, reuse_cached_facts(previous, unchanged_files))

    _run_analyzers(
        analyzers,
        files,
        changed_files,
        ctx,
        report,
        needs_schemas=llm_complete is not None and bool(changed_files),
        on_extract_file=on_extract_file,
    )
    if llm_complete is not None:
        _run_llm(report, ctx, llm_complete, changed_files)

    return report


def get_analyzer_version(prompt_blob: bytes | None = None, tables_blob: bytes | None = None) -> str:
    """Compute the deterministic analyzer_version string from rules, prompt, and tables."""
    return compute_analyzer_version(
        rules_blob=_load_rules_blob(), prompt_blob=prompt_blob, tables_blob=tables_blob
    )


def _run_analyzers(
    analyzers: list[LanguageAnalyzer],
    files: list[FileEntry],
    changed_files: list[FileEntry],
    ctx: AnalyzerContext,
    report: CodeFactsReport,
    *,
    needs_schemas: bool = False,
    on_extract_file: Callable[[str], None] | None = None,
) -> None:
    for analyzer in analyzers:
        matched_all = [(rel, p, d) for rel, p, d in files if p.suffix.lower() in analyzer.suffixes]
        if not matched_all:
            continue
        matched_changed = [
            (rel, p, d) for rel, p, d in changed_files if p.suffix.lower() in analyzer.suffixes
        ]
        if not matched_changed and not needs_schemas:
            continue
        analyzer.index_repo(matched_all, ctx)
        for rel, abs_path, _ in matched_changed:
            if on_extract_file is not None:
                on_extract_file(rel)
            merge_into_report(report, analyzer.extract_file(rel, abs_path, ctx))


def _run_llm(
    report: CodeFactsReport,
    ctx: AnalyzerContext,
    llm_complete: CompleteFn,
    changed_files: list[FileEntry],
) -> None:
    changed_rel = {rel for rel, _, _ in changed_files}
    stats = resolve_with_llm(report, ctx, llm_complete, changed_files=changed_rel)
    if stats.budget_exceeded or stats.errors > 0:
        report.complete = False


def _load_rules_blob() -> bytes:
    pkg_dir = Path(__file__).parent
    parts: list[bytes] = []
    for py_file in sorted(pkg_dir.rglob("*.py"), key=lambda p: p.relative_to(pkg_dir).as_posix()):
        rel_parts = py_file.relative_to(pkg_dir).parts
        # Exclude non-extraction and LLM-only files so they do not invalidate deterministic caches.
        if py_file.name in ("scorer.py", "cli.py", "cache.py") or "llm" in rel_parts:
            continue
        rel = py_file.relative_to(pkg_dir).as_posix().encode("utf-8")
        content = py_file.read_bytes().replace(b"\r\n", b"\n")
        parts.append(rel + b"\0" + content + b"\0")
    return b"".join(parts) if parts else b"empty"


def _load_llm_blob() -> bytes:
    llm_dir = Path(__file__).parent / "llm"
    parts: list[bytes] = []
    for py_file in sorted(llm_dir.rglob("*.py"), key=lambda p: p.relative_to(llm_dir).as_posix()):
        rel = py_file.relative_to(llm_dir).as_posix().encode("utf-8")
        content = py_file.read_bytes().replace(b"\r\n", b"\n")
        parts.append(rel + b"\0" + content + b"\0")
    return b"".join(parts) if parts else b"empty"
