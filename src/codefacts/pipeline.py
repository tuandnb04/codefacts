"""Extraction pipeline orchestrating repo scanning, caching, and analyzers."""

from __future__ import annotations

from pathlib import Path

from codefacts.analyzer import (
    AnalyzerContext,
    CompleteFn,
    LanguageAnalyzer,
    compute_analyzer_version,
    merge_into_report,
)
from codefacts.cache import FileEntry, load_previous_cache, partition_files, reuse_cached_facts
from codefacts.languages import register_builtin_analyzers
from codefacts.llm import load_prompt_blob, resolve_with_llm
from codefacts.registry import get_analyzers
from codefacts.scanner import collect_files, load_tables
from codefacts.schema import CodeFactsReport


def extract_repo(
    root: Path,
    *,
    tables_path: Path | None = None,
    previous_path: Path | None = None,
    llm_complete: CompleteFn | None = None,
) -> CodeFactsReport:
    """Extract code facts from a repository, reusing cached facts when --previous is valid."""
    register_builtin_analyzers()
    tables = load_tables(tables_path)
    ctx = AnalyzerContext(root=root, tables=tables, llm_complete=llm_complete)
    analyzers = get_analyzers()
    files = _active_files(collect_files(root), analyzers)

    prompt_blob = load_prompt_blob() if llm_complete is not None else None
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

    _run_analyzers(analyzers, files, changed_files, ctx, report)
    if llm_complete is not None:
        _run_llm(report, ctx, llm_complete, changed_files)

    return report


def get_analyzer_version(
    prompt_blob: bytes | None = None, tables_blob: bytes | None = None
) -> str:
    """Compute the deterministic analyzer_version string from rules, prompt, and tables."""
    return compute_analyzer_version(
        rules_blob=_load_rules_blob(), prompt_blob=prompt_blob, tables_blob=tables_blob
    )


def _active_files(files: list[FileEntry], analyzers: list[LanguageAnalyzer]) -> list[FileEntry]:
    active_suffixes: frozenset[str] = frozenset(
        suffix for analyzer in analyzers for suffix in analyzer.suffixes
    )
    return [(rel, p, digest) for rel, p, digest in files if p.suffix.lower() in active_suffixes]


def _run_analyzers(
    analyzers: list[LanguageAnalyzer],
    files: list[FileEntry],
    changed_files: list[FileEntry],
    ctx: AnalyzerContext,
    report: CodeFactsReport,
) -> None:
    for analyzer in analyzers:
        matched_all = [
            (rel, p, d) for rel, p, d in files if p.suffix.lower() in analyzer.suffixes
        ]
        matched_changed = [
            (rel, p, d) for rel, p, d in changed_files if p.suffix.lower() in analyzer.suffixes
        ]
        analyzer.index_repo(matched_all, ctx)
        for rel, abs_path, _ in matched_changed:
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
        if py_file.name == "scorer.py" or (
            py_file.parent.name == "llm" and py_file.name == "prompts.py"
        ):
            continue
        rel = py_file.relative_to(pkg_dir).as_posix().encode("utf-8")
        content = py_file.read_bytes().replace(b"\r\n", b"\n")
        parts.append(rel + b"\0" + content + b"\0")
    return b"".join(parts) if parts else b"m1-init"
