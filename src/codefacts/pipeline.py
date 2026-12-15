"""Extraction pipeline orchestrating repo scanning, caching, and analyzers."""

from __future__ import annotations

from pathlib import Path

from codefacts.analyzer import (
    AnalyzerContext,
    CompleteFn,
    compute_analyzer_version,
    merge_into_report,
)
from codefacts.cache import load_previous_cache, partition_files, reuse_cached_facts
from codefacts.languages import register_builtin_analyzers
from codefacts.llm import load_prompt_blob, resolve_with_llm
from codefacts.registry import get_analyzers
from codefacts.scanner import collect_files, load_tables
from codefacts.schema import CodeFactsReport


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


def get_analyzer_version(prompt_blob: bytes | None = None) -> str:
    return compute_analyzer_version(rules_blob=_load_rules_blob(), prompt_blob=prompt_blob)


def extract_repo(
    root: Path,
    *,
    tables_path: Path | None = None,
    previous_path: Path | None = None,
    llm_complete: CompleteFn | None = None,
) -> CodeFactsReport:
    """Extract code facts from a repository, reusing cached facts when --previous is valid."""
    register_builtin_analyzers()
    files = collect_files(root)
    ctx = AnalyzerContext(
        root=root,
        tables=load_tables(tables_path),
        llm_complete=llm_complete,
    )
    analyzers = get_analyzers()
    active_suffixes: frozenset[str] = frozenset(
        suffix for analyzer in analyzers for suffix in analyzer.suffixes
    )
    active_files = [(rel, p, digest) for rel, p, digest in files if p.suffix in active_suffixes]

    prompt_blob = load_prompt_blob() if llm_complete is not None else None
    analyzer_version = get_analyzer_version(prompt_blob=prompt_blob)
    previous = load_previous_cache(previous_path, analyzer_version)
    changed_files, unchanged_files = partition_files(active_files, previous)

    report = CodeFactsReport(
        analyzer_version=analyzer_version,
        complete=True,
        files={rel: digest for rel, _, digest in active_files},
    )
    if previous is not None and unchanged_files:
        merge_into_report(report, reuse_cached_facts(previous, unchanged_files))

    for analyzer in analyzers:
        matched_all = [(rel, p, d) for rel, p, d in active_files if p.suffix in analyzer.suffixes]
        matched_changed = [
            (rel, p, d) for rel, p, d in changed_files if p.suffix in analyzer.suffixes
        ]
        analyzer.index_repo(matched_all, ctx)
        for rel, abs_path, _ in matched_changed:
            merge_into_report(report, analyzer.extract_file(rel, abs_path, ctx))

    if llm_complete is not None:
        changed_rel = {rel for rel, _, _ in changed_files}
        stats = resolve_with_llm(report, ctx, llm_complete, changed_files=changed_rel)
        if stats.budget_exceeded or stats.errors > 0:
            report.complete = False

    return report
