"""Incremental cache helpers for --previous.

Three-step flow:
1. load_previous_cache(): read the old facts.json and check if it is still valid.
2. partition_files(): split current repo files into changed vs unchanged by sha256.
3. reuse_cached_facts(): copy old facts for unchanged files into a FileFacts bundle.
"""

from __future__ import annotations

import json
from pathlib import Path

from codefacts.analyzer import FileFacts
from codefacts.schema import CodeFactsReport

# Matches scanner.collect_files() entries: (rel_posix_path, abs_path, "sha256:<hex>").
FileEntry = tuple[str, Path, str]


def load_previous_cache(
    previous_path: Path | None,
    expected_version: str,
) -> CodeFactsReport | None:
    """Load previous facts.json; return None if missing, corrupt, incomplete, or stale."""
    if previous_path is None or not previous_path.is_file():
        return None
    try:
        raw = json.loads(previous_path.read_text(encoding="utf-8"))
        report = CodeFactsReport.from_dict(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if not report.complete or report.analyzer_version != expected_version:
        return None
    return report


def partition_files(
    files: list[FileEntry],
    previous: CodeFactsReport | None,
) -> tuple[list[FileEntry], set[str]]:
    """Split current files into (changed_or_new, unchanged_rel_paths) using sha256."""
    # TODO: track cross-file deps so editing a model/wrapper invalidates unchanged callers
    if previous is None:
        return list(files), set()
    changed: list[FileEntry] = []
    unchanged: set[str] = set()
    # Iterating over current `files` naturally drops deleted files from both outputs.
    for rel, abs_path, digest in files:
        if previous.files.get(rel) == digest:
            unchanged.add(rel)
        else:
            changed.append((rel, abs_path, digest))
    return changed, unchanged


def reuse_cached_facts(
    previous: CodeFactsReport,
    unchanged_files: set[str],
) -> FileFacts:
    """Extract facts belonging to unchanged_files from a previous report."""
    if not unchanged_files:
        return FileFacts()
    return FileFacts(
        db_accesses=[x for x in previous.db_accesses if x.file in unchanged_files],
        log_writes=[x for x in previous.log_writes if x.file in unchanged_files],
        log_formats=[x for x in previous.log_formats if x.file in unchanged_files],
        config_reads=[x for x in previous.config_reads if x.file in unchanged_files],
        outbound_calls=[x for x in previous.outbound_calls if x.file in unchanged_files],
        unresolved=[x for x in previous.unresolved if x.file in unchanged_files],
    )
