"""CLI entrypoint for codefacts (extract, version, score)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import codefacts.languages  # noqa: F401  # registers built-in language analyzers
from codefacts.analyzer import (
    AnalyzerContext,
    compute_analyzer_version,
    merge_into_report,
)
from codefacts.registry import get_analyzers
from codefacts.scanner import collect_files, load_tables
from codefacts.schema import CodeFactsReport
from codefacts.scorer import _match_fact, score_reports

__all__ = ["_match_fact", "build_parser", "main", "score_reports"]


def build_parser() -> argparse.ArgumentParser:
    """Configure CLI subcommands: extract, version, and score."""
    parser = argparse.ArgumentParser(prog="codefacts", description="Static code-facts extractor")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract code facts from a directory")
    p_ext.add_argument("dir", type=Path, help="Source directory to analyze")
    p_ext.add_argument("--out", type=Path, required=True, help="Output JSON path")
    p_ext.add_argument("--tables", type=Path, default=None, help="Optional schema.table list")
    p_ext.add_argument("--previous", type=Path, default=None, help="Previous facts.json for cache")
    p_ext.add_argument("--llm", action="store_true", help="Enable LLM resolution step")

    sub.add_parser("version", help="Print analyzer_version")

    p_score = sub.add_parser("score", help="Score facts.json against truth.json")
    p_score.add_argument("facts", type=Path, help="Generated facts.json")
    p_score.add_argument("--truth", type=Path, required=True, help="Ground-truth JSON")
    return parser


def _load_rules_blob() -> bytes:
    pkg_dir = Path(__file__).parent
    parts: list[bytes] = []
    for py_file in sorted(pkg_dir.rglob("*.py"), key=lambda p: p.relative_to(pkg_dir).as_posix()):
        if py_file.name == "scorer.py":
            continue
        rel = py_file.relative_to(pkg_dir).as_posix().encode("utf-8")
        content = py_file.read_bytes().replace(b"\r\n", b"\n")
        parts.append(rel + b"\0" + content + b"\0")
    return b"".join(parts) if parts else b"m1-init"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "version":
        print(compute_analyzer_version(rules_blob=_load_rules_blob()))
        return 0

    if args.command == "extract":
        if args.llm:
            print(
                "Error: --llm mode is scheduled for M2 and not available in M1 deterministic mode.",
                file=sys.stderr,
            )
            return 2
        if args.previous is not None:
            print(
                "Error: --previous incremental caching is scheduled for M2 "
                "and not available in M1.",
                file=sys.stderr,
            )
            return 2
        files = collect_files(args.dir)
        ctx = AnalyzerContext(root=args.dir, tables=load_tables(args.tables))
        analyzers = get_analyzers()
        active_suffixes = frozenset().union(*(a.suffixes for a in analyzers))
        report = CodeFactsReport(
            analyzer_version=compute_analyzer_version(rules_blob=_load_rules_blob()),
            complete=True,
            files={rel: digest for rel, p, digest in files if p.suffix in active_suffixes},
        )
        for analyzer in analyzers:
            matched = [f for f in files if f[1].suffix in analyzer.suffixes]
            analyzer.index_repo(matched, ctx)
            for rel, abs_path, _ in matched:
                facts = analyzer.extract_file(rel, abs_path, ctx)
                merge_into_report(report, facts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.to_json(), encoding="utf-8", newline="\n")
        return 0

    if args.command == "score":
        facts_data = json.loads(args.facts.read_text(encoding="utf-8"))
        truth_data = json.loads(args.truth.read_text(encoding="utf-8"))
        scores = score_reports(facts_data, truth_data)
        for kind in (
            "db_accesses",
            "config_reads",
            "outbound_calls",
            "outbound_target",
            "log_writes",
            "log_formats",
            "filter_columns",
        ):
            s = scores[kind]
            print(
                f"{kind:16s} | TP={int(s['tp']):4d} pred={int(s['pred']):4d} "
                f"gold={int(s['gold']):4d} | P={s['precision']:.1%} R={s['recall']:.1%}"
            )
        tc = scores["table_coverage"]
        print(
            f"{'table_coverage':16s} | covered={int(tc['covered']):3d}/{int(tc['gold_tables']):3d} "
            f"overlap={int(tc['overlap']):3d} | cov={tc['coverage']:.1%}"
        )
        sm = scores["silent_miss"]
        print(
            f"{'silent_miss':16s} | missed={int(sm['missed']):4d}/{int(sm['gold']):4d} "
            f"| rate={sm['rate']:.1%}"
        )
        return 0

    return 1
