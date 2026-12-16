"""CLI entrypoint for codefacts (extract, version, score)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from codefacts.analyzer import CompleteFn
from codefacts.llm import load_complete_fn_hook
from codefacts.pipeline import extract_repo, get_analyzer_version
from codefacts.scorer import score_reports

__all__ = ["build_parser", "main", "score_reports"]

_SCORE_KINDS = (
    "db_accesses",
    "config_reads",
    "outbound_calls",
    "outbound_target",
    "log_writes",
    "log_formats",
    "filter_columns",
)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected subcommand."""
    args = build_parser().parse_args(argv)
    if args.command == "version":
        return _cmd_version()
    if args.command == "extract":
        return _cmd_extract(args)
    if args.command == "score":
        return _cmd_score(args)
    return 1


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


def _cmd_version() -> int:
    print(get_analyzer_version())
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    if not args.dir.is_dir():
        print(f"Error: directory not found: {args.dir}", file=sys.stderr)
        return 2
    if args.tables is not None and not args.tables.is_file():
        print(f"Error: tables file not found: {args.tables}", file=sys.stderr)
        return 2

    llm_complete: CompleteFn | None = None
    if args.llm:
        llm_complete = _load_llm_hook()
        if llm_complete is None:
            return 2

    try:
        report = extract_repo(
            args.dir,
            tables_path=args.tables,
            previous_path=args.previous,
            llm_complete=llm_complete,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.to_json(), encoding="utf-8", newline="\n")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


def _load_llm_hook() -> CompleteFn | None:
    try:
        llm_complete = load_complete_fn_hook()
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        print(f"Error: failed to load CODEFACTS_LLM_HOOK: {exc}", file=sys.stderr)
        return None
    if llm_complete is None:
        print(
            "Error: --llm requires CODEFACTS_LLM_HOOK=module:callable.",
            file=sys.stderr,
        )
        return None
    return llm_complete


def _cmd_score(args: argparse.Namespace) -> int:
    try:
        facts_data = json.loads(args.facts.read_text(encoding="utf-8"))
        truth_data = json.loads(args.truth.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"Error: failed to read score inputs: {exc}", file=sys.stderr)
        return 2
    if not isinstance(facts_data, dict) or not isinstance(truth_data, dict):
        print("Error: facts and truth files must contain JSON objects.", file=sys.stderr)
        return 2
    scores = score_reports(facts_data, truth_data)
    for kind in _SCORE_KINDS:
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
