"""CLI entrypoint for codefacts (extract, version, score)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from codefacts.analyzer import compute_analyzer_version
from codefacts.scanner import collect_files
from codefacts.schema import CodeFactsReport


def score_reports(
) -> dict[str, dict[str, float | int]]:
    # TODO(M1): Tự implement logic đối chiếu facts vs truth theo mục 6.2
    raise NotImplementedError("TODO(M1): implement score_reports")


def build_parser() -> argparse.ArgumentParser:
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "version":
        print(compute_analyzer_version())
        return 0

    if args.command == "extract":
        files = collect_files(args.dir)
        # TODO(M1): Khởi tạo AnalyzerContext(args.dir, load_tables(args.tables))
        # TODO(M1): Chạy Pass 1 (index_repo) và Pass 2 (extract_file) cho từng file,
        #           sau đó gọi merge_into_report(report, facts).
        # TODO(M1): Truyền hash bộ luật thật vào compute_analyzer_version(rules_blob=...)
        report = CodeFactsReport(
            analyzer_version=compute_analyzer_version(),
            complete=True,
            files={rel: digest for rel, _, digest in files},
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.to_json(), encoding="utf-8", newline="\n")
        return 0

    if args.command == "score":
        facts_data = json.loads(args.facts.read_text(encoding="utf-8"))
        truth_data = json.loads(args.truth.read_text(encoding="utf-8"))
        scores = score_reports()
        for kind, s in scores.items():
            print(
                f"{kind:16s} | TP={int(s['tp']):3d} pred={int(s['pred']):3d} "
                f"gold={int(s['gold']):3d} | P={s['precision']:.1%} R={s['recall']:.1%}"
            )
        return 0

    return 1
