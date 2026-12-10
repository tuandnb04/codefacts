"""CLI entrypoint for codefacts (extract, version, score)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from codefacts.analyzer import (
    AnalyzerContext,
    LanguageAnalyzer,
    compute_analyzer_version,
    merge_into_report,
)
from codefacts.python_analyzer import PythonAnalyzer
from codefacts.scanner import collect_files, load_tables
from codefacts.schema import CodeFactsReport


def _norm_path(path: str) -> str:
    return path.split("?", 1)[0].rstrip("/")


def _match_fact(kind: str, pred: dict[str, Any], gold: dict[str, Any]) -> bool:
    if pred.get("file") != gold.get("file"):
        return False
    if abs(int(pred.get("line", 0)) - int(gold.get("line", 0))) > 2:
        return False
    if kind == "db_accesses":
        return (
            pred.get("function") == gold.get("function")
            and pred.get("table") == gold.get("table")
            and pred.get("op") == gold.get("op")
        )
    if kind == "config_reads":
        return pred.get("variable") == gold.get("variable")
    if kind == "outbound_calls":
        return (
            pred.get("function") == gold.get("function")
            and pred.get("protocol") == gold.get("protocol")
        )
    if kind == "outbound_target":
        return (
            pred.get("function") == gold.get("function")
            and pred.get("protocol") == gold.get("protocol")
            and pred.get("base") == gold.get("base")
            and _norm_path(str(pred.get("path", ""))) == _norm_path(str(gold.get("path", "")))
        )
    if kind == "log_writes":
        p_fields = {f.get("name", "") for f in pred.get("fields", [])}
        g_fields = {f.get("name", "") for f in gold.get("fields", [])}
        return pred.get("function") == gold.get("function") and p_fields == g_fields
    return False


def score_reports(
    facts_data: dict[str, Any], truth_data: dict[str, Any]
) -> dict[str, dict[str, float | int]]:
    """Score extracted facts against ground-truth JSON per section 6.2."""
    results: dict[str, dict[str, float | int]] = {}
    specs = (
        ("db_accesses", "db_accesses"),
        ("config_reads", "config_reads"),
        ("outbound_calls", "outbound_calls"),
        ("outbound_target", "outbound_calls"),
        ("log_writes", "log_writes"),
    )
    for out_key, data_key in specs:
        preds: list[dict[str, Any]] = facts_data.get(data_key, [])
        golds: list[dict[str, Any]] = truth_data.get(data_key, [])
        matched_g: set[int] = set()
        tp = 0
        for p in preds:
            for idx, g in enumerate(golds):
                if idx not in matched_g and _match_fact(out_key, p, g):
                    matched_g.add(idx)
                    tp += 1
                    break
        prec = tp / len(preds) if preds else 0.0
        rec = tp / len(golds) if golds else 0.0
        results[out_key] = {
            "tp": tp,
            "pred": len(preds),
            "gold": len(golds),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }
    return results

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
    rules_path = Path(__file__).with_name("python_analyzer.py")
    return rules_path.read_bytes() if rules_path.exists() else b"m1-init"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "version":
        print(compute_analyzer_version(rules_blob=_load_rules_blob()))
        return 0

    if args.command == "extract":
        files = collect_files(args.dir)
        ctx = AnalyzerContext(root=args.dir, tables=load_tables(args.tables))
        analyzers: list[LanguageAnalyzer] = [PythonAnalyzer()]
        report = CodeFactsReport(
            analyzer_version=compute_analyzer_version(rules_blob=_load_rules_blob()),
            complete=True,
            files={rel: digest for rel, _, digest in files},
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
        for kind, s in scores.items():
            print(
                f"{kind:16s} | TP={int(s['tp']):3d} pred={int(s['pred']):3d} "
                f"gold={int(s['gold']):3d} | P={s['precision']:.1%} R={s['recall']:.1%}"
            )
        return 0

    return 1
