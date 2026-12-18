"""Scoring utilities for comparing extracted facts against ground-truth JSON."""

import re
from typing import Any

from codefacts.schema import CodeFactsReport

_PLACEHOLDER_RE = re.compile(r"\{[^}]+}")

_KIND_TO_UNRESOLVED = {
    "db_accesses": "db_access",
    "config_reads": "config_read",
    "outbound_calls": "outbound_call",
    "log_writes": "log_write",
}

_FACT_SPECS = (
    ("db_accesses", "db_accesses"),
    ("config_reads", "config_reads"),
    ("outbound_calls", "outbound_calls"),
    ("outbound_target", "outbound_calls"),
    ("log_writes", "log_writes"),
    ("log_formats", "log_formats"),
)

_SILENT_MISS_KINDS = ("db_accesses", "config_reads", "outbound_calls", "log_writes")


def score_reports(
    facts_data: dict[str, Any], truth_data: dict[str, Any]
) -> dict[str, dict[str, float | int]]:
    """Score extracted facts against ground-truth JSON across precision, recall, and coverage."""
    results, matched, matched_db_pairs = _score_fact_kinds(facts_data, truth_data)
    results["table_coverage"] = _score_table_coverage(facts_data, truth_data, matched)
    results["filter_columns"] = _score_filter_columns(facts_data, truth_data, matched_db_pairs)
    results["silent_miss"] = _score_silent_miss(
        truth_data, facts_data.get("unresolved", []), matched
    )
    return results


def score_stability(
    report1: CodeFactsReport | dict[str, Any],
    report2: CodeFactsReport | dict[str, Any],
) -> float:
    """Compute Jaccard similarity of (table, column) pairs between two reports."""
    d1 = report1.to_dict() if isinstance(report1, CodeFactsReport) else report1
    d2 = report2.to_dict() if isinstance(report2, CodeFactsReport) else report2
    s1 = _extract_table_columns(d1)
    s2 = _extract_table_columns(d2)
    if not s1 and not s2:
        return 1.0
    return len(s1 & s2) / len(s1 | s2)


def _score_fact_kinds(
    facts_data: dict[str, Any], truth_data: dict[str, Any]
) -> tuple[
    dict[str, dict[str, float | int]],
    dict[str, set[int]],
    list[tuple[dict[str, Any], dict[str, Any]]],
]:
    results: dict[str, dict[str, float | int]] = {}
    matched_golds_by_kind: dict[str, set[int]] = {}
    matched_db_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for out_key, data_key in _FACT_SPECS:
        preds: list[dict[str, Any]] = facts_data.get(data_key, [])
        golds: list[dict[str, Any]] = truth_data.get(data_key, [])
        # Build all valid (pred, gold) pairs and match globally by best score/closest line
        # so greedy matching is independent of input array ordering.
        matched_p: set[int] = set()
        matched_g: set[int] = set()
        candidates: list[tuple[tuple[int, int, int, int], int, int]] = []
        for p_idx, p in enumerate(preds):
            p_line = int(p.get("line", 0))
            pred_cols = set(p.get("filter_columns", [])) if out_key == "db_accesses" else set()
            for g_idx, g in enumerate(golds):
                if not _match_fact(out_key, p, g):
                    continue
                line_dist = abs(p_line - int(g.get("line", 0)))
                overlap = (
                    len(pred_cols & set(g.get("filter_columns", [])))
                    if out_key == "db_accesses"
                    else 0
                )
                candidates.append(((-overlap, line_dist, p_idx, g_idx), p_idx, g_idx))
        candidates.sort(key=lambda item: item[0])
        tp = 0
        for _, p_idx, g_idx in candidates:
            if p_idx in matched_p or g_idx in matched_g:
                continue
            matched_p.add(p_idx)
            matched_g.add(g_idx)
            if out_key == "db_accesses":
                matched_db_pairs.append((preds[p_idx], golds[g_idx]))
            tp += 1
        matched_golds_by_kind[out_key] = matched_g
        prec = tp / len(preds) if preds else (1.0 if not golds else 0.0)
        rec = tp / len(golds) if golds else 1.0
        results[out_key] = {
            "tp": tp,
            "pred": len(preds),
            "gold": len(golds),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }
    return results, matched_golds_by_kind, matched_db_pairs


def _score_table_coverage(
    facts_data: dict[str, Any],
    truth_data: dict[str, Any],
    matched_golds_by_kind: dict[str, set[int]],
) -> dict[str, float | int]:
    gold_tables = {
        str(x.get("table", "")) for x in truth_data.get("db_accesses", []) if x.get("table")
    }
    pred_tables = {
        str(x.get("table", "")) for x in facts_data.get("db_accesses", []) if x.get("table")
    }
    covered_tables = {
        str(truth_data["db_accesses"][idx].get("table", ""))
        for idx in matched_golds_by_kind.get("db_accesses", set())
    }
    return {
        "covered": len(covered_tables),
        "overlap": len(gold_tables & pred_tables),
        "pred_tables": len(pred_tables),
        "gold_tables": len(gold_tables),
        "coverage": round(len(covered_tables) / len(gold_tables), 4) if gold_tables else 1.0,
    }


def _score_filter_columns(
    facts_data: dict[str, Any],
    truth_data: dict[str, Any],
    matched_db_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, float | int]:
    db_preds: list[dict[str, Any]] = facts_data.get("db_accesses", [])
    db_golds: list[dict[str, Any]] = truth_data.get("db_accesses", [])
    filter_pred = sum(len(set(p.get("filter_columns", []))) for p in db_preds)
    filter_gold = sum(len(set(g.get("filter_columns", []))) for g in db_golds)
    filter_tp = sum(
        len(set(p.get("filter_columns", [])) & set(g.get("filter_columns", [])))
        for p, g in matched_db_pairs
    )
    return {
        "tp": filter_tp,
        "pred": filter_pred,
        "gold": filter_gold,
        "precision": (
            round(filter_tp / filter_pred, 4)
            if filter_pred
            else (1.0 if not filter_gold else 0.0)
        ),
        "recall": round(filter_tp / filter_gold, 4) if filter_gold else 1.0,
    }


def _score_silent_miss(
    truth_data: dict[str, Any],
    unresolved: list[dict[str, Any]],
    matched_golds_by_kind: dict[str, set[int]],
) -> dict[str, float | int]:
    total_gold = 0
    total_silent = 0
    for kind in _SILENT_MISS_KINDS:
        golds = truth_data.get(kind, [])
        matched = matched_golds_by_kind.get(kind, set())
        total_gold += len(golds)
        for idx, g in enumerate(golds):
            if idx not in matched and not _has_unresolved(kind, g, unresolved):
                total_silent += 1
    return {
        "missed": total_silent,
        "gold": total_gold,
        "rate": round(total_silent / total_gold, 4) if total_gold else 0.0,
    }


def _match_fact(kind: str, pred: dict[str, Any], gold: dict[str, Any]) -> bool:
    if pred.get("file") != gold.get("file"):
        return False
    # Allow up to 2 lines of drift between extracted and labeled call sites.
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
        return pred.get("function") == gold.get("function") and pred.get("protocol") == gold.get(
            "protocol"
        )
    if kind == "outbound_target":
        if (
            pred.get("function") != gold.get("function")
            or pred.get("protocol") != gold.get("protocol")
            or pred.get("base") != gold.get("base")
        ):
            return False
        p_path = _norm_path(str(pred.get("path", "")))
        g_path = _norm_path(str(gold.get("path", "")))
        if p_path == g_path:
            return True
        return _norm_path_placeholders(p_path) == _norm_path_placeholders(g_path)
    if kind == "log_writes":
        p_fields = {f.get("name", "") for f in pred.get("fields", [])}
        g_fields = {f.get("name", "") for f in gold.get("fields", [])}
        return pred.get("function") == gold.get("function") and p_fields == g_fields
    if kind == "log_formats":
        return pred.get("format") == gold.get("format")
    return False


def _has_unresolved(kind: str, gold: dict[str, Any], unresolved: list[dict[str, Any]]) -> bool:
    gold_file = gold.get("file")
    gold_line = int(gold.get("line", 0))
    unresolved_kind = _KIND_TO_UNRESOLVED.get(kind)
    return any(
        u.get("file") == gold_file
        and abs(int(u.get("line", 0)) - gold_line) <= 2
        and (unresolved_kind is None or u.get("kind") == unresolved_kind)
        for u in unresolved
    )


def _norm_path(path: str) -> str:
    return path.split("?", 1)[0].rstrip("/")


def _norm_path_placeholders(path: str) -> str:
    return _PLACEHOLDER_RE.sub("{}", _norm_path(path))


def _extract_table_columns(report: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for db in report.get("db_accesses", []):
        if not isinstance(db, dict):
            continue
        table = str(db.get("table", ""))
        if not table:
            continue
        for col in db.get("filter_columns", []):
            if isinstance(col, str) and col:
                pairs.add((table, col))
        for col in db.get("join_columns", []):
            if isinstance(col, str) and col:
                pairs.add((table, col))
    for lw in report.get("log_writes", []):
        if not isinstance(lw, dict):
            continue
        for field in lw.get("fields", []):
            if not isinstance(field, dict):
                continue
            from_val = str(field.get("from", "") or field.get("from_", ""))
            if "." in from_val:
                tbl, col = from_val.rsplit(".", 1)
                if tbl and col:
                    pairs.add((tbl, col))
    return pairs
