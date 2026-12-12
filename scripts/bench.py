"""Benchmark codefacts across M1 repositories and print Section 6.3 acceptance table."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from codefacts.cli import main as codefacts_main
from codefacts.scorer import score_reports

ROOT = Path(__file__).resolve().parents[1]
TRUTH_DIR = ROOT / "truth"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.demo_microservices import PYTHON_EXPECTED_EDGES, build_service_graph  # noqa: E402


def _filter_report(data: dict[str, Any], pred: Any) -> dict[str, Any]:
    out = dict(data)
    for k in (
        "db_accesses",
        "config_reads",
        "outbound_calls",
        "log_writes",
        "log_formats",
        "unresolved",
    ):
        out[k] = [x for x in data.get(k, []) if pred(k, x)]
    return out


def _run_extract_twice(repo_dir: Path, out1: Path, out2: Path) -> tuple[float, bool]:
    t0 = time.perf_counter()
    rc1 = codefacts_main(["extract", str(repo_dir), "--out", str(out1)])
    elapsed = time.perf_counter() - t0
    rc2 = codefacts_main(["extract", str(repo_dir), "--out", str(out2)])
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"codefacts extract failed on {repo_dir}")
    h1 = hashlib.sha256(out1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(out2.read_bytes()).hexdigest()
    return elapsed, h1 == h2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark codefacts on M1 repositories")
    parser.add_argument("--repos-dir", type=Path, default=ROOT.parent / "demorepos")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = args.out_dir or Path(tmp)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. saleor
        sa_dir = args.repos_dir / "saleor"
        sa_t, sa_det = _run_extract_twice(
            sa_dir, out_dir / "saleor.1.json", out_dir / "saleor.2.json"
        )
        sa_facts = json.loads((out_dir / "saleor.1.json").read_text(encoding="utf-8"))
        sa_truth = json.loads((TRUTH_DIR / "saleor.json").read_text(encoding="utf-8"))
        sa_full = score_reports(sa_facts, sa_truth)
        sa_fact_dirs = ("saleor/payment/", "saleor/order/", "saleor/checkout/", "saleor/webhook/")
        sa_out_dirs = ("saleor/webhook/transport/", "saleor/payment/gateways/")

        def _sa_scope(k: str, x: dict[str, Any]) -> bool:
            f = str(x.get("file", ""))
            if k == "config_reads":
                return f == "saleor/settings.py"
            if k == "outbound_calls":
                return f.startswith(sa_out_dirs)
            if k in ("log_writes", "db_accesses"):
                return f.startswith(sa_fact_dirs)
            return True

        sa_scoped = score_reports(
            _filter_report(sa_facts, _sa_scope), _filter_report(sa_truth, _sa_scope)
        )

        # 2. dispatch
        dp_dir = args.repos_dir / "dispatch"
        dp_t, dp_det = _run_extract_twice(
            dp_dir, out_dir / "dispatch.1.json", out_dir / "dispatch.2.json"
        )
        dp_facts = json.loads((out_dir / "dispatch.1.json").read_text(encoding="utf-8"))
        dp_truth = json.loads((TRUTH_DIR / "dispatch.json").read_text(encoding="utf-8"))
        dp_scoped = score_reports(
            _filter_report(
                dp_facts,
                lambda k, x: (
                    True
                    if k != "outbound_calls"
                    else str(x.get("file", "")).startswith("src/dispatch/plugins/")
                ),
            ),
            _filter_report(
                dp_truth,
                lambda k, x: (
                    True
                    if k != "outbound_calls"
                    else str(x.get("file", "")).startswith("src/dispatch/plugins/")
                ),
            ),
        )

        # 3. microservices-demo (Python services)
        ms_dir = args.repos_dir / "microservices-demo"
        ms_t, ms_det = _run_extract_twice(ms_dir, out_dir / "ms.1.json", out_dir / "ms.2.json")
        ms_facts = json.loads((out_dir / "ms.1.json").read_text(encoding="utf-8"))
        ms_truth = json.loads((TRUTH_DIR / "microservices-demo.json").read_text(encoding="utf-8"))
        py_dirs = (
            "src/emailservice/",
            "src/recommendationservice/",
            "src/shoppingassistantservice/",
            "src/loadgenerator/",
        )
        ms_py = score_reports(
            _filter_report(ms_facts, lambda _k, x: str(x.get("file", "")).startswith(py_dirs)),
            _filter_report(ms_truth, lambda _k, x: str(x.get("file", "")).startswith(py_dirs)),
        )
        ms_edges = build_service_graph(
            ms_facts, ms_dir / "kubernetes-manifests", languages="python"
        )
        ms_edge_ok = PYTHON_EXPECTED_EDGES.issubset(ms_edges)

        print("\n=== M1 Benchmark Summary ===")
        print(f"saleor   : time={sa_t:.2f}s (<600s) | deterministic={sa_det}")
        print(f"  table_coverage (full) : {sa_full['table_coverage']['coverage']:.1%} (>=85%)")
        sa_db = sa_scoped["db_accesses"]
        print(f"  db_accesses (scoped)  : P={sa_db['precision']:.1%} R={sa_db['recall']:.1%}")
        print(f"  filter_columns        : P={sa_scoped['filter_columns']['precision']:.1%} (>=95%)")
        sa_cfg = sa_scoped["config_reads"]
        print(
            f"  config_reads          : R={sa_cfg['recall']:.1%} "
            f"P={sa_cfg['precision']:.1%} (>=90%/95%)"
        )
        sa_out = sa_scoped["outbound_calls"]
        sa_tgt = sa_scoped["outbound_target"]
        print(
            f"  outbound_calls        : R={sa_out['recall']:.1%} "
            f"target={sa_tgt['recall']:.1%} P={sa_out['precision']:.1%} (>=85%/60%/90%)"
        )
        sa_lw = sa_scoped["log_writes"]
        sa_lf = sa_scoped["log_formats"]
        print(
            f"  log_writes / formats  : P={sa_lw['precision']:.1%} R={sa_lw['recall']:.1%} | "
            f"fmt P={sa_lf['precision']:.1%} R={sa_lf['recall']:.1%}"
        )
        print(f"  silent_miss (full)    : {sa_full['silent_miss']['rate']:.1%} (<=5%)")

        print(f"\ndispatch : time={dp_t:.2f}s | deterministic={dp_det}")
        dp_db = dp_scoped["db_accesses"]
        print(f"  db_accesses           : P={dp_db['precision']:.1%} R={dp_db['recall']:.1%}")
        print(f"  filter_columns        : P={dp_scoped['filter_columns']['precision']:.1%} (>=95%)")
        dp_cfg = dp_scoped["config_reads"]
        print(
            f"  config_reads          : R={dp_cfg['recall']:.1%} "
            f"P={dp_cfg['precision']:.1%} (>=90%/95%)"
        )
        dp_out = dp_scoped["outbound_calls"]
        dp_tgt = dp_scoped["outbound_target"]
        print(
            f"  outbound_calls (plug) : R={dp_out['recall']:.1%} "
            f"target={dp_tgt['recall']:.1%} P={dp_out['precision']:.1%} (>=85%/60%/90%)"
        )
        dp_lw = dp_scoped["log_writes"]
        dp_lf = dp_scoped["log_formats"]
        print(
            f"  log_writes / formats  : P={dp_lw['precision']:.1%} R={dp_lw['recall']:.1%} | "
            f"fmt P={dp_lf['precision']:.1%} R={dp_lf['recall']:.1%}"
        )
        print(f"  silent_miss           : {dp_scoped['silent_miss']['rate']:.1%} (<=5%)")

        print(f"\nmicroservices-demo (Python): time={ms_t:.2f}s | deterministic={ms_det}")
        ms_cfg = ms_py["config_reads"]
        print(f"  config_reads          : R={ms_cfg['recall']:.1%} P={ms_cfg['precision']:.1%}")
        ms_out = ms_py["outbound_calls"]
        ms_tgt = ms_py["outbound_target"]
        ms_lf = ms_py["log_formats"]
        print(
            f"  outbound_calls        : R={ms_out['recall']:.1%} "
            f"target={ms_tgt['recall']:.1%} P={ms_out['precision']:.1%}"
        )
        print(f"  log_formats           : P={ms_lf['precision']:.1%} R={ms_lf['recall']:.1%}")
        print(f"  silent_miss           : {ms_py['silent_miss']['rate']:.1%} (<=5%)")
        print(
            f"  service graph edges   : "
            f"{len(ms_edges & PYTHON_EXPECTED_EDGES)}/{len(PYTHON_EXPECTED_EDGES)} "
            f"(100%={ms_edge_ok})"
        )

        agg_out_tp = int(sa_out["tp"]) + int(dp_out["tp"]) + int(ms_out["tp"])
        agg_out_pred = int(sa_out["pred"]) + int(dp_out["pred"]) + int(ms_out["pred"])
        agg_out_prec = agg_out_tp / agg_out_pred if agg_out_pred else 0.0

        checks: list[tuple[str, bool]] = [
            ("saleor.deterministic", sa_det),
            ("saleor.time<=600s", sa_t <= 600.0),
            ("saleor.table_coverage>=85%", float(sa_full["table_coverage"]["coverage"]) >= 0.85),
            (
                "saleor.filter_columns_P>=95%",
                float(sa_scoped["filter_columns"]["precision"]) >= 0.95,
            ),
            ("saleor.config_reads_R>=90%", float(sa_cfg["recall"]) >= 0.90),
            ("saleor.config_reads_P>=95%", float(sa_cfg["precision"]) >= 0.95),
            ("saleor.outbound_R>=85%", float(sa_out["recall"]) >= 0.85),
            ("saleor.outbound_target>=60%", float(sa_tgt["recall"]) >= 0.60),
            ("saleor.outbound_P>=90%", float(sa_out["precision"]) >= 0.90),
            ("saleor.silent_miss<=5%", float(sa_full["silent_miss"]["rate"]) <= 0.05),
            ("dispatch.deterministic", dp_det),
            (
                "dispatch.filter_columns_P>=95%",
                float(dp_scoped["filter_columns"]["precision"]) >= 0.95,
            ),
            ("dispatch.config_reads_R>=90%", float(dp_cfg["recall"]) >= 0.90),
            ("dispatch.config_reads_P>=95%", float(dp_cfg["precision"]) >= 0.95),
            ("dispatch.outbound_R>=85%", float(dp_out["recall"]) >= 0.85),
            ("dispatch.outbound_target>=60%", float(dp_tgt["recall"]) >= 0.60),
            ("dispatch.outbound_P>=90%", float(dp_out["precision"]) >= 0.90),
            ("dispatch.silent_miss<=5%", float(dp_scoped["silent_miss"]["rate"]) <= 0.05),
            ("ms.deterministic", ms_det),
            ("ms.config_reads_R>=90%", float(ms_cfg["recall"]) >= 0.90),
            ("ms.config_reads_P>=95%", float(ms_cfg["precision"]) >= 0.95),
            ("ms.outbound_R>=85%", float(ms_out["recall"]) >= 0.85),
            ("ms.silent_miss<=5%", float(ms_py["silent_miss"]["rate"]) <= 0.05),
            ("ms.service_graph_100%", ms_edge_ok),
            ("aggregate.outbound_P>=90%", agg_out_prec >= 0.90),
        ]

        print("\n=== Section 6.3 M1 Threshold Checks ===")
        failed = [name for name, ok in checks if not ok]
        print(
            f"Aggregate outbound_calls precision: {agg_out_prec:.1%} ({agg_out_tp}/{agg_out_pred})"
        )
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
