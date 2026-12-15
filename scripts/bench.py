"""Run codefacts benchmarks on the reference repositories and check thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from codefacts.analyzer import AnalyzerContext, FileFacts
from codefacts.cli import main as codefacts_main
from codefacts.languages.python import PythonAnalyzer
from codefacts.llm import load_complete_fn_hook
from codefacts.llm.resolver import estimate_tokens
from codefacts.pipeline import extract_repo
from codefacts.scanner import collect_files
from codefacts.scorer import score_reports, score_stability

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


def _check_previous_cache(ms_dir: Path, tmp_root: Path) -> tuple[bool, bool]:
    repo_copy = tmp_root / "ms_prev_repo"
    for sub in ("src/emailservice", "src/recommendationservice"):
        src_sub = ms_dir / sub
        if src_sub.is_dir():
            shutil.copytree(src_sub, repo_copy / sub)
    py_entries = collect_files(repo_copy, exts=frozenset({".py"}))
    if not py_entries:
        return False, False
    rel_target, target, _ = py_entries[0]

    prev_out = tmp_root / "prev.json"
    if codefacts_main(["extract", str(repo_copy), "--out", str(prev_out)]) != 0:
        return False, False

    target.write_text(target.read_text(encoding="utf-8") + "\n# bench-edit\n", encoding="utf-8")

    called: list[str] = []
    orig_extract = PythonAnalyzer.extract_file

    def spy_extract(
        self: PythonAnalyzer, rel_path: str, abs_path: Path, ctx: AnalyzerContext
    ) -> FileFacts:
        called.append(rel_path)
        return orig_extract(self, rel_path, abs_path, ctx)

    PythonAnalyzer.extract_file = spy_extract  # type: ignore[method-assign]
    try:
        cached_out = tmp_root / "prev_cached.json"
        rc = codefacts_main(
            ["extract", str(repo_copy), "--out", str(cached_out), "--previous", str(prev_out)]
        )
    finally:
        PythonAnalyzer.extract_file = orig_extract  # type: ignore[method-assign]

    fresh_out = tmp_root / "prev_fresh.json"
    rc_fresh = codefacts_main(["extract", str(repo_copy), "--out", str(fresh_out)])
    single_ok = rc == 0 and called == [rel_target]
    bytes_ok = rc_fresh == 0 and cached_out.read_bytes() == fresh_out.read_bytes()
    return single_ok, bytes_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run codefacts benchmarks on reference repos")
    parser.add_argument("--repos-dir", type=Path, default=ROOT.parent / "demorepos")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--llm", action="store_true", help="Also run --llm stability/token checks")
    args = parser.parse_args(argv)

    llm_fn = None
    if args.llm:
        llm_fn = load_complete_fn_hook()
        if llm_fn is None:
            print("Error: --llm requires CODEFACTS_LLM_HOOK=module:callable.", file=sys.stderr)
            return 2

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

        def _dp_scope(k: str, x: dict[str, Any]) -> bool:
            return k != "outbound_calls" or str(x.get("file", "")).startswith(
                "src/dispatch/plugins/"
            )

        dp_scoped = score_reports(
            _filter_report(dp_facts, _dp_scope),
            _filter_report(dp_truth, _dp_scope),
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

        def _is_python_fact(k: str, x: dict[str, Any]) -> bool:
            del k
            return str(x.get("file", "")).startswith(py_dirs)

        ms_py = score_reports(
            _filter_report(ms_facts, _is_python_fact),
            _filter_report(ms_truth, _is_python_fact),
        )
        ms_edges = build_service_graph(
            ms_facts, ms_dir / "kubernetes-manifests", languages="python"
        )
        ms_edge_ok = PYTHON_EXPECTED_EDGES.issubset(ms_edges)

        print("\n=== Benchmark Summary ===")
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

        prev_single_ok, prev_bytes_ok = _check_previous_cache(ms_dir, Path(tmp))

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
            ("previous.single_file_reextract", prev_single_ok),
            ("previous.matches_fresh_run", prev_bytes_ok),
        ]

        if llm_fn is not None:
            token_counts = [0]

            def counted_llm(system_p: str, user_p: str) -> str:
                assert llm_fn is not None
                resp = llm_fn(system_p, user_p)
                token_counts[0] += (
                    estimate_tokens(system_p) + estimate_tokens(user_p) + estimate_tokens(resp)
                )
                return resp

            sa_llm1 = extract_repo(sa_dir, llm_complete=counted_llm).to_dict()
            sa_llm_tokens = token_counts[0]
            sa_llm2 = extract_repo(sa_dir, llm_complete=llm_fn).to_dict()
            sa_llm_cov = float(score_reports(sa_llm1, sa_truth)["table_coverage"]["coverage"])
            sa_llm_stab = score_stability(sa_llm1, sa_llm2)

            dp_llm1 = extract_repo(dp_dir, llm_complete=llm_fn).to_dict()
            dp_llm2 = extract_repo(dp_dir, llm_complete=llm_fn).to_dict()
            dp_llm_cov = float(score_reports(dp_llm1, dp_truth)["table_coverage"]["coverage"])
            dp_llm_stab = score_stability(dp_llm1, dp_llm2)

            print(
                f"\nLLM Checks: saleor cov={sa_llm_cov:.1%} stab={sa_llm_stab:.1%} "
                f"tokens={sa_llm_tokens} | dispatch cov={dp_llm_cov:.1%} stab={dp_llm_stab:.1%}"
            )
            checks.extend(
                [
                    ("saleor.llm.table_coverage>=95%", sa_llm_cov >= 0.95),
                    ("saleor.llm.stability>=95%", sa_llm_stab >= 0.95),
                    ("saleor.llm.tokens<=2.3M", sa_llm_tokens <= 2_300_000),
                    ("dispatch.llm.table_coverage>=95%", dp_llm_cov >= 0.95),
                    ("dispatch.llm.stability>=95%", dp_llm_stab >= 0.95),
                ]
            )

        print("\n=== Threshold Checks ===")
        failed = [name for name, ok in checks if not ok]
        print(
            f"Aggregate outbound_calls precision: {agg_out_prec:.1%} ({agg_out_tp}/{agg_out_pred})"
        )
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
