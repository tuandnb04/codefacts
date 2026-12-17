"""Run codefacts benchmarks on the reference repositories and check thresholds."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codefacts.analyzer import AnalyzerContext, CompleteFn, FileFacts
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


@dataclass(frozen=True)
class _RepoBench:
    elapsed: float
    det: bool
    truth: dict[str, Any]
    full: dict[str, Any]
    scoped: dict[str, Any]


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


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run codefacts benchmarks on reference repos")
    parser.add_argument("--repos-dir", type=Path, default=ROOT.parent / "demorepos")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--llm", action="store_true", help="Also run --llm stability/token checks")
    return parser.parse_args(argv)


def _bench_saleor(repos_dir: Path, out_dir: Path) -> _RepoBench:
    sa_dir = repos_dir / "saleor"
    elapsed, det = _run_extract_twice(sa_dir, out_dir / "saleor.1.json", out_dir / "saleor.2.json")
    facts = json.loads((out_dir / "saleor.1.json").read_text(encoding="utf-8"))
    truth = json.loads((TRUTH_DIR / "saleor.json").read_text(encoding="utf-8"))
    full = score_reports(facts, truth)
    fact_dirs = ("saleor/payment/", "saleor/order/", "saleor/checkout/", "saleor/webhook/")
    out_dirs = ("saleor/webhook/transport/", "saleor/payment/gateways/")

    def _scope(k: str, x: dict[str, Any]) -> bool:
        f = str(x.get("file", ""))
        if k == "config_reads":
            return f == "saleor/settings.py"
        if k == "outbound_calls":
            return f.startswith(out_dirs)
        if k in ("log_writes", "db_accesses"):
            return f.startswith(fact_dirs)
        return True

    scoped = score_reports(_filter_report(facts, _scope), _filter_report(truth, _scope))
    return _RepoBench(elapsed=elapsed, det=det, truth=truth, full=full, scoped=scoped)


def _bench_dispatch(repos_dir: Path, out_dir: Path) -> _RepoBench:
    dp_dir = repos_dir / "dispatch"
    elapsed, det = _run_extract_twice(
        dp_dir, out_dir / "dispatch.1.json", out_dir / "dispatch.2.json"
    )
    facts = json.loads((out_dir / "dispatch.1.json").read_text(encoding="utf-8"))
    truth = json.loads((TRUTH_DIR / "dispatch.json").read_text(encoding="utf-8"))

    def _scope(k: str, x: dict[str, Any]) -> bool:
        return k != "outbound_calls" or str(x.get("file", "")).startswith("src/dispatch/plugins/")

    full = score_reports(facts, truth)
    scoped = score_reports(_filter_report(facts, _scope), _filter_report(truth, _scope))
    return _RepoBench(elapsed=elapsed, det=det, truth=truth, full=full, scoped=scoped)


def _bench_microservices(
    repos_dir: Path, out_dir: Path
) -> tuple[_RepoBench, set[tuple[str, str]], bool]:
    ms_dir = repos_dir / "microservices-demo"
    elapsed, det = _run_extract_twice(ms_dir, out_dir / "ms.1.json", out_dir / "ms.2.json")
    facts = json.loads((out_dir / "ms.1.json").read_text(encoding="utf-8"))
    truth = json.loads((TRUTH_DIR / "microservices-demo.json").read_text(encoding="utf-8"))
    py_dirs = (
        "src/emailservice/",
        "src/recommendationservice/",
        "src/shoppingassistantservice/",
        "src/loadgenerator/",
    )

    def _is_python_fact(k: str, x: dict[str, Any]) -> bool:
        del k
        return str(x.get("file", "")).startswith(py_dirs)

    py_scores = score_reports(
        _filter_report(facts, _is_python_fact),
        _filter_report(truth, _is_python_fact),
    )
    edges = build_service_graph(facts, ms_dir / "kubernetes-manifests", languages="python")
    edge_ok = PYTHON_EXPECTED_EDGES.issubset(edges)
    return (
        _RepoBench(elapsed=elapsed, det=det, truth=truth, full=py_scores, scoped=py_scores),
        edges,
        edge_ok,
    )


def _print_repo_scores(
    scores: dict[str, Any], *, outbound_label: str, show_thresholds: bool
) -> None:
    cfg = scores["config_reads"]
    out = scores["outbound_calls"]
    tgt = scores["outbound_target"]
    cfg_suf = " (>=90%/95%)" if show_thresholds else ""
    out_suf = " (>=85%/60%/90%)" if show_thresholds else ""
    print(f"  config_reads          : R={cfg['recall']:.1%} P={cfg['precision']:.1%}{cfg_suf}")
    print(
        f"  {outbound_label:22s}: R={out['recall']:.1%} "
        f"target={tgt['recall']:.1%} P={out['precision']:.1%}{out_suf}"
    )


def _print_summary(
    sa: _RepoBench,
    dp: _RepoBench,
    ms: _RepoBench,
    ms_edges: set[tuple[str, str]],
    ms_edge_ok: bool,
) -> None:
    sa_db, sa_lw, sa_lf = (
        sa.scoped["db_accesses"],
        sa.scoped["log_writes"],
        sa.scoped["log_formats"],
    )
    print("\n=== Benchmark Summary ===")
    print(f"saleor   : time={sa.elapsed:.2f}s (<600s) | deterministic={sa.det}")
    print(f"  table_coverage (full) : {sa.full['table_coverage']['coverage']:.1%} (>=85%)")
    print(f"  db_accesses (scoped)  : P={sa_db['precision']:.1%} R={sa_db['recall']:.1%}")
    print(f"  filter_columns        : P={sa.scoped['filter_columns']['precision']:.1%} (>=95%)")
    _print_repo_scores(sa.scoped, outbound_label="outbound_calls", show_thresholds=True)
    print(
        f"  log_writes / formats  : P={sa_lw['precision']:.1%} R={sa_lw['recall']:.1%} | "
        f"fmt P={sa_lf['precision']:.1%} R={sa_lf['recall']:.1%}"
    )
    print(f"  silent_miss (full)    : {sa.full['silent_miss']['rate']:.1%} (<=5%)")

    dp_db, dp_lw, dp_lf = (
        dp.scoped["db_accesses"],
        dp.scoped["log_writes"],
        dp.scoped["log_formats"],
    )
    print(f"\ndispatch : time={dp.elapsed:.2f}s | deterministic={dp.det}")
    print(f"  table_coverage (full) : {dp.full['table_coverage']['coverage']:.1%}")
    print(f"  db_accesses           : P={dp_db['precision']:.1%} R={dp_db['recall']:.1%}")
    print(f"  filter_columns        : P={dp.scoped['filter_columns']['precision']:.1%} (>=95%)")
    _print_repo_scores(dp.scoped, outbound_label="outbound_calls (plug)", show_thresholds=True)
    print(
        f"  log_writes / formats  : P={dp_lw['precision']:.1%} R={dp_lw['recall']:.1%} | "
        f"fmt P={dp_lf['precision']:.1%} R={dp_lf['recall']:.1%}"
    )
    print(f"  silent_miss           : {dp.scoped['silent_miss']['rate']:.1%} (<=5%)")

    ms_lf = ms.scoped["log_formats"]
    print(f"\nmicroservices-demo (Python): time={ms.elapsed:.2f}s | deterministic={ms.det}")
    _print_repo_scores(ms.scoped, outbound_label="outbound_calls", show_thresholds=False)
    print(f"  log_formats           : P={ms_lf['precision']:.1%} R={ms_lf['recall']:.1%}")
    print(f"  silent_miss           : {ms.scoped['silent_miss']['rate']:.1%} (<=5%)")
    print(
        f"  service graph edges   : "
        f"{len(ms_edges & PYTHON_EXPECTED_EDGES)}/{len(PYTHON_EXPECTED_EDGES)} "
        f"(100%={ms_edge_ok})"
    )


def _build_checks(
    sa: _RepoBench,
    dp: _RepoBench,
    ms: _RepoBench,
    ms_edge_ok: bool,
    prev_single_ok: bool,
    prev_bytes_ok: bool,
) -> tuple[list[tuple[str, bool]], int, int, float]:
    sa_cfg = sa.scoped["config_reads"]
    sa_out = sa.scoped["outbound_calls"]
    sa_tgt = sa.scoped["outbound_target"]
    dp_cfg = dp.scoped["config_reads"]
    dp_out = dp.scoped["outbound_calls"]
    dp_tgt = dp.scoped["outbound_target"]
    ms_cfg = ms.scoped["config_reads"]
    ms_out = ms.scoped["outbound_calls"]

    agg_out_tp = int(sa_out["tp"]) + int(dp_out["tp"]) + int(ms_out["tp"])
    agg_out_pred = int(sa_out["pred"]) + int(dp_out["pred"]) + int(ms_out["pred"])
    agg_out_prec = agg_out_tp / agg_out_pred if agg_out_pred else 0.0

    checks: list[tuple[str, bool]] = [
        ("saleor.deterministic", sa.det),
        ("saleor.time<=600s", sa.elapsed <= 600.0),
        ("saleor.table_coverage>=85%", float(sa.full["table_coverage"]["coverage"]) >= 0.85),
        ("saleor.filter_columns_P>=95%", float(sa.scoped["filter_columns"]["precision"]) >= 0.95),
        ("saleor.config_reads_R>=90%", float(sa_cfg["recall"]) >= 0.90),
        ("saleor.config_reads_P>=95%", float(sa_cfg["precision"]) >= 0.95),
        ("saleor.outbound_R>=85%", float(sa_out["recall"]) >= 0.85),
        ("saleor.outbound_target>=60%", float(sa_tgt["recall"]) >= 0.60),
        ("saleor.outbound_P>=90%", float(sa_out["precision"]) >= 0.90),
        ("saleor.silent_miss<=5%", float(sa.full["silent_miss"]["rate"]) <= 0.05),
        ("dispatch.deterministic", dp.det),
        ("dispatch.filter_columns_P>=95%", float(dp.scoped["filter_columns"]["precision"]) >= 0.95),
        ("dispatch.config_reads_R>=90%", float(dp_cfg["recall"]) >= 0.90),
        ("dispatch.config_reads_P>=95%", float(dp_cfg["precision"]) >= 0.95),
        ("dispatch.outbound_R>=85%", float(dp_out["recall"]) >= 0.85),
        ("dispatch.outbound_target>=60%", float(dp_tgt["recall"]) >= 0.60),
        ("dispatch.outbound_P>=90%", float(dp_out["precision"]) >= 0.90),
        ("dispatch.silent_miss<=5%", float(dp.scoped["silent_miss"]["rate"]) <= 0.05),
        ("ms.deterministic", ms.det),
        ("ms.config_reads_R>=90%", float(ms_cfg["recall"]) >= 0.90),
        ("ms.config_reads_P>=95%", float(ms_cfg["precision"]) >= 0.95),
        ("ms.outbound_R>=85%", float(ms_out["recall"]) >= 0.85),
        ("ms.silent_miss<=5%", float(ms.scoped["silent_miss"]["rate"]) <= 0.05),
        ("ms.service_graph_100%", ms_edge_ok),
        ("aggregate.outbound_P>=90%", agg_out_prec >= 0.90),
        ("previous.single_file_reextract", prev_single_ok),
        ("previous.matches_fresh_run", prev_bytes_ok),
    ]
    return checks, agg_out_tp, agg_out_pred, agg_out_prec


def _run_llm_checks(
    llm_fn: CompleteFn,
    sa_dir: Path,
    dp_dir: Path,
    sa_truth: dict[str, Any],
    dp_truth: dict[str, Any],
) -> list[tuple[str, bool]]:
    token_count = 0

    def counted_llm(system_p: str, user_p: str) -> str:
        nonlocal token_count
        resp = llm_fn(system_p, user_p)
        token_count += estimate_tokens(system_p) + estimate_tokens(user_p) + estimate_tokens(resp)
        return resp

    sa_llm1 = extract_repo(sa_dir, llm_complete=counted_llm).to_dict()
    sa_llm_tokens = token_count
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
    return [
        ("saleor.llm.table_coverage>=95%", sa_llm_cov >= 0.95),
        ("saleor.llm.stability>=95%", sa_llm_stab >= 0.95),
        ("saleor.llm.tokens<=2.3M", sa_llm_tokens <= 2_300_000),
        ("dispatch.llm.table_coverage>=95%", dp_llm_cov >= 0.95),
        ("dispatch.llm.stability>=95%", dp_llm_stab >= 0.95),
    ]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    llm_fn = None
    if args.llm:
        llm_fn = load_complete_fn_hook()
        if llm_fn is None:
            print("Error: --llm requires CODEFACTS_LLM_HOOK=module:callable.", file=sys.stderr)
            return 2

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = args.out_dir or Path(tmp)
        out_dir.mkdir(parents=True, exist_ok=True)

        sa = _bench_saleor(args.repos_dir, out_dir)
        dp = _bench_dispatch(args.repos_dir, out_dir)
        ms, ms_edges, ms_edge_ok = _bench_microservices(args.repos_dir, out_dir)

        _print_summary(sa, dp, ms, ms_edges, ms_edge_ok)

        prev_single_ok, prev_bytes_ok = _check_previous_cache(
            args.repos_dir / "microservices-demo", Path(tmp)
        )
        checks, agg_out_tp, agg_out_pred, agg_out_prec = _build_checks(
            sa, dp, ms, ms_edge_ok, prev_single_ok, prev_bytes_ok
        )
        if llm_fn is not None:
            checks.extend(
                _run_llm_checks(
                    llm_fn,
                    args.repos_dir / "saleor",
                    args.repos_dir / "dispatch",
                    sa.truth,
                    dp.truth,
                )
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
