"""Demo script for microservices-demo: build service->service call graph."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import yaml

from codefacts.cli import main as codefacts_main

PYTHON_SERVICES = frozenset(
    {
        "emailservice",
        "recommendationservice",
        "shoppingassistantservice",
        "loadgenerator",
    }
)

PYTHON_EXPECTED_EDGES: set[tuple[str, str]] = {
    ("recommendationservice", "productcatalogservice"),
    ("loadgenerator", "frontend"),
}

ALL_EXPECTED_EDGES: set[tuple[str, str]] = {
    ("frontend", "adservice"),
    ("frontend", "cartservice"),
    ("frontend", "checkoutservice"),
    ("frontend", "currencyservice"),
    ("frontend", "productcatalogservice"),
    ("frontend", "recommendationservice"),
    ("frontend", "shippingservice"),
    ("frontend", "shoppingassistantservice"),
    ("checkoutservice", "cartservice"),
    ("checkoutservice", "currencyservice"),
    ("checkoutservice", "emailservice"),
    ("checkoutservice", "paymentservice"),
    ("checkoutservice", "productcatalogservice"),
    ("checkoutservice", "shippingservice"),
    ("recommendationservice", "productcatalogservice"),
    ("loadgenerator", "frontend"),
}


def _service_from_file(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] == "src":
        return parts[1]
    return ""


def _parse_k8s_manifests(manifests_dir: Path) -> tuple[dict[str, dict[str, str]], set[str]]:
    """Return (deployment_env: {svc: {VAR: value}}, service_names)."""
    dep_env: dict[str, dict[str, str]] = {}
    k8s_services: set[str] = set()
    if not manifests_dir.is_dir():
        return dep_env, k8s_services
    for yml_path in sorted(manifests_dir.glob("*.yaml")):
        text = yml_path.read_text(encoding="utf-8", errors="ignore")
        for doc in yaml.safe_load_all(text):
            if not isinstance(doc, dict):
                continue
            kind = str(doc.get("kind", ""))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            meta = doc.get("metadata") or {}  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            name = str(meta.get("name", ""))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            if kind == "Service" and name:
                k8s_services.add(name)
            elif kind == "Deployment" and name:
                env_map: dict[str, str] = {}
                spec: Any = doc.get("spec")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                template: Any = spec.get("template") if isinstance(spec, dict) else {}  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                pod_spec: Any = template.get("spec") if isinstance(template, dict) else {}  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                containers: list[Any] = []
                if isinstance(pod_spec, dict):
                    raw_containers: Any = pod_spec.get("containers")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                    if isinstance(raw_containers, list):
                        containers = cast(list[Any], raw_containers)
                for c in containers:
                    if not isinstance(c, dict):
                        continue
                    env_items = cast(list[Any], cast(dict[str, Any], c).get("env") or [])
                    for item in env_items:
                        if isinstance(item, dict) and "name" in item and "value" in item:
                            env_map[str(item["name"])] = str(item["value"])  # pyright: ignore[reportUnknownArgumentType]
                dep_env[name] = env_map
    return dep_env, k8s_services


def _target_service_from_addr(addr: str, k8s_services: set[str]) -> str:
    host = addr.split("://")[-1].split("/")[0].split(":")[0].strip()
    if host in k8s_services:
        return host
    return ""


def build_service_graph(
    facts_data: dict[str, Any],
    manifests_dir: Path,
    *,
    languages: str = "python",
) -> set[tuple[str, str]]:
    """Build directed (caller_service, callee_service) edges from facts + K8s manifests."""
    dep_env, k8s_services = _parse_k8s_manifests(manifests_dir)

    # Map (service, config_name) -> env_var_name
    cfg_by_svc_name: dict[tuple[str, str], str] = {}
    for c in facts_data.get("config_reads", []):
        svc = _service_from_file(str(c.get("file", "")))
        if svc:
            cfg_by_svc_name[(svc, str(c.get("name", "")))] = str(c.get("variable", ""))

    edges: set[tuple[str, str]] = set()
    for call in facts_data.get("outbound_calls", []):
        svc = _service_from_file(str(call.get("file", "")))
        if not svc:
            continue
        if languages == "python" and svc not in PYTHON_SERVICES:
            continue
        base = str(call.get("base", ""))
        if base:
            env_var = cfg_by_svc_name.get((svc, base), base)
            addr = dep_env.get(svc, {}).get(env_var, "")
            target = _target_service_from_addr(addr, k8s_services)
            if target:
                edges.add((svc, target))
        elif svc == "loadgenerator" and call.get("protocol") == "http":
            addr = dep_env.get(svc, {}).get("FRONTEND_ADDR", "")
            target = _target_service_from_addr(addr, k8s_services)
            if target:
                edges.add((svc, target))

    return edges


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify microservices-demo service call graph"
    )
    parser.add_argument("repo_dir", type=Path, help="Path to microservices-demo repository")
    parser.add_argument(
        "--facts", type=Path, default=None, help="Optional pre-extracted facts.json"
    )
    parser.add_argument(
        "--languages",
        choices=("python", "all"),
        default="python",
        help="Service scope to check ('python' or 'all')",
    )
    args = parser.parse_args(argv)

    if args.facts is not None:
        facts_data = json.loads(args.facts.read_text(encoding="utf-8"))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "facts.json"
            rc = codefacts_main(["extract", str(args.repo_dir), "--out", str(out_path)])
            if rc != 0:
                return rc
            facts_data = json.loads(out_path.read_text(encoding="utf-8"))

    edges = build_service_graph(
        facts_data,
        args.repo_dir / "kubernetes-manifests",
        languages=args.languages,
    )
    expected = PYTHON_EXPECTED_EDGES if args.languages == "python" else ALL_EXPECTED_EDGES

    print(f"Discovered service->service edges ({args.languages}):")
    for src_svc, dst_svc in sorted(edges):
        mark = "OK" if (src_svc, dst_svc) in expected else "EXTRA"
        print(f"  {src_svc} -> {dst_svc} [{mark}]")

    matched = edges & expected
    missing = expected - edges
    pct = (len(matched) / len(expected) * 100.0) if expected else 100.0
    print(f"Architecture edge match: {len(matched)}/{len(expected)} ({pct:.1f}%)")
    if missing:
        print("Missing edges:")
        for src_svc, dst_svc in sorted(missing):
            print(f"  {src_svc} -> {dst_svc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
