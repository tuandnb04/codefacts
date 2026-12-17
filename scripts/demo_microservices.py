"""Demo script for microservices-demo: build service->service call graph."""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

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
            kind = str(doc.get("kind", ""))
            meta = doc.get("metadata") or {}
            name = str(meta.get("name", "")) if isinstance(meta, dict) else ""
            if kind == "Service" and name:
                k8s_services.add(name)
            elif kind == "Deployment" and name:
                env_map: dict[str, str] = {}
                spec = doc.get("spec")
                template = spec.get("template") if isinstance(spec, dict) else None
                pod_spec = template.get("spec") if isinstance(template, dict) else None
                containers = pod_spec.get("containers") if isinstance(pod_spec, dict) else None
                if not isinstance(containers, list):
                    containers = []
                for c in containers:
                    if not isinstance(c, dict):
                        continue
                    env_items = c.get("env") or []
                    if not isinstance(env_items, list):
                        continue
                    for item in env_items:
                        if isinstance(item, dict) and "name" in item and "value" in item:
                            env_map[str(item["name"])] = str(item["value"])
                dep_env[name] = env_map
    return dep_env, k8s_services


_HOST_FLAG_RE = re.compile(r"""--host(?:=|\s+)["']?([^\s"']+)["']?""")
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _target_service_from_addr(addr: str, k8s_services: set[str]) -> str:
    host_port = addr.rsplit("://", maxsplit=1)[-1].split("/", maxsplit=1)[0]
    host = host_port.split(":", maxsplit=1)[0].strip()
    if host in k8s_services:
        return host
    return ""


def _extract_dockerfile_host_refs(dockerfile: Path) -> list[str]:
    if not dockerfile.is_file():
        return []
    refs: list[str] = []
    for raw_line in dockerfile.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if not (upper.startswith(("ENTRYPOINT ", "ENTRYPOINT\t", "CMD ", "CMD\t"))):
            continue
        rest = line.split(None, 1)[1].strip() if len(line.split(None, 1)) > 1 else ""
        if rest.startswith("["):
            try:
                parts = json.loads(rest)
                if isinstance(parts, list):
                    rest = " ".join(str(p) for p in parts)
            except json.JSONDecodeError:
                pass
        refs.extend(_HOST_FLAG_RE.findall(rest))
    return refs


def _collect_service_host_refs(manifests_dir: Path, services: set[str]) -> dict[str, list[str]]:
    host_refs: dict[str, list[str]] = {}
    if manifests_dir.is_dir():
        for yml_path in sorted(manifests_dir.glob("*.yaml")):
            text = yml_path.read_text(encoding="utf-8", errors="ignore")
            for doc in yaml.safe_load_all(text):
                if not isinstance(doc, dict) or str(doc.get("kind", "")) != "Deployment":
                    continue
                meta = doc.get("metadata") or {}
                name = str(meta.get("name", "")) if isinstance(meta, dict) else ""
                if not name:
                    continue
                spec = doc.get("spec")
                template = spec.get("template") if isinstance(spec, dict) else None
                pod_spec = template.get("spec") if isinstance(template, dict) else None
                containers = pod_spec.get("containers") if isinstance(pod_spec, dict) else None
                if not isinstance(containers, list):
                    continue
                for c in containers:
                    if not isinstance(c, dict):
                        continue
                    for key in ("command", "args"):
                        items = c.get(key)
                        if isinstance(items, list):
                            joined = " ".join(str(x) for x in items)
                            for m in _HOST_FLAG_RE.findall(joined):
                                host_refs.setdefault(name, []).append(m)
    for svc in sorted(services):
        df_refs = _extract_dockerfile_host_refs(manifests_dir.parent / "src" / svc / "Dockerfile")
        if df_refs:
            host_refs.setdefault(svc, []).extend(df_refs)
    return host_refs


def _resolve_default_host_targets(
    svc: str,
    dep_env: dict[str, dict[str, str]],
    host_refs: dict[str, list[str]],
    k8s_services: set[str],
) -> set[str]:
    env = dep_env.get(svc, {})
    targets: set[str] = set()
    for ref in host_refs.get(svc, []):
        missing = False

        def _subst(match: re.Match[str]) -> str:
            nonlocal missing
            var_name = match.group(1) or match.group(3)
            default_val = match.group(2)
            if var_name in env:
                return env[var_name]
            if default_val is not None:
                return default_val
            missing = True
            return ""

        expanded = _ENV_VAR_RE.sub(_subst, ref)
        if missing:
            continue
        target = _target_service_from_addr(expanded, k8s_services)
        if target:
            targets.add(target)
    return targets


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

    services_seen: set[str] = set(dep_env)
    for call in facts_data.get("outbound_calls", []):
        svc = _service_from_file(str(call.get("file", "")))
        if svc:
            services_seen.add(svc)
    host_refs = _collect_service_host_refs(manifests_dir, services_seen)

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
        elif call.get("protocol") == "http" and str(call.get("path", "")).startswith("/"):
            for target in _resolve_default_host_targets(svc, dep_env, host_refs, k8s_services):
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
