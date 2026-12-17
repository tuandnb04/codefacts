"""Deterministic source file walker, sha256 hasher, and --tables loader."""

import hashlib
import os
from pathlib import Path

# TODO: support .gitignore or repo-specific exclude lists for non-standard fixture dirs
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "site-packages",
        "vendor",
        "build",
        "dist",
        "target",
        "tests",
        "test",
        "testdata",
        "migrations",
        "revisions",
        ".semgrep",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".eggs",
    }
)

SUPPORTED_EXTS = frozenset({".py", ".go", ".java", ".yml", ".yaml", ".xml"})


def should_skip(path: Path, root: Path) -> bool:
    """Return True for test, vendor, build, migration, or generated files."""
    rel = path.relative_to(root)
    if any(part in SKIP_DIRS or part.startswith(".") for part in rel.parts[:-1]):
        return True
    name = path.name
    return (
        name.startswith(".")
        or name.endswith(("_pb2.py", "_pb2_grpc.py", ".pb.go", "_test.go", "_test.py"))
        or name == "conftest.py"
        or (name.startswith("test_") and name.endswith(".py"))
    )


def collect_files(root: Path, exts: frozenset[str] = SUPPORTED_EXTS) -> list[tuple[str, Path, str]]:
    """Return sorted list of (rel_posix_path, abs_path, 'sha256:<hex>')."""
    results: list[tuple[str, Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        filenames.sort()
        base = Path(dirpath)
        for filename in filenames:
            path = base / filename
            if path.suffix.lower() not in exts:
                continue
            if should_skip(path, root):
                continue
            rel = path.relative_to(root).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            results.append((rel, path, f"sha256:{digest}"))
    results.sort(key=lambda x: x[0])
    return results


def load_tables(tables_path: Path | None) -> list[str]:
    """Load optional schema.table whitelist from --tables (one name per line)."""
    if tables_path is None:
        return []
    lines = tables_path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
