import json
from pathlib import Path
from typing import Any, Protocol

import pytest

from codefacts.cli import main
from codefacts.languages import register_builtin_analyzers


@pytest.fixture(autouse=True, scope="session")
def _register_builtins() -> None:
    register_builtin_analyzers()


class ExtractFn(Protocol):
    def __call__(
        self,
        files: dict[str, str],
        *,
        tables: list[str] | None = None,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]: ...


@pytest.fixture
def extract(tmp_path: Path) -> ExtractFn:
    def _run(
        files: dict[str, str],
        *,
        tables: list[str] | None = None,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        for rel_path, content in files.items():
            target = repo_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        out_path = tmp_path / "facts.json"
        args = ["extract", str(repo_dir), "--out", str(out_path)]
        if tables is not None:
            tables_path = tmp_path / "tables.txt"
            tables_path.write_text("\n".join(tables) + "\n", encoding="utf-8")
            args.extend(["--tables", str(tables_path)])
        if extra_args:
            args.extend(extra_args)

        assert main(args) == 0
        return json.loads(out_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    return _run
