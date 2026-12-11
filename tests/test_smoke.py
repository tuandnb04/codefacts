import json
from pathlib import Path

import pytest

from codefacts.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("codefacts 0.1.0 rules ")


def test_extract_empty_dir(tmp_path: Path) -> None:
    out_file = tmp_path / "facts.json"
    rc = main(["extract", str(tmp_path), "--out", str(out_file)])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["complete"] is True
    assert data["files"] == {}
    assert data["db_accesses"] == []
