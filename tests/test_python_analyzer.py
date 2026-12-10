import json
from pathlib import Path

from codefacts.cli import main, score_reports


def test_extract_python_all_four_facts_and_determinism(tmp_path: Path) -> None:
    app = tmp_path / "orders"
    app.mkdir()
    (app / "service.py").write_text(
        '''import logging
import os
import requests

PAYMENTS_URL = os.getenv("PAYMENTS_URL", "http://localhost:8080")
API_KEY = os.environ["API_KEY"]
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def process_order(order_id: int, dynamic_url: str) -> None:
    Order.objects.get_or_create(id=order_id)
    logger.info("charging", extra={"order_id": order_id})
    requests.post(f"{PAYMENTS_URL}/v1/charges")
    requests.get(dynamic_url)
''',
        encoding="utf-8",
    )

    out1 = tmp_path / "facts1.json"
    out2 = tmp_path / "facts2.json"
    assert main(["extract", str(tmp_path), "--out", str(out1)]) == 0
    assert main(["extract", str(tmp_path), "--out", str(out2)]) == 0

    raw1 = out1.read_text(encoding="utf-8")
    raw2 = out2.read_text(encoding="utf-8")
    assert raw1 == raw2

    data = json.loads(raw1)
    assert len(data["config_reads"]) == 2
    assert len(data["log_formats"]) == 1
    assert len(data["log_writes"]) == 1
    assert len(data["db_accesses"]) == 2  # get_or_create -> read + write
    assert len(data["outbound_calls"]) == 1
    assert data["outbound_calls"][0]["base"] == "PAYMENTS_URL"
    assert data["outbound_calls"][0]["path"] == "/v1/charges"
    assert len(data["unresolved"]) == 1


def test_score_reports_self_match() -> None:
    sample = {
        "db_accesses": [
            {"file": "a.py", "line": 10, "function": "f", "table": "t", "op": "read"}
        ],
        "config_reads": [{"file": "a.py", "line": 5, "variable": "V"}],
        "outbound_calls": [
            {
                "file": "a.py",
                "line": 20,
                "function": "f",
                "protocol": "http",
                "base": "V",
                "path": "/x/",
            }
        ],
        "log_writes": [
            {"file": "a.py", "line": 12, "function": "f", "fields": [{"name": "id"}]}
        ],
    }
    scores = score_reports(sample, sample)
    for k in ("db_accesses", "config_reads", "outbound_calls", "outbound_target", "log_writes"):
        assert scores[k]["precision"] == 1.0
        assert scores[k]["recall"] == 1.0
