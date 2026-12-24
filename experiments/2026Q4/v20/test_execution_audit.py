import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from execution_audit import audit_feed


def test_audit_rejects_invalid_prices(tmp_path):
    path = tmp_path / "feed.jsonl"
    path.write_text(json.dumps({"bars": {"A": {"open": 0, "close": 1}}}) + "\n", encoding="utf-8")
    result = audit_feed(path)
    assert result["valid"] is False
    assert result["invalid_price_bars"] == 1
