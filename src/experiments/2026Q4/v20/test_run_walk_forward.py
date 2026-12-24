import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_walk_forward import _years


def test_years_are_unique_and_sorted(tmp_path):
    (tmp_path / "dates.json").write_text('["20210101", "20190101", "20210102"]', encoding="utf-8")
    assert _years(tmp_path) == ["2019", "2021"]
