import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from board_segment_audit import board


def test_board_classification():
    assert board("300001") == "chinext"
    assert board("688001") == "star"
    assert board("600000") == "main"
    assert board("830001") == "other"
