import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from label_audit import summarize_label


def test_label_summary_masks_invalid_values():
    result = summarize_label([1.0, 2.0, np.nan], [True, False, True])
    assert result["count"] == 1
    assert result["mean"] == pytest.approx(1.0)


def test_label_summary_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        summarize_label([1.0], [True, False])
