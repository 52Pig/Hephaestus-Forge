"""Distribution checks for point-in-time labels."""
from __future__ import annotations

import numpy as np


def summarize_label(values, valid_mask, quantiles=(0.1, 0.5, 0.9)) -> dict:
    array = np.asarray(values, dtype=float)
    mask = np.asarray(valid_mask, dtype=bool)
    if array.shape != mask.shape:
        raise ValueError("values and valid_mask must have the same shape")
    valid = array[mask & np.isfinite(array)]
    if not len(valid):
        return {"count": 0, "mean": None, "std": None, "quantiles": {}}
    return {"count": int(len(valid)), "mean": float(np.mean(valid)), "std": float(np.std(valid)),
            "quantiles": {str(q): float(np.quantile(valid, q)) for q in quantiles}}
