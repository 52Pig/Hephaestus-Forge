"""Block-bootstrap uncertainty audit for exported OOS monthly returns."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def bootstrap(monthly_csv: Path, iterations: int = 5000, block_size: int = 3,
              seed: int = 20261007) -> dict:
    values = np.array([float(row["return"]) for row in csv.DictReader(
        monthly_csv.open(encoding="utf-8"))], dtype=float)
    if len(values) < block_size or not np.isfinite(values).all():
        raise ValueError("monthly return sample is too short or invalid")
    rng = np.random.default_rng(seed)
    starts = np.arange(len(values) - block_size + 1)
    metrics = np.empty((iterations, 3))
    for i in range(iterations):
        sample = []
        while len(sample) < len(values):
            start = int(rng.choice(starts))
            sample.extend(values[start:start + block_size])
        sample = np.asarray(sample[:len(values)])
        curve = np.cumprod(1 + sample)
        peak = np.maximum.accumulate(np.r_[1.0, curve])[1:]
        metrics[i] = (curve[-1] - 1, (curve[-1] ** (12 / len(sample)) - 1),
                      np.min(curve / peak - 1))
    return {"sample_months": int(len(values)), "iterations": iterations,
            "block_size_months": block_size, "seed": seed,
            "percentiles": {name: {str(q): float(np.percentile(metrics[:, j], q))
                                   for q in (5, 50, 95)}
                            for j, name in enumerate(("cumulative_return", "annualized_return", "max_drawdown"))}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--monthly-csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = bootstrap(a.monthly_csv)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
