"""Streaming diagnostics for score versus next-day executable returns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def diagnose(path: Path, top_fraction: float = 0.1) -> dict:
    ics, top_returns, bottom_returns = [], [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            day = json.loads(line)
            pairs = []
            for code, score in zip(day["codes"], day["scores"]):
                bar = day["bars"].get(code, {})
                open_price, close_price = float(bar.get("open", 0)), float(bar.get("close", 0))
                if np.isfinite(score) and open_price > 0 and close_price > 0:
                    pairs.append((float(score), close_price / open_price - 1.0))
            if len(pairs) < 5:
                continue
            pairs.sort(key=lambda item: item[0])
            scores = np.asarray([item[0] for item in pairs])
            returns = np.asarray([item[1] for item in pairs])
            rank_score = np.argsort(np.argsort(scores))
            corr = np.corrcoef(rank_score, returns)[0, 1]
            if np.isfinite(corr):
                ics.append(float(corr))
            count = max(1, int(len(returns) * top_fraction))
            bottom_returns.append(float(np.mean(returns[:count])))
            top_returns.append(float(np.mean(returns[-count:])))
    return {"days": len(ics), "avg_rank_ic": float(np.mean(ics)) if ics else None,
            "positive_ic_ratio": float(np.mean(np.asarray(ics) > 0)) if ics else None,
            "top_return": float(np.mean(top_returns)) if top_returns else None,
            "bottom_return": float(np.mean(bottom_returns)) if bottom_returns else None,
            "top_minus_bottom": float(np.mean(top_returns) - np.mean(bottom_returns)) if top_returns else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("feed", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.feed), ensure_ascii=False, indent=2))
