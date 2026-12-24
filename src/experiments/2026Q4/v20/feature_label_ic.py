"""Measure point-in-time momentum versus future tradable labels."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def run(cache: Path, lookback=20, horizons=(5, 10, 20), max_dates=None):
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    values = {h: [] for h in horizons}; spreads = {h: [] for h in horizons}; count = 0
    for i in range(lookback, len(dates) - max(horizons)):
        codes = json.loads((cache / f"{dates[i]}_codes.json").read_text(encoding="utf-8"))
        old_codes = json.loads((cache / f"{dates[i-lookback]}_codes.json").read_text(encoding="utf-8"))
        close = np.asarray(np.load(cache / "close" / f"{dates[i]}.npy", mmap_mode="r"), float)
        old = np.asarray(np.load(cache / "close" / f"{dates[i-lookback]}.npy", mmap_mode="r"), float)
        old_map = {str(c): float(v) for c, v in zip(old_codes, old)}
        signals = []; positions = {str(c): j for j, c in enumerate(codes)}
        for c, p in zip(codes, close):
            base = old_map.get(str(c))
            if base and base > 0 and np.isfinite(p) and p > 0: signals.append((str(c), p / base - 1.0))
        for h in horizons:
            future_codes = json.loads((cache / f"{dates[i+h]}_codes.json").read_text(encoding="utf-8"))
            future = np.asarray(np.load(cache / "close" / f"{dates[i+h]}.npy", mmap_mode="r"), float)
            fmap = {str(c): float(v) for c, v in zip(future_codes, future)}
            pairs = [(s, fmap[c] / close[positions[c]] - 1.0) for c, s in signals
                     if c in fmap and np.isfinite(fmap[c]) and fmap[c] > 0]
            if len(pairs) < 10: continue
            s = np.asarray([x[0] for x in pairs]); y = np.asarray([x[1] for x in pairs])
            values[h].append(float(np.corrcoef(np.argsort(np.argsort(s)), y)[0, 1]))
            k = max(1, len(y)//10); order = np.argsort(s); spreads[h].append(float(np.mean(y[order[-k:]])-np.mean(y[order[:k]])))
        count += 1
        if max_dates and count >= max_dates: break
    return {f"h{h}": {"days": len(values[h]), "rank_ic": float(np.mean(values[h])),
                         "positive_ic_ratio": float(np.mean(np.asarray(values[h]) > 0)),
                         "top_bottom": float(np.mean(spreads[h]))} for h in horizons}

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cache", type=Path); p.add_argument("--max-dates", type=int)
    a = p.parse_args(); print(json.dumps(run(a.cache, max_dates=a.max_dates), ensure_ascii=False, indent=2))
