"""Stream cross-sectional tradable-label statistics from the execution cache."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from label_audit import summarize_label


def audit(cache: Path, horizons=(5, 10, 20), max_dates: int | None = None) -> dict:
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    collected = {h: [] for h in horizons}
    spread = {h: [] for h in horizons}
    valid_counts = {h: 0 for h in horizons}
    processed = 0
    for i, date in enumerate(dates):
        if i + max(horizons) >= len(dates):
            break
        codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
        current_close = np.load(cache / "close" / f"{date}.npy", mmap_mode="r")
        next_open = np.load(cache / "open" / f"{dates[i+1]}.npy", mmap_mode="r")
        next_limit_up = np.load(cache / "limit_up" / f"{dates[i+1]}.npy", mmap_mode="r")
        next_codes = json.loads((cache / f"{dates[i+1]}_codes.json").read_text(encoding="utf-8"))
        next_pos = {str(c): j for j, c in enumerate(next_codes)}
        for horizon in horizons:
            # The portfolio exits at the horizon day's opening auction.  Keep
            # this audit aligned with gbdt_tradable_labels.py and the executor.
            exit_open = np.load(cache / "open" / f"{dates[i+horizon]}.npy", mmap_mode="r")
            exit_limit_down = np.load(cache / "limit_down" / f"{dates[i+horizon]}.npy", mmap_mode="r")
            exit_open_volume = np.load(cache / "open_volume" / f"{dates[i+horizon]}.npy", mmap_mode="r")
            exit_codes = json.loads((cache / f"{dates[i+horizon]}_codes.json").read_text(encoding="utf-8"))
            exit_pos = {str(c): j for j, c in enumerate(exit_codes)}
            values = []
            for j, code in enumerate(codes):
                nj, ej = next_pos.get(str(code)), exit_pos.get(str(code))
                if nj is None or ej is None or not np.isfinite(current_close[j]):
                    continue
                buy = float(next_open[nj]); sell = float(exit_open[ej])
                if int(exit_open_volume[ej]) <= 0 or sell <= 0 or buy <= 0:
                    continue
                buy_limit = float(next_limit_up[nj])
                sell_limit = float(exit_limit_down[ej])
                if buy > 0 and sell > 0 and not (buy_limit > 0 and buy >= buy_limit) \
                        and not (sell_limit > 0 and sell <= sell_limit):
                    values.append(sell / buy - 1.0 - 0.0024)
            valid_counts[horizon] += len(values)
            collected[horizon].extend(values)
            if len(values) >= 10:
                ordered = np.sort(np.asarray(values))
                width = max(1, len(ordered) // 10)
                spread[horizon].append(float(np.mean(ordered[-width:]) - np.mean(ordered[:width])))
        processed += 1
        if max_dates and processed >= max_dates:
            break
    return {f"h{h}": {**summarize_label(collected[h], np.ones(len(collected[h]), dtype=bool)),
                       "valid_rows": valid_counts[h],
                       "daily_top_bottom_spread": float(np.mean(spread[h])) if spread[h] else None,
                       "positive_spread_ratio": float(np.mean(np.asarray(spread[h]) > 0)) if spread[h] else None}
            for h in horizons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--max-dates", type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, max_dates=args.max_dates), ensure_ascii=False, indent=2))
