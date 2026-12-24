"""Memory-bounded daily evaluation for a V19 streaming MLP checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from streaming_mlp import NumericMLP, date_arrays, date_is_valid


def evaluate(args: argparse.Namespace) -> dict:
    cache = Path(args.cache_dir)
    right = cache / "right"
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = NumericMLP(int(checkpoint["input_dim"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model.to(device)
    dates = sorted(p.name.split("_", 1)[0] for p in right.glob("*_log_return.npy"))
    dates = list(dict.fromkeys(dates[: args.max_dates] if args.max_dates else dates))
    daily_ic, top_returns = [], []
    for date in dates:
        if not date_is_valid(right, date, args.max_zero_ratio):
            continue
        x, y = date_arrays(right, date)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(y), args.batch_size):
                xb = torch.from_numpy(x[start:start + args.batch_size]).to(device)
                scores.append(model(xb).cpu().numpy())
        score = np.concatenate(scores)
        corr = spearmanr(score, y).statistic
        if np.isfinite(corr):
            daily_ic.append(float(corr))
        k = min(args.top_k, len(y))
        top_returns.append(float(np.mean(y[np.argpartition(score, -k)[-k:]])))
        del x, y, score, scores
    result = {"dates": len(daily_ic), "avg_daily_ic": float(np.mean(daily_ic)) if daily_ic else None,
              "positive_ic_ratio": float(np.mean(np.asarray(daily_ic) > 0)) if daily_ic else None,
              "avg_top_return": float(np.mean(top_returns)) if top_returns else None,
              "device": str(device)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-dir", default="recall/top10_exploration/data/binary_cache_val_v9")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-dates", type=int, default=0)
    parser.add_argument("--max-zero-ratio", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    evaluate(parser.parse_args())
