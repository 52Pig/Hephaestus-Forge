"""Rebuild walk-forward predictions from saved yearly checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from streaming_mlp import NumericMLP
from walk_forward_mlp import write_fold_predictions


def main(args: argparse.Namespace) -> None:
    train_right = Path(args.train_cache) / "right"
    external_right = Path(args.val_cache) / "right"
    execution = Path(args.execution_cache)
    execution_dates = json.loads((execution / "dates.json").read_text(encoding="utf-8"))
    train_dates = sorted(p.name[:8] for p in train_right.glob("*_log_return.npy"))
    val_dates = sorted(p.name[:8] for p in external_right.glob("*_log_return.npy"))
    test_sources = {date: train_right for date in train_dates}
    test_sources.update({date: external_right for date in val_dates})
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as stream:
        for year in range(args.start_year, args.end_year + 1):
            checkpoint_path = Path(args.checkpoint_dir) / f"best_{year}.pt"
            if not checkpoint_path.exists():
                raise FileNotFoundError(checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model = NumericMLP(int(checkpoint["input_dim"])).to(device)
            model.load_state_dict(checkpoint["model"])
            source = next(right for date, right in test_sources.items() if int(date[:4]) == year)
            dates = sorted(date for date in test_sources if int(date[:4]) == year
                           and date in execution_dates)
            written = write_fold_predictions(model, source, dates, execution,
                                             execution_dates, device, stream, args.batch_size)
            count += written
            print(json.dumps({"year": year, "prediction_days": written}, ensure_ascii=False))
            del model, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(json.dumps({"prediction_days": count, "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", default="recall/top10_exploration/data/binary_cache_train_v9")
    parser.add_argument("--val-cache", default="recall/top10_exploration/data/binary_cache_val_v9")
    parser.add_argument("--execution-cache", required=True)
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints/v19_walk_forward_strict")
    parser.add_argument("--output", default="artifacts/outputs/v19_walk_forward_predictions_strict.jsonl")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
