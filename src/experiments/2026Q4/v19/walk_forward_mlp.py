"""Yearly expanding-window MLP training and strictly out-of-sample scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from build_model_feed import canonical_code
from streaming_mlp import NumericMLP, date_arrays, date_is_valid


def year_of(date: str) -> int:
    return int(date[:4])


def valid_dates(right: Path, dates: list[str], max_zero_ratio: float) -> list[str]:
    return [date for date in dates if date_is_valid(right, date, max_zero_ratio)]


def split_train_validation_dates(train_dates: list[str], test_year: int,
                                 embargo_days: int) -> tuple[list[str], list[str]]:
    validation_year = test_year - 1
    fitting = [date for date in train_dates if year_of(date) < validation_year]
    validation = [date for date in train_dates if year_of(date) == validation_year]
    if embargo_days > 0:
        fitting = fitting[:-embargo_days]
        validation = validation[:-embargo_days]
    return fitting, validation


def evaluate_loss(model: nn.Module, right: Path, dates: list[str], device: torch.device) -> float:
    losses = []
    model.eval()
    with torch.inference_mode():
        for date in dates:
            x, y = date_arrays(right, date)
            prediction = model(torch.from_numpy(x).to(device)).cpu().numpy()
            losses.append(float(np.mean(np.square(prediction - y))))
            del x, y, prediction
    return float(np.mean(losses)) if losses else float("inf")


def train_fold(train_right: Path, train_dates: list[str], validation_dates: list[str],
               args: argparse.Namespace, device: torch.device, checkpoint: Path) -> NumericMLP:
    first_x, _ = date_arrays(train_right, train_dates[0])
    model = NumericMLP(first_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best_loss = float("inf")
    stale = 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        for date in train_dates:
            features, labels = date_arrays(train_right, date)
            for start in range(0, len(labels), args.batch_size):
                x = torch.from_numpy(features[start:start + args.batch_size]).to(device)
                y = torch.from_numpy(labels[start:start + args.batch_size]).to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                    loss = nn.functional.huber_loss(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                del x, y, loss
            del features, labels
        validation_loss = evaluate_loss(model, train_right, validation_dates, device)
        history.append({"epoch": epoch + 1, "validation_loss": validation_loss})
        print(json.dumps({"epoch": epoch + 1, "validation_loss": validation_loss}, ensure_ascii=False))
        if validation_loss < best_loss:
            best_loss, stale = validation_loss, 0
            torch.save({"model": model.state_dict(), "input_dim": first_x.shape[1],
                        "train_dates": [train_dates[0], train_dates[-1]],
                        "validation_dates": [validation_dates[0], validation_dates[-1]],
                        "epoch": epoch + 1}, checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    saved = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved["model"])
    checkpoint.with_suffix(".history.json").write_text(
        json.dumps({"history": history, "best_epoch": saved["epoch"],
                    "best_validation_loss": best_loss}, indent=2), encoding="utf-8")
    return model


def write_fold_predictions(model: NumericMLP, test_right: Path, test_dates: list[str],
                           execution_cache: Path, execution_dates: list[str],
                           device: torch.device, output, batch_size: int) -> int:
    execution_index = {date: i for i, date in enumerate(execution_dates)}
    written = 0
    model.eval()
    with torch.inference_mode():
        for signal_date in test_dates:
            next_index = execution_index.get(signal_date, -1) + 1
            if next_index <= 0 or next_index >= len(execution_dates):
                continue
            trade_date = execution_dates[next_index]
            codes = json.loads((test_right / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
            x, _ = date_arrays(test_right, signal_date)
            predictions = []
            for start in range(0, len(x), batch_size):
                batch = torch.from_numpy(x[start:start + batch_size]).to(device)
                predictions.extend(model(batch).cpu().numpy().tolist())
                del batch
            market_codes = json.loads((execution_cache / f"{trade_date}_codes.json").read_text(encoding="utf-8"))
            positions = {canonical_code(code): i for i, code in enumerate(market_codes)}
            signal_codes = json.loads((execution_cache / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
            signal_positions = {canonical_code(code): i for i, code in enumerate(signal_codes)}
            signal_closes = np.load(execution_cache / "close" / f"{signal_date}.npy", mmap_mode="r")
            arrays = {field: np.load(execution_cache / field / f"{trade_date}.npy", mmap_mode="r")
                      for field in ("open", "close", "high", "low", "amount", "open_volume", "limit_up", "limit_down")}
            bars, joined_codes, scores = {}, [], []
            for code, score in zip(codes, predictions):
                index = positions.get(canonical_code(code))
                signal_index = signal_positions.get(canonical_code(code))
                if signal_index is None or not np.isfinite(score):
                    continue
                joined_codes.append(code)
                scores.append(float(score))
                reference_price = float(signal_closes[signal_index])
                if index is None:
                    bars[code] = {"open": reference_price, "close": reference_price,
                                  "high": reference_price, "low": reference_price,
                                  "volume": 0, "amount": 0.0, "suspended": True,
                                  "reference_price": reference_price}
                    continue
                open_price = float(arrays["open"][index])
                close_price = float(arrays["close"][index])
                upper, lower = float(arrays["limit_up"][index]), float(arrays["limit_down"][index])
                high, low = float(arrays["high"][index]), float(arrays["low"][index])
                bars[code] = {"open": open_price, "close": close_price, "high": high, "low": low,
                              "volume": int(arrays["open_volume"][index]),
                              "amount": float(arrays["amount"][index]),
                              "limit_up": upper or None, "limit_down": lower or None,
                              "buy_queue_empty": bool(lower and open_price <= lower),
                              "sell_queue_empty": bool(upper and open_price >= upper),
                              "reference_price": reference_price}
            output.write(json.dumps({"date": trade_date, "signal_date": signal_date,
                                     "codes": joined_codes, "scores": scores, "bars": bars}) + "\n")
            written += 1
            del x, predictions, arrays, bars
    return written


def main(args: argparse.Namespace) -> None:
    train_right = Path(args.train_cache) / "right"
    validation_right = train_right
    external_val_right = Path(args.val_cache) / "right"
    execution_cache = Path(args.execution_cache)
    execution_dates = json.loads((execution_cache / "dates.json").read_text(encoding="utf-8"))
    train_dates = sorted(p.name[:8] for p in train_right.glob("*_log_return.npy"))
    test_sources = {date: train_right for date in train_dates}
    test_sources.update({p.name[:8]: external_val_right for p in external_val_right.glob("*_log_return.npy")})
    years = range(args.start_year, args.end_year + 1)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint_root = Path(args.checkpoint_dir)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    total = 0
    fold_reports = []
    with output_path.open("w", encoding="utf-8") as output:
        for test_year in years:
            test_dates = sorted(date for date in test_sources if year_of(date) == test_year
                                and date in execution_dates)
            fitting_dates, validation_dates = split_train_validation_dates(
                train_dates, test_year, args.embargo_days)
            if len(validation_dates) <= args.embargo_days or not fitting_dates or not test_dates:
                print(json.dumps({"skip_year": test_year, "reason": "insufficient chronological history"}))
                continue
            fitting_dates = valid_dates(train_right, fitting_dates, args.max_zero_ratio)
            validation_dates = valid_dates(validation_right, validation_dates, args.max_zero_ratio)
            if not fitting_dates or not validation_dates:
                print(json.dumps({"skip_year": test_year, "reason": "no valid train/validation dates"}))
                continue
            fold_checkpoint = checkpoint_root / f"best_{test_year}.pt"
            print(json.dumps({"test_year": test_year, "train_start": fitting_dates[0],
                              "train_end": fitting_dates[-1], "validation_start": validation_dates[0],
                              "validation_end": validation_dates[-1], "test_days": len(test_dates)}, ensure_ascii=False))
            model = train_fold(train_right, fitting_dates, validation_dates, args, device, fold_checkpoint)
            fold_reports.append({"test_year": test_year, "train_start": fitting_dates[0],
                                "train_end": fitting_dates[-1], "validation_start": validation_dates[0],
                                "validation_end": validation_dates[-1], "test_days": len(test_dates),
                                "checkpoint": str(fold_checkpoint)})
            source_by_year = {year_of(date): source for date, source in test_sources.items()}
            test_right = source_by_year[test_year]
            total += write_fold_predictions(model, test_right, test_dates, execution_cache,
                                            execution_dates, device, output, args.batch_size)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    output_path.with_suffix(".folds.json").write_text(
        json.dumps({"folds": fold_reports, "prediction_days": total}, indent=2), encoding="utf-8")
    print(json.dumps({"prediction_days": total, "output": str(output_path)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", default="recall/top10_exploration/data/binary_cache_train_v9")
    parser.add_argument("--val-cache", default="recall/top10_exploration/data/binary_cache_val_v9")
    parser.add_argument("--execution-cache", required=True)
    parser.add_argument("--output", default="artifacts/outputs/v19_walk_forward_predictions.jsonl")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints/v19_walk_forward")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--embargo-days", type=int, default=10)
    parser.add_argument("--max-zero-ratio", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
