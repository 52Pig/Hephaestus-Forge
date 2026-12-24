"""Small numeric baseline with bounded CPU/GPU memory usage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


FEATURES = ("price_slope", "volume_slope", "momentum", "volume_feat",
            "return_seq", "volume_seq", "tech_scalars")


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = labels == 1
    negatives = labels == 0
    if not positives.any() or not negatives.any():
        return float("nan")
    positive_count = int(positives.sum())
    negative_count = int(negatives.sum())
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[positives].sum() - positive_count * (positive_count + 1) / 2)
                 / (positive_count * negative_count))


def validation_auc(model: nn.Module, cache: Path, device: torch.device,
                   max_dates: int) -> float:
    right = cache / "right"
    dates = sorted(p.name.split("_", 1)[0] for p in right.glob("*_log_return.npy"))[:max_dates]
    scores, labels = [], []
    model.eval()
    with torch.inference_mode():
        for date in dates:
            x, y = date_arrays(right, date)
            pred = model(torch.from_numpy(x).to(device)).detach().cpu().numpy()
            scores.extend(pred.tolist())
            labels.extend((y > 0).astype(np.int8).tolist())
            del x, y, pred
    return _binary_auc(np.asarray(labels), np.asarray(scores))


def validation_metrics(model: nn.Module, cache: Path, device: torch.device,
                       max_dates: int, top_n: int = 10) -> dict[str, float]:
    right = cache / "right"
    dates = sorted(p.name.split("_", 1)[0] for p in right.glob("*_log_return.npy"))[:max_dates]
    losses, ics, positive_ics, top_returns = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for date in dates:
            x, y = date_arrays(right, date)
            pred = model(torch.from_numpy(x).to(device)).detach().cpu().numpy()
            losses.append(float(np.mean((pred - y) ** 2)))
            if len(pred) > 1 and np.std(pred) > 0 and np.std(y) > 0:
                ic = float(np.corrcoef(pred, y)[0, 1])
                ics.append(ic)
                positive_ics.append(float(ic > 0))
            count = min(top_n, len(pred))
            if count:
                top_returns.append(float(np.mean(y[np.argsort(pred)[-count:]])))
            del x, y, pred
    return {"validation_loss": float(np.mean(losses)) if losses else float("nan"),
            "ic": float(np.mean(ics)) if ics else float("nan"),
            "positive_ic_ratio": float(np.mean(positive_ics)) if positive_ics else float("nan"),
            "top_n_return": float(np.mean(top_returns)) if top_returns else float("nan")}


class NumericMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.LayerNorm(128),
                                 nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def date_arrays(right: Path, date: str) -> tuple[np.ndarray, np.ndarray]:
    chunks = []
    for name in FEATURES:
        arr = np.asarray(np.load(right / f"{date}_{name}.npy", mmap_mode="r"), dtype=np.float32)
        chunks.append(arr.reshape(len(arr), -1))
    x = np.nan_to_num(np.concatenate(chunks, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(np.load(right / f"{date}_log_return.npy", mmap_mode="r"), dtype=np.float32)
    return x, np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def date_is_valid(right: Path, date: str, max_zero_ratio: float) -> bool:
    """Reject dates whose dynamic history is mostly padding/zero values."""
    for name in ("momentum", "volume_feat", "return_seq", "volume_seq", "tech_scalars"):
        arr = np.asarray(np.load(right / f"{date}_{name}.npy", mmap_mode="r"))
        sample = arr[: min(len(arr), 2048)]
        if float(np.mean(sample == 0)) > max_zero_ratio:
            return False
    return True


def train(args: argparse.Namespace) -> None:
    cache = Path(args.cache_dir)
    right = cache / "right"
    dates = sorted(p.name.split("_", 1)[0] for p in right.glob("*_log_return.npy"))
    dates = list(dict.fromkeys(dates[: args.max_dates] if args.max_dates else dates))
    dates = [d for d in dates if date_is_valid(right, d, args.max_zero_ratio)]
    if not dates:
        raise FileNotFoundError(f"no log_return arrays under {right}")
    first_x, _ = date_arrays(right, dates[0])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = NumericMLP(first_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.csv"
    if not history_path.exists():
        history_path.write_text("step,loss,validation_loss,validation_auc,ic,positive_ic_ratio,top_n_return,learning_rate,peak_gpu_gb\n", encoding="utf-8")
    best_validation_loss = float("inf")
    stale_epochs = 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for date in dates:
            x, y = date_arrays(right, date)
            order = np.arange(len(y))
            if args.shuffle:
                np.random.default_rng(args.seed + epoch).shuffle(order)
            for start in range(0, len(order), args.batch_size):
                idx = order[start:start + args.batch_size]
                xb = torch.from_numpy(x[idx]).to(device, non_blocking=True)
                yb = torch.from_numpy(y[idx]).to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                    loss = nn.functional.huber_loss(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach().cpu()))
                del xb, yb, loss
            del x, y
        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1, "dates": dates, "input_dim": first_x.shape[1]}
        torch.save(ckpt, output / "latest.pt")
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 1024**3
            torch.cuda.reset_peak_memory_stats(device)
        else:
            peak = 0.0
        mean_loss = float(np.mean(losses))
        metrics = validation_metrics(model, Path(args.val_cache), device, args.val_max_dates) if args.val_cache else {}
        val_auc = validation_auc(model, Path(args.val_cache), device, args.val_max_dates) if args.val_cache else float("nan")
        with history_path.open("a", encoding="utf-8") as history:
            auc_text = "" if np.isnan(val_auc) else f"{val_auc:.10g}"
            learning_rate = optimizer.param_groups[0]["lr"]
            def fmt(name: str) -> str:
                value = metrics.get(name, float("nan"))
                return "" if np.isnan(value) else f"{value:.10g}"
            history.write(f"{epoch + 1},{mean_loss:.10g},{fmt('validation_loss')},{auc_text},"
                          f"{fmt('ic')},{fmt('positive_ic_ratio')},{fmt('top_n_return')},"
                          f"{learning_rate:.10g},{peak:.6f}\n")
        current_validation_loss = metrics.get("validation_loss", float("nan"))
        if np.isfinite(current_validation_loss) and current_validation_loss < best_validation_loss:
            best_validation_loss = current_validation_loss
            stale_epochs = 0
            torch.save(ckpt, output / "best.pt")
        else:
            stale_epochs += 1
        print(json.dumps({"epoch": epoch + 1, "loss": mean_loss,
                          "validation_loss": current_validation_loss,
                          "best_validation_loss": best_validation_loss,
                          "device": str(device), "peak_gpu_gb": peak}, ensure_ascii=False))
        if args.early_stopping_patience > 0 and stale_epochs >= args.early_stopping_patience:
            break
    try:
        from plot_curves import plot_training
        plot_training(history_path, output / "training_curves.png")
    except ImportError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="recall/top10_exploration/data/binary_cache_train_v9")
    parser.add_argument("--output-dir", default="artifacts/outputs/v19_streaming_mlp")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-dates", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-zero-ratio", type=float, default=0.5)
    parser.add_argument("--val-cache", default="", help="optional validation cache for streamed AUC")
    parser.add_argument("--val-max-dates", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    train(parser.parse_args())
