"""Plot V19 training and backtest curves without retaining large arrays."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_backtest(csv_path: Path, output: Path,
                  title: str = "V19 A-share Backtest: NAV, Return and Drawdown") -> None:
    dates, values, initial_cash = [], [], None
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            dates.append(row["date"])
            values.append(float(row["value"]))
            if "initial_cash" in row:
                initial_cash = float(row["initial_cash"])
    initial = initial_cash or values[0]
    peaks = []
    peak = initial
    for value in values:
        peak = max(peak, value)
        peaks.append(peak)
    returns = [(value / initial - 1.0) * 100.0 for value in values]
    drawdowns = [(value / high - 1.0) * 100.0 for value, high in zip(values, peaks)]
    max_drawdown = min(drawdowns) if drawdowns else 0.0
    x = list(range(len(dates)))
    tick_step = max(1, math.ceil(len(dates) / 12))
    ticks = list(range(0, len(dates), tick_step))
    if dates and len(dates) - 1 - ticks[-1] >= max(2, tick_step // 2):
        ticks.append(len(dates) - 1)
    tick_labels = [f"{dates[i][:4]}-{dates[i][4:6]}" for i in ticks]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(x, values, color="#1976d2", linewidth=1.8, label="Portfolio NAV")
    axes[0].set_title(title)
    axes[0].set_ylabel("NAV")
    axes[0].legend(loc="upper left")
    axes[1].plot(x, returns, color="#388e3c", linewidth=1.5, label="Cumulative return")
    axes[1].axhline(0, color="#777", linewidth=0.8)
    axes[1].set_ylabel("Return (%)")
    axes[1].legend(loc="upper left")
    axes[2].fill_between(x, drawdowns, 0, color="#d32f2f", alpha=0.25)
    axes[2].plot(x, drawdowns, color="#d32f2f", linewidth=1.3,
                 label=f"Drawdown (max {max_drawdown:.2f}%)")
    axes[2].set_ylabel("Drawdown (%)")
    axes[2].legend(loc="lower left")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, rotation=0, ha="center")
    axes[2].set_xlabel("Date")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_training(history_csv: Path, output: Path) -> None:
    rows = list(csv.DictReader(history_csv.open(encoding="utf-8", newline="")))
    steps = [int(row["step"]) for row in rows]
    losses = [float(row["loss"]) for row in rows]
    val_loss = [float(row["validation_loss"]) for row in rows if row.get("validation_loss")]
    auc = [float(row["validation_auc"]) for row in rows if row.get("validation_auc")]
    ic = [float(row["ic"]) for row in rows if row.get("ic")]
    positive_ic = [float(row["positive_ic_ratio"]) for row in rows if row.get("positive_ic_ratio")]
    top_return = [float(row["top_n_return"]) for row in rows if row.get("top_n_return")]
    learning_rates = [float(row["learning_rate"]) for row in rows if row.get("learning_rate")]
    peak_gpu = [float(row["peak_gpu_gb"]) for row in rows if row.get("peak_gpu_gb")]
    panel_count = 1 + bool(val_loss or auc or ic or positive_ic or top_return) + bool(learning_rates or peak_gpu)
    fig, axes = plt.subplots(panel_count, 1, figsize=(11, 3.2 * panel_count), squeeze=False)
    axes[0, 0].plot(steps, losses, color="#d32f2f", linewidth=1.2, marker="o", label="training loss")
    if val_loss:
        axes[0, 0].plot(steps[-len(val_loss):], val_loss, color="#ff9800", linewidth=1.2, label="validation loss")
        axes[0, 0].legend()
    axes[0, 0].set_title("Training loss by step")
    axes[0, 0].set_xlabel("step")
    axes[0, 0].grid(alpha=0.25)
    panel = 1
    if val_loss or auc or ic or positive_ic or top_return:
        if auc:
            axes[panel, 0].plot(steps[-len(auc):], auc, label="AUC", marker="o")
        if ic:
            axes[panel, 0].plot(steps[-len(ic):], ic, label="IC", marker="o")
        if positive_ic:
            axes[panel, 0].plot(steps[-len(positive_ic):], positive_ic, label="positive IC ratio", marker="o")
        if top_return:
            axes[panel, 0].plot(steps[-len(top_return):], top_return, label="Top-N return", marker="o")
        axes[panel, 0].set_title("Validation ranking metrics")
        axes[panel, 0].set_ylabel("metric")
        axes[panel, 0].legend()
        axes[panel, 0].grid(alpha=0.25)
        panel += 1
    if learning_rates or peak_gpu:
        if learning_rates:
            axes[panel, 0].plot(steps[-len(learning_rates):], learning_rates, label="learning rate")
        if peak_gpu:
            axes[panel, 0].plot(steps[-len(peak_gpu):], peak_gpu, label="peak GPU GB")
        axes[panel, 0].set_title("Training resources")
        axes[panel, 0].set_xlabel("step")
        axes[panel, 0].legend()
        axes[panel, 0].grid(alpha=0.25)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_period_returns(yearly: dict[str, float], monthly: dict[str, float], output: Path) -> None:
    panel_count = 1 + bool(monthly)
    fig, axes = plt.subplots(panel_count, 1, figsize=(12, 3.6 * panel_count), squeeze=False)
    panels = [(axes[0, 0], yearly, "Annual returns", "year")]
    if monthly:
        panels.append((axes[1, 0], monthly, "Monthly returns", "month"))
    for ax, data, title, xlabel in panels:
        labels = list(sorted(data))
        values = [100.0 * data[key] for key in labels]
        colors = ["#2e7d32" if value >= 0 else "#c62828" for value in values]
        bars = ax.bar(labels, values, color=colors, width=0.72)
        ax.axhline(0, color="#555", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Return (%)")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            offset = 3 if value >= 0 else -11
            ax.annotate(f"{value:.1f}%", (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, offset), textcoords="offset points", ha="center",
                        va="bottom" if value >= 0 else "top", fontsize=8)
        if len(labels) > 15:
            ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
