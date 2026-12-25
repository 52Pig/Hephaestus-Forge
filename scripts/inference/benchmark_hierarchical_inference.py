"""Measure hierarchical policy latency on a synthetic candidate/holding union.

This is an engineering benchmark, not a strategy-performance test. Run on the
declared Hermes host before interpreting runtime acceptance thresholds.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.environment.rl_execution_adapter import ExecutionConfig, Instrument, RLExecutionAdapter
from src.position_manage.models.hierarchical_rl.hierarchical_policy import HierarchicalPolicy


@dataclass
class SyntheticSnapshot:
    symbols: List[str]
    market: torch.Tensor
    account: torch.Tensor
    candidate_features: torch.Tensor
    instruments: Dict[str, Instrument]


def _percentile_summary(samples_ms: List[float]) -> Dict[str, float]:
    values = np.asarray(samples_ms, dtype=np.float64)
    return {"p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(values.mean())}


def _rss_bytes() -> int:
    try:
        import psutil  # type: ignore
        return int(psutil.Process().memory_info().rss)
    except Exception:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                     ctypes.byref(counters), counters.cb)
            return int(counters.WorkingSetSize)
    return 0


class _PeakMemory:
    def __init__(self, interval_seconds: float = .01):
        self.interval_seconds = interval_seconds
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, _rss_bytes())
            self._stop.wait(self.interval_seconds)

    def __enter__(self):
        self.peak = _rss_bytes()
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())


def _measure(fn: Callable[[], object], warmup_runs: int,
             measured_runs: int) -> Dict[str, float]:
    for _ in range(warmup_runs):
        fn()
    times = []
    for _ in range(measured_runs):
        start = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    return _percentile_summary(times)


def run_benchmark(*, candidate_count: int = 5000,
                  additional_holdings: int = 5000,
                  warmup_runs: int = 20, measured_runs: int = 200,
                  seed: int = 20261108, device: str = "cpu",
                  host_identity: str | None = None) -> Dict[str, object]:
    if candidate_count <= 0 or additional_holdings < 0:
        raise ValueError("candidate_count must be positive and holdings cannot be negative")
    if warmup_runs < 0 or measured_runs <= 0:
        raise ValueError("warmup_runs must be non-negative and measured_runs positive")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    rng = np.random.default_rng(seed)
    feature_dim, market_dim, account_dim, hidden_dim = 16, 32, 16, 64
    candidate_source = rng.normal(size=(candidate_count, feature_dim)).astype(np.float32)
    holdings_source = rng.normal(size=(additional_holdings, feature_dim)).astype(np.float32)
    market_source = rng.normal(size=(market_dim,)).astype(np.float32)
    account_source = rng.normal(size=(account_dim,)).astype(np.float32)
    candidate_symbols = [f"C{i:06d}.SH" for i in range(candidate_count)]
    holding_symbols = [f"H{i:06d}.SH" for i in range(additional_holdings)]
    symbols = candidate_symbols + holding_symbols
    total_symbols = len(symbols)
    if len(set(symbols)) != total_symbols:
        raise RuntimeError("synthetic candidate/holding union contains duplicate symbols")

    instruments = {
        symbol: Instrument(symbol, float(rng.uniform(5, 100)), 5_000_000.0,
                           f"industry-{i % 30}")
        for i, symbol in enumerate(symbols)
    }
    adapter = RLExecutionAdapter(config=ExecutionConfig())
    policy = HierarchicalPolicy(market_dim, account_dim, feature_dim,
                                hidden_dim=hidden_dim).to(torch_device).eval()

    def build_snapshot() -> SyntheticSnapshot:
        features = np.concatenate((candidate_source, holdings_source), axis=0)
        market = torch.from_numpy(market_source.copy()).to(torch_device)
        account = torch.from_numpy(account_source.copy()).to(torch_device)
        candidates = torch.from_numpy(features).to(torch_device)
        return SyntheticSnapshot(symbols, market, account, candidates, instruments)

    def validate_snapshot(snapshot: SyntheticSnapshot) -> None:
        if snapshot.candidate_features.shape != (total_symbols, feature_dim):
            raise ValueError("snapshot dimensions do not match candidate/holding union")
        if len(snapshot.symbols) != total_symbols or len(set(snapshot.symbols)) != total_symbols:
            raise ValueError("snapshot symbol union is incomplete or duplicated")
        if not torch.isfinite(snapshot.candidate_features).all():
            raise ValueError("snapshot contains non-finite features")

    with torch.inference_mode():
        initial = build_snapshot()
        validate_snapshot(initial)
        state = policy.encode(initial.market.unsqueeze(0),
                              initial.account.unsqueeze(0)).squeeze(0)
        high = policy.sample_high(state, initial.candidate_features,
                                  deterministic=False)
        # The synthetic benchmark stresses a 5,000-name LONG pool plus old
        # holdings in the union, independent of randomly initialized logits.
        eligible = torch.zeros(total_symbols, dtype=torch.bool, device=torch_device)
        eligible[:candidate_count] = True
        low = policy.sample_low(state, initial.candidate_features, eligible,
                                max_exposure=.80, single_cap=.08,
                                deterministic=False)
        raw = {symbol: float(weight) for symbol, weight in zip(symbols, low.weights)
               if float(weight) > 0.0}

    def snapshot_stage():
        snapshot = build_snapshot()
        validate_snapshot(snapshot)
        return snapshot

    def high_actor_stage():
        snapshot = initial
        state_now = policy.encode(snapshot.market.unsqueeze(0),
                                  snapshot.account.unsqueeze(0)).squeeze(0)
        return policy.sample_high(state_now, snapshot.candidate_features,
                                  deterministic=False)

    def low_actor_stage():
        state_now = policy.encode(initial.market.unsqueeze(0),
                                  initial.account.unsqueeze(0)).squeeze(0)
        return policy.sample_low(state_now, initial.candidate_features, eligible,
                                 max_exposure=.80, single_cap=.08,
                                 deterministic=False)

    def project_and_quantize():
        projected = adapter.project(raw, instruments, nav=100_000.0)
        targets = adapter.target_shares(projected, instruments, nav=100_000.0)
        if sum(projected.values()) > .8000001:
            raise ValueError("projected exposure exceeds the configured limit")
        return targets

    def end_to_end():
        snapshot = snapshot_stage()
        state_now = policy.encode(snapshot.market.unsqueeze(0),
                                  snapshot.account.unsqueeze(0)).squeeze(0)
        policy.sample_high(state_now, snapshot.candidate_features,
                           deterministic=False)
        allocation = policy.sample_low(state_now, snapshot.candidate_features,
                                       eligible, max_exposure=.80,
                                       single_cap=.08, deterministic=False)
        raw_weights = {symbol: float(weight)
                       for symbol, weight in zip(snapshot.symbols, allocation.weights)
                       if float(weight) > 0.0}
        projected = adapter.project(raw_weights, snapshot.instruments,
                                    nav=100_000.0)
        targets = adapter.target_shares(projected, snapshot.instruments,
                                        nav=100_000.0)
        return targets

    with _PeakMemory() as memory:
        with torch.inference_mode():
            measurements = {
                "feature_snapshot_build_and_validation": _measure(
                    snapshot_stage, warmup_runs, measured_runs),
                "high_actor": _measure(high_actor_stage, warmup_runs,
                                       measured_runs),
                "low_actor": _measure(low_actor_stage, warmup_runs,
                                      measured_runs),
                "target_projection_and_lot_quantization": _measure(
                    project_and_quantize, warmup_runs, measured_runs),
                "end_to_end_snapshot_to_targets": _measure(
                    end_to_end, warmup_runs, measured_runs),
            }

    policy_p95 = float(measurements["high_actor"]["p95_ms"] +
                       measurements["low_actor"]["p95_ms"])
    return {
        "benchmark_type": "synthetic_engineering_latency_only",
        "acceptance_status": "NOT_EVALUATED",
        "host_identity": host_identity or socket.gethostname(),
        "host": {"platform": platform.platform(),
                 "cpu": platform.processor() or "unknown",
                 "logical_cpu_count": os.cpu_count(),
                 "device": str(torch_device),
                 "python_version": platform.python_version(),
                 "torch_version": torch.__version__,
                 "numpy_version": np.__version__},
        "sample": {"candidate_symbols": candidate_count,
                   "additional_current_holdings": additional_holdings,
                   "union_symbols": total_symbols,
                   "warmup_runs": warmup_runs,
                   "measured_runs": measured_runs,
                   "seed": seed},
        "latency": measurements,
        "policy_inference_high_plus_low_p95_ms": policy_p95,
        "process_peak_rss_bytes": memory.peak,
        "note": "Synthetic latency only; run on the declared Hermes host with production snapshot, decoder and broker-adapter integration before acceptance.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-count", type=int, default=5000)
    parser.add_argument("--additional-holdings", type=int, default=5000)
    parser.add_argument("--warmup-runs", type=int, default=20)
    parser.add_argument("--measured-runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host-identity", default=socket.gethostname())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_benchmark(candidate_count=args.candidate_count,
                           additional_holdings=args.additional_holdings,
                           warmup_runs=args.warmup_runs,
                           measured_runs=args.measured_runs,
                           seed=args.seed, device=args.device,
                           host_identity=args.host_identity)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
