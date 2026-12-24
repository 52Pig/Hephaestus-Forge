"""Low-overhead CPU/GPU resource snapshots for bounded training runs."""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ResourceSnapshot:
    elapsed_seconds: float
    rss_mb: float | None
    gpu_allocated_mb: float | None
    gpu_reserved_mb: float | None
    gpu_peak_mb: float | None


def snapshot(start_time: float | None = None) -> ResourceSnapshot:
    rss = None
    try:
        import psutil
        rss = psutil.Process(os.getpid()).memory_info().rss / 1024**2
    except (ImportError, OSError):
        pass
    allocated = reserved = peak = None
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            peak = torch.cuda.max_memory_allocated() / 1024**2
    except (ImportError, RuntimeError):
        pass
    return ResourceSnapshot(time.monotonic() - (start_time or time.monotonic()),
                            rss, allocated, reserved, peak)


def snapshot_dict(start_time: float | None = None) -> dict:
    """Return a JSON-serializable resource snapshot."""
    return asdict(snapshot(start_time))
