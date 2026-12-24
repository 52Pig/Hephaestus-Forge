import time

from src.training.resource_monitor import snapshot_dict


def test_snapshot_is_json_serializable():
    result = snapshot_dict(time.monotonic())
    assert set(result) == {"elapsed_seconds", "rss_mb", "gpu_allocated_mb",
                           "gpu_reserved_mb", "gpu_peak_mb"}
    assert result["elapsed_seconds"] >= 0
