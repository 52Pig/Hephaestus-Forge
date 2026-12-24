import pytest

pytest.importorskip("torch")

from scripts.inference.benchmark_hierarchical_inference import run_benchmark


def test_small_inference_benchmark_reports_expected_stages():
    result = run_benchmark(candidate_count=8, additional_holdings=4,
                           warmup_runs=0, measured_runs=1, seed=83)
    assert result["acceptance_status"] == "NOT_EVALUATED"
    assert result["sample"]["union_symbols"] == 12
    assert result["sample"]["candidate_symbols"] == 8
    assert result["sample"]["additional_current_holdings"] == 4
    assert result["latency"]["end_to_end_snapshot_to_targets"]["p95_ms"] >= 0
    assert result["process_peak_rss_bytes"] >= 0
