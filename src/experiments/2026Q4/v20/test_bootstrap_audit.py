import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bootstrap_audit import bootstrap


def test_bootstrap_is_reproducible(tmp_path):
    path = tmp_path / "monthly.csv"
    path.write_text("period,return\n" + "".join(f"202{i:02d},{i/1000}\n" for i in range(1, 13)), encoding="utf-8")
    first = bootstrap(path, iterations=20, block_size=2, seed=7)
    second = bootstrap(path, iterations=20, block_size=2, seed=7)
    assert first == second
