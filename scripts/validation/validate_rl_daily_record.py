"""Run the position-management daily-record contract validator."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "src" / "position_manage" / "daily_record_validation.py"
    runpy.run_path(str(target), run_name="__main__")
