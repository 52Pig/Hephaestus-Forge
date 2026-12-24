"""Assemble the auditable V20 final experiment report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from acceptance_report import evaluate
from reproducibility_audit import _load
from state_audit import audit_report


def assemble(normal: Path, stress: Path, folds: Path, output: Path) -> dict:
    normal_summary = _load(normal)
    stress_summary = _load(stress)
    fold_payload = json.loads(folds.read_text(encoding="utf-8"))
    result = {
        "version": "V20",
        "data_source": "D:/tool/dataset/source_data/quant_data",
        "execution_cache": "artifacts/outputs/v19_execution_cache_2017_2025",
        "future_information_contract": {
            "signal_at": "T_close",
            "execution_at": "T_plus_1_open",
            "purge_embargo_days": 10,
            "labels": "future_only_and_masked",
        },
        "normal": normal_summary,
        "stress": stress_summary,
        "folds": fold_payload.get("folds", []),
        "state_audit": {
            "normal": audit_report(normal),
            "stress": audit_report(stress),
        },
        "acceptance": {
            "normal": evaluate(normal_summary),
            "stress": evaluate(stress_summary),
        },
        "go_live": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--stress", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(assemble(args.normal, args.stress, args.folds, args.output),
                     ensure_ascii=False, indent=2))
