"""Reproducible training checkpoint and validation-selection utilities."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


REQUIRED_METADATA = {
    "policy_version", "data_manifest_hash", "feature_manifest_hash",
    "risk_budget_version", "seed", "train_period", "validation_period",
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def save_checkpoint(path: str | Path, policy: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    metadata: Mapping[str, Any], training_state: Mapping[str, Any] | None = None) -> Path:
    """Atomically save all state needed to resume a registered run."""
    missing = REQUIRED_METADATA.difference(metadata)
    if missing:
        raise ValueError(f"checkpoint metadata missing: {sorted(missing)}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_schema": "1.0.0",
        "metadata": _jsonable(dict(metadata)),
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": _jsonable(dict(training_state or {})),
        "rng_state": _rng_state(),
    }
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, target)
    return target


def load_checkpoint(path: str | Path, policy: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    expected: Mapping[str, Any] | None = None,
                    restore_rng: bool = False,
                    map_location: str = "cpu") -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("checkpoint_schema") != "1.0.0":
        raise ValueError("unsupported checkpoint schema")
    metadata = payload.get("metadata", {})
    missing = REQUIRED_METADATA.difference(metadata)
    if missing:
        raise ValueError(f"checkpoint metadata missing: {sorted(missing)}")
    for key, value in (expected or {}).items():
        if metadata.get(key) != value:
            raise ValueError(f"checkpoint metadata mismatch: {key}")
    policy.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        random.setstate(payload["rng_state"]["python"])
        np.random.set_state(payload["rng_state"]["numpy"])
        torch.set_rng_state(payload["rng_state"]["torch"])
        if torch.cuda.is_available() and payload["rng_state"]["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(payload["rng_state"]["torch_cuda"])
    return payload


def select_validation_checkpoint(records: Sequence[Mapping[str, Any]],
                                max_drawdown: float = 0.15,
                                max_volatility: float = 0.15) -> Mapping[str, Any]:
    """Select only from risk-eligible validation records using frozen ties."""
    eligible = [r for r in records if r.get("validation_net_cagr") is not None
                and r.get("validation_max_drawdown", float("inf")) <= max_drawdown
                and r.get("validation_annualized_volatility", float("inf")) <= max_volatility]
    if not eligible:
        raise ValueError("no validation checkpoint satisfies frozen risk limits")
    return max(eligible, key=lambda r: (r["validation_net_cagr"],
                                        -r.get("validation_max_drawdown", float("inf")),
                                        -r.get("validation_filled_turnover", float("inf")),
                                        -int(r["seed"])))

