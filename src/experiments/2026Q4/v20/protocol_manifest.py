"""Canonical backtest protocol and deterministic configuration fingerprint."""
from __future__ import annotations

import hashlib
import json


PROTOCOL = {
    "signal": "T_close",
    "execution": "T_plus_1_open",
    "top_k": 30,
    "rebalance_every": 10,
    "max_turnover": 0.5,
    "keep_rank": 30,
    "minimum_days": 0,
    "participation": 0.1,
    "commission_rate": 0.0003,
    "stamp_tax_rate": 0.0005,
    "transfer_rate": 0.00001,
    "initial_cash": 1_000_000.0,
}


def fingerprint(protocol: dict | None = None) -> str:
    payload = json.dumps(protocol or PROTOCOL, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def manifest() -> dict:
    return {"protocol": PROTOCOL, "fingerprint": fingerprint()}
