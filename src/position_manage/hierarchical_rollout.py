"""Rollout records and reward aggregation for hierarchical PPO."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional
import hashlib, json
import numpy as np


def state_hash(value: Any) -> str:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class DailyTransition:
    decision_id: str
    trade_date: str
    state: Any
    high_action: Any
    high_log_prob: Any
    low_action: Any
    low_log_prob: Any
    reward: float
    next_state: Any
    terminated: bool = False
    option_id: str = ""
    option_step: int = 1
    option_duration: int = 5
    metadata: Dict[str, Any] = field(default_factory=dict)
    high_value: Optional[float] = None
    low_value: Optional[float] = None
    high_action_mask: Any = None
    low_action_mask: Any = None
    policy_version: str = ""


class HierarchicalRollout:
    def __init__(self, seed: int, gamma: float = 1.0, gae_lambda: float = .95):
        if seed < 0 or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("invalid rollout seed or discount parameters")
        self.seed, self.gamma, self.gae_lambda = seed, gamma, gae_lambda
        self.rng = np.random.default_rng(seed)
        self.transitions: List[DailyTransition] = []

    def add(self, transition: DailyTransition) -> None:
        if transition.reward != transition.reward or not np.isfinite(transition.reward):
            raise ValueError("reward must be finite")
        if transition.option_step < 1 or transition.option_duration < 1:
            raise ValueError("option step and duration must be positive")
        if transition.option_step > transition.option_duration:
            raise ValueError("option step cannot exceed declared duration")
        if self.transitions and transition.trade_date < self.transitions[-1].trade_date:
            raise ValueError("rollout transitions must be chronological")
        self.transitions.append(transition)

    def advantages(self, high_values: np.ndarray, low_values: np.ndarray,
                   low_last_value: float | None = None,
                   high_last_value: float | None = None):
        n = len(self.transitions)
        if n == 0:
            raise ValueError("cannot compute advantages for an empty rollout")
        if len(high_values) != n or len(low_values) != n:
            raise ValueError("critic values must align with transitions")
        if low_last_value is not None and not np.isfinite(low_last_value):
            raise ValueError("low_last_value must be finite")
        if high_last_value is not None and not np.isfinite(high_last_value):
            raise ValueError("high_last_value must be finite")
        if not np.isfinite(high_values).all() or not np.isfinite(low_values).all():
            raise ValueError("critic values must be finite")
        rewards = np.asarray([t.reward for t in self.transitions], dtype=np.float64)
        terminals = np.asarray([t.terminated for t in self.transitions], dtype=np.float64)
        low_adv = np.zeros(n); gae = 0.0
        for i in range(n-1, -1, -1):
            if terminals[i]:
                next_v = 0.0
            elif i == n-1:
                if low_last_value is None:
                    raise ValueError("non-terminal rollout boundary requires low_last_value")
                next_v = low_last_value
            else:
                next_v = low_values[i+1]
            delta = rewards[i] + self.gamma * next_v * (1-terminals[i]) - low_values[i]
            gae = delta + self.gamma*self.gae_lambda*(1-terminals[i])*gae
            low_adv[i] = gae
        # A high-level action receives one option return and bootstraps from
        # the value at the first state after the option, unless terminated.
        high_adv = np.zeros(n)
        groups: Dict[str, List[int]] = {}
        for i,t in enumerate(self.transitions):
            groups.setdefault(t.option_id or t.decision_id, []).append(i)
        for indices in groups.values():
            origin = indices[0]
            if indices != list(range(indices[0], indices[-1] + 1)):
                raise ValueError("an option id cannot reappear after another option starts")
            option = [self.transitions[i] for i in indices]
            expected_steps = option[0].option_duration
            if any(t.option_duration != expected_steps for t in option):
                raise ValueError("option duration differs within an option")
            if any(option[j].option_step != j + 1 for j in range(len(option))):
                raise ValueError("option steps must be contiguous and start at one")
            if len(indices) > expected_steps:
                raise ValueError("option contains more transitions than its duration")
            option_return = sum((self.gamma**j) * rewards[i]
                                for j, i in enumerate(indices))
            ended = any(self.transitions[i].terminated for i in indices)
            if not ended:
                next_index = indices[-1] + 1
                if next_index < n and self.transitions[next_index].option_id == self.transitions[origin].option_id:
                    raise ValueError("completed option id is reused by the next transition")
                if next_index < n:
                    bootstrap = high_values[next_index]
                else:
                    if high_last_value is None:
                        raise ValueError("non-terminal rollout boundary requires high_last_value")
                    bootstrap = high_last_value
                option_return += (self.gamma**len(indices)) * bootstrap
            high_adv[origin] = option_return - high_values[origin]
        return low_adv, high_adv

    def records(self) -> List[Dict[str, Any]]:
        out=[]
        for t in self.transitions:
            out.append({"decision_id":t.decision_id,"trade_date":t.trade_date,
                        "state":_jsonable(t.state),"next_state":_jsonable(t.next_state),
                        "high_action":_jsonable(t.high_action),
                        "high_log_prob":_jsonable(t.high_log_prob),
                        "low_action":_jsonable(t.low_action),
                        "low_log_prob":_jsonable(t.low_log_prob),
                        "high_action_mask":_jsonable(t.high_action_mask),
                        "low_action_mask":_jsonable(t.low_action_mask),
                        "high_value":t.high_value,"low_value":t.low_value,
                        "policy_version":t.policy_version,
                        "state_hash":state_hash(t.state),"next_state_hash":state_hash(t.next_state),
                        "reward":float(t.reward),"option_id":t.option_id,
                        "option_step":t.option_step,"option_duration":t.option_duration,
                        "rollout_seed":self.seed,"metadata":t.metadata})
        return out


def _jsonable(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    return value
