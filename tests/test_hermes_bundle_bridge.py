"""Cross-workspace synthetic integration; never connects to a real account."""
from pathlib import Path
import os

import pytest
import torch

from src.inference.hierarchical_bundle import BundleError, export_hierarchical_bundle
from src.position_manage.models.hierarchical_rl.hierarchical_policy import HierarchicalPolicy


def test_real_bundle_to_hermes_orders_and_t1(tmp_path, monkeypatch):
    hermes = Path(os.environ.get("HERMES_ROOT", str(Path(__file__).resolve().parents[2] / "Hermes")))
    if not (hermes / "execution" / "hierarchical_policy_adapter.py").is_file():
        pytest.skip("Hermes workspace not available; set HERMES_ROOT")
    monkeypatch.syspath_prepend(str(hermes))
    from execution.account_protocol import AccountSnapshot, PositionSnapshot
    from execution.hierarchical_policy_adapter import ForgeBundlePolicy, HierarchicalPolicyAdapter
    from execution.portfolio_pipeline import DecisionCycle, RebalancePlanner, StrategyCandidate
    from execution.multi_gateway import PaperGateway
    from execution.order_protocol import OrderManager, SQLiteOrderStore, OrderStatus, ExecutionGateClosed

    policy = HierarchicalPolicy(4, 3, 3, hidden_dim=8)
    with torch.no_grad():
        policy.high_actor.weight.zero_()
        policy.high_actor.bias.zero_()
        policy.high_actor.weight[:, -3:] = torch.eye(3) * 10
        policy.low_gate.weight.zero_()
        policy.low_gate.bias.fill_(10)
    path = export_hierarchical_bundle(tmp_path / "bundle", policy, {"synthetic": True}, {}, {}, {},
                                     {"high_policy_version": "test-high", "low_policy_version": "test-low"})

    def features(candidates, cycle, manifest):
        assert cycle.account.equity == 100_000
        # This is an explicit fixture, not an audited production feature map.
        return {"market": torch.zeros(4), "holdings": torch.zeros(3),
                "candidate_features": torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]]),
                "valid_actions": torch.ones(3, 3, dtype=torch.bool),
                "allocation_constraints": {"max_exposure": .8, "single_cap": .08,
                                           "industry_remaining": torch.full((3,), .2),
                                           "industry_ids": torch.arange(3)}}

    wrapper = ForgeBundlePolicy(path, HierarchicalPolicy(4, 3, 3, hidden_dim=8), features)
    candidates = tuple(StrategyCandidate(s, 10, "rl", s) for s in ("AAA", "BBB", "CCC"))
    locked = PositionSnapshot("paper", "BBB", 1000, 0, 10, 10_000)
    account = AccountSnapshot("paper", "CNY", 90_000, 90_000, 100_000)
    cycle = DecisionCycle.create(account, (locked,), market={"candidates": candidates}, cycle_id="fixture")
    result = HierarchicalPolicyAdapter(wrapper).infer(cycle, candidates)
    assert result.high.actions == {"AAA": "LONG", "BBB": "EXIT", "CCC": "FLAT"}
    assert result.target_weights["BBB"] == 0
    assert 0 < result.target_weights["AAA"] <= .08
    orders = RebalancePlanner().plan(cycle, result.target_weights)
    assert len(orders) == 1 and orders[0].symbol == "AAA" and orders[0].side == "BUY"
    assert orders[0].quantity % 100 == 0
    paper = PaperGateway()
    manager = OrderManager(SQLiteOrderStore(str(tmp_path / "orders.sqlite")), broker=paper,
                           submission_enabled=False)
    paper.bind_manager(manager)
    with pytest.raises(ExecutionGateClosed):
        manager.submit(orders[0])
    assert not paper.orders
    manager.set_gate(True)
    record = manager.submit(orders[0])
    manager.submit(orders[0])
    assert len(paper.orders) == 1
    status = paper.fill(record.broker_order_id, orders[0].quantity, 10, fill_id="fixture-fill")
    assert status == OrderStatus.FILLED

    with (path / "policy.pt").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(BundleError, match="checksum mismatch"):
        ForgeBundlePolicy(path, HierarchicalPolicy(4, 3, 3, hidden_dim=8), features)
