import json
import pytest
import numpy as np

torch = pytest.importorskip("torch")

from src.position_manage.environment.rl_ledger import AccountLedger, LedgerFill, OrderFeeAccumulator
from src.position_manage.environment.rl_execution_adapter import ExecutionConfig, Instrument, RLExecutionAdapter
from src.position_manage.hierarchical_policy import HierarchicalPolicy
from src.position_manage.hierarchical_rollout import DailyTransition, HierarchicalRollout
from src.position_manage.hierarchical_ppo import HierarchicalPPO
from utils.checkpointing import load_checkpoint, save_checkpoint, select_validation_checkpoint
from src.position_manage.hierarchical_batch import EvaluatedAction, HierarchicalBatchRunner
from api.exporters.hierarchical_bundle import BundleError, export_bundle, verify_bundle
from scripts.position_manage.compare_rl_replays import compare_replays


def test_ledger_t1_idempotence_and_atomic_validation():
    ledger=AccountLedger(100000)
    fill=LedgerFill('f1','o1','600000.SH','BUY',100,10,5,0,0.01,'2026-01-05')
    assert ledger.apply_fill(fill)
    assert not ledger.apply_fill(fill)
    assert ledger.position('600000.SH').sellable_quantity==0
    with pytest.raises(ValueError):
        ledger.apply_fill(LedgerFill('f2','o2','600000.SH','SELL',100,10,5,0,0,'2026-01-05'))
    assert ledger.position('600000.SH').quantity==100
    ledger.settle('2026-01-06')
    assert ledger.position('600000.SH').sellable_quantity==100


def test_sell_reservation_is_not_consumed_when_fill_validation_fails():
    ledger = AccountLedger(100000)
    ledger.apply_fill(LedgerFill('buy', 'buy-order', '600000.SH', 'BUY', 100, 10, 5, 0, 0, '2026-01-05'))
    ledger.settle('2026-01-06')
    ledger.reserve_order('sell-order', side='SELL', symbol='600000.SH', quantity=100)
    with pytest.raises(ValueError):
        ledger.apply_fill(LedgerFill('bad', 'sell-order', '600000.SH', 'SELL', 200, 10, 5, 0, 0, '2026-01-06'))
    # The failed attempt must leave the reservation and inventory untouched.
    assert ledger.position('600000.SH').sellable_quantity == 100
    ledger.apply_fill(LedgerFill('good', 'sell-order', '600000.SH', 'SELL', 100, 10, 5, 0, 0, '2026-01-06'))
    assert ledger.position('600000.SH').quantity == 0


def test_share_event_requires_effective_date():
    ledger = AccountLedger(100000)
    with pytest.raises(ValueError):
        ledger.apply_account_event({'event_id': 'bonus-1', 'event_type': 'BONUS_SHARES',
                                    'symbol': '600000.SH', 'share_delta': 100})


def test_order_fee_minimum_is_order_scoped_and_replay_checked():
    fees=OrderFeeAccumulator()
    a=fees.quote('o','f1','BUY',10,100)
    fees.record('o','f1','BUY',10,100,a)
    b=fees.quote('o','f2','BUY',10,100)
    assert a.commission+b.commission==pytest.approx(5.0)
    fees.record('o','f2','BUY',10,100,b)
    with pytest.raises(ValueError):
        fees.record('o','f2','BUY',10,100,type(b)(99,0,0))


def test_execution_projection_t1_and_raw_price_nav():
    adapter=RLExecutionAdapter(config=ExecutionConfig(cash_buffer=.02))
    ins={'600000.SH':Instrument('600000.SH',10,1e8,'Bank')}
    result=adapter.execute('d','2026-01-05',{'600000.SH':.12},ins,{'600000.SH':10},100000)
    assert result['low_action_post_projection']['600000.SH']<=.08
    assert result['fills'][0]['qty']%100==0
    # Same-day bought shares cannot be sold under T+1.
    orders,blocked=adapter._orders({},ins,'2026-01-05')
    assert not orders and blocked[0]['reason']=='t1_unavailable'
    result = adapter.execute('d2','2026-01-05',{},ins,{'600000.SH':10},
                             float(adapter.ledger.nav({'600000.SH':10})))
    assert result['t1_blocked']==[{'symbol':'600000.SH','side':'SELL','qty':800,
                                  'reason':'t1_unavailable'}]
    assert result['limit_blocked']==[]


def test_execution_reports_partial_t1_sell_and_keeps_order_gap_visible():
    ledger = AccountLedger(100000)
    ledger.apply_fill(LedgerFill('b1', 'o1', '600000.SH', 'BUY', 100, 10, 5, 0, 0, '2026-01-05'))
    ledger.apply_fill(LedgerFill('b2', 'o2', '600000.SH', 'BUY', 100, 10, 5, 0, 0, '2026-01-06'))
    ledger.settle('2026-01-06')
    adapter = RLExecutionAdapter(ledger=ledger)
    instruments = {'600000.SH': Instrument('600000.SH', 10, 1e8, 'Bank')}
    nav = float(ledger.nav({'600000.SH': 10}))
    result = adapter.execute('d', '2026-01-06', {}, instruments,
                             {'600000.SH': 10}, nav)
    assert result['orders'][0]['qty'] == 100
    assert result['fills'][0]['qty'] == 100
    assert result['t1_blocked'][0]['qty'] == 100
    assert ledger.position('600000.SH').quantity == 100


def test_policy_sampling_and_rollout_option_return():
    torch.manual_seed(3)
    p=HierarchicalPolicy(4,2,3,hidden_dim=16)
    state=p.encode(torch.zeros(1,4),torch.zeros(1,2)).squeeze(0)
    cand=torch.randn(5,3)
    hi=p.sample_high(state,cand,deterministic=True)
    assert hi.actions.shape==(5,)
    low=p.sample_low(state,cand,torch.ones(5,dtype=torch.bool),deterministic=True)
    assert low.weights.sum()<=.80+1e-6 and low.weights.max()<=.08+1e-6
    rollout=HierarchicalRollout(17)
    rollout.add(DailyTransition('d1','2026-01-01',[],None,0,None,0,.01,[],option_id='op',option_step=1))
    rollout.add(DailyTransition('d2','2026-01-02',[],None,0,None,0,.02,[],option_id='op',option_step=2,
                                terminated=True))
    low_adv,high_adv=rollout.advantages(torch.zeros(2),torch.zeros(2))
    assert high_adv[0]==pytest.approx(.03) and low_adv.shape==(2,)


def test_low_factor_log_prob_recomputes_saved_action_density():
    torch.manual_seed(19)
    p = HierarchicalPolicy(4, 2, 3, hidden_dim=16)
    state = p.encode(torch.zeros(1, 4), torch.zeros(1, 2)).squeeze(0)
    candidates = torch.randn(4, 3)
    sample = p.sample_low(state, candidates, torch.tensor([1, 1, 1, 0], dtype=torch.bool),
                          permutation=torch.tensor([2, 0, 1, 3]))
    # Saved behavior factors reproduce the aggregate rollout log probability.
    old_terms = p.low_log_prob_terms(sample, sample.gate_logits, sample.alpha, sample.beta)
    assert old_terms.shape == (4,)
    assert torch.isfinite(old_terms).all()
    assert old_terms[-1] == 0
    assert float(old_terms.sum()) == pytest.approx(float(sample.log_prob), abs=1e-5)
    assert float(p.low_log_prob(sample, sample.gate_logits, sample.alpha, sample.beta)) == pytest.approx(float(old_terms.sum()))
    new_terms = p.low_log_prob_terms(sample, sample.gate_logits + .1, sample.alpha * 1.1, sample.beta)
    factor_ratio = torch.exp(new_terms - old_terms)
    assert torch.allclose(factor_ratio[~sample.eligible_mask], torch.ones(1))
    assert not torch.allclose(factor_ratio[:3], torch.ones(3))


def test_low_policy_replays_saved_autoregressive_action_under_current_policy():
    torch.manual_seed(23)
    p = HierarchicalPolicy(4, 2, 3, hidden_dim=16)
    state = p.encode(torch.zeros(1, 4), torch.zeros(1, 2)).squeeze(0)
    candidates = torch.randn(4, 3)
    sample = p.sample_low(state, candidates, torch.tensor([1, 1, 1, 0], dtype=torch.bool),
                          permutation=torch.tensor([2, 0, 1, 3]))
    terms, entropy, mask = p.evaluate_low_action(state, candidates, sample)
    assert torch.allclose(terms, p.low_log_prob_terms(
        sample, sample.gate_logits, sample.alpha, sample.beta), atol=1e-5)
    assert mask.tolist() == [True, True, True, False]
    assert torch.isfinite(entropy).all()
    with torch.no_grad():
        p.low_gate.bias.add_(.2)
    updated_terms, _, _ = p.evaluate_low_action(state, candidates, sample)
    assert not torch.allclose(updated_terms[mask], terms[mask])
    assert updated_terms.sum().requires_grad


def test_factorized_ppo_uses_explicit_mask_and_updates_policy():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)
    ppo = HierarchicalPPO(model, lr=.1)
    new_terms = model(torch.ones(1, 1)).expand(1, 3)
    old_terms = torch.tensor([[0.0, float('nan'), 0.0]])
    mask = torch.tensor([[True, False, False]])
    result = ppo.update_factorized(new_terms, old_terms, torch.ones(1),
                                   model(torch.ones(1, 1)).reshape(1),
                                   torch.zeros(1), factor_mask=mask)
    assert result['factor_count'] == 1
    assert model.weight.item() < 1.0


def test_factorized_ppo_clips_each_active_autoregressive_factor():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(0.15)
    ppo = HierarchicalPPO(model, lr=0.0)
    new = model(torch.ones(1, 1)).expand(1, 2)
    old = torch.tensor([[0.0, 0.0]])
    out = ppo.update_factorized(new, old, torch.ones(1),
                                model(torch.ones(1, 1)).reshape(1), torch.zeros(1),
                                factor_mask=torch.ones_like(new, dtype=torch.bool))
    assert out['factor_count'] == 2
    # Each local ratio is exp(.15), within the 1.2 clip bound. The joint
    # ratio would be exp(.30) and incorrectly clip both factors together.
    assert out['clip_fraction'] == 0.0


def test_factorized_ppo_accepts_factor_specific_advantages():
    model = torch.nn.Linear(1, 1, bias=False)
    ppo = HierarchicalPPO(model)
    terms = model(torch.ones(1, 1)).expand(1, 2)
    result = ppo.update_factorized(terms, torch.zeros_like(terms),
                                  torch.tensor([[1.0, -1.0]]),
                                  model(torch.ones(1, 1)).reshape(1), torch.zeros(1))
    assert result['factor_count'] == 2


def test_low_policy_consumes_shared_industry_budget_sequentially():
    torch.manual_seed(2)
    p = HierarchicalPolicy(4, 2, 3, hidden_dim=16)
    state = p.encode(torch.zeros(1, 4), torch.zeros(1, 2)).squeeze(0)
    candidates = torch.randn(3, 3)
    sample = p.sample_low(state, candidates, torch.ones(3, dtype=torch.bool),
                          industry_remaining=torch.tensor([.05, .05, .05]),
                          industry_ids=torch.tensor([7, 7, 9]),
                          permutation=torch.tensor([0, 1, 2]), deterministic=True)
    assert sample.weights[0] <= .05
    assert sample.weights[1] <= max(0.0, .05 - sample.weights[0]) + 1e-7
    assert sample.weights[2] <= .05


def test_bundle_detects_actor_tampering(tmp_path):
    p=HierarchicalPolicy(4,2,3,hidden_dim=16)
    path=tmp_path/'bundle'
    export_bundle(path,p,{'features':['x']},{},{},{},{'policy_version':'test'})
    assert verify_bundle(path)['metadata']['policy_version']=='test'
    with (path/'actor.pt').open('ab') as f: f.write(b'x')
    with pytest.raises(BundleError): verify_bundle(path)


def test_rollout_records_replayable_actions_and_option_bootstrap():
    rollout = HierarchicalRollout(5)
    rollout.add(DailyTransition('d1', '2026-01-01', [1], 0, -.1, [0.2], -.2,
                                .01, [2], option_id='op', option_step=1,
                                option_duration=2, high_value=.01,
                                policy_version='p1'))
    rollout.add(DailyTransition('d2', '2026-01-02', [2], 1, -.1, [0.3], -.2,
                                .02, [3], option_id='op', option_step=2,
                                option_duration=2, high_value=.01,
                                policy_version='p1', terminated=True))
    _, high = rollout.advantages(np.array([.01, .03]), np.zeros(2))
    assert high[0] == pytest.approx(.01 + .02 - .01)
    record = rollout.records()[0]
    assert record['state'] == [1]
    assert record['high_action'] == 0
    assert record['policy_version'] == 'p1'


def test_rollout_requires_bootstrap_for_truncated_nonterminal_rollout():
    rollout = HierarchicalRollout(13)
    rollout.add(DailyTransition('d1', '2026-01-01', [1], 0, -.1, [0.2], -.2,
                                .01, [2], option_id='op', option_step=1,
                                option_duration=2))
    with pytest.raises(ValueError, match='requires low_last_value'):
        rollout.advantages(np.zeros(1), np.zeros(1))
    low_adv, high_adv = rollout.advantages(np.zeros(1), np.zeros(1),
                                           low_last_value=.03, high_last_value=.04)
    assert low_adv[0] == pytest.approx(.04)
    assert high_adv[0] == pytest.approx(.05)


def test_rollout_rejects_reused_noncontiguous_option_id():
    rollout = HierarchicalRollout(15)
    for decision, date, option in [('d1', '2026-01-01', 'a'),
                                   ('d2', '2026-01-02', 'b'),
                                   ('d3', '2026-01-03', 'a')]:
        rollout.add(DailyTransition(decision, date, [], None, 0, [], 0, .0, [],
                                    option_id=option, option_step=1,
                                    terminated=True))
    with pytest.raises(ValueError, match='cannot reappear'):
        rollout.advantages(np.zeros(3), np.zeros(3))


def test_checkpoint_roundtrip_and_frozen_validation_selection(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    metadata = {'policy_version': 'p1', 'data_manifest_hash': 'd',
                'feature_manifest_hash': 'f', 'risk_budget_version': 'r',
                'seed': 11, 'train_period': 'a', 'validation_period': 'b'}
    path = save_checkpoint(tmp_path / 'run.pt', model, optimizer, metadata,
                           {'epoch': 3})
    restored = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=.01)
    payload = load_checkpoint(path, restored, restored_optimizer, expected={'seed': 11})
    assert payload['training_state']['epoch'] == 3
    winner = select_validation_checkpoint([
        {'seed': 11, 'validation_net_cagr': .1, 'validation_max_drawdown': .14,
         'validation_annualized_volatility': .14, 'validation_filled_turnover': .2},
        {'seed': 29, 'validation_net_cagr': .1, 'validation_max_drawdown': .13,
         'validation_annualized_volatility': .14, 'validation_filled_turnover': .2},
    ])
    assert winner['seed'] == 29


def test_batch_runner_replays_old_probabilities_and_updates_option_origins():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(0.1)
    ppo = HierarchicalPPO(model, lr=0.01)
    rollout = HierarchicalRollout(7)
    rollout.add(DailyTransition('d1', '2026-01-01', [1], 0, 0.2, [1], 0.2,
                                0.01, [2], option_id='op', option_step=1,
                                option_duration=2, high_value=0.0, low_value=0.0,
                                policy_version='p'))
    rollout.add(DailyTransition('d2', '2026-01-02', [2], 1, None, [1], 0.2,
                                0.02, [3], option_id='op', option_step=2,
                                option_duration=2, high_value=0.0, low_value=0.0,
                                policy_version='p', terminated=True))

    def evaluate(t, advantage):
        terms = model(torch.ones(1, 1)).expand(1, 2)
        value = model(torch.ones(1, 1)).reshape(1)
        return EvaluatedAction(terms, torch.full_like(terms, 0.1), value,
                               torch.zeros_like(terms),
                               torch.ones_like(terms, dtype=torch.bool))

    result = HierarchicalBatchRunner(ppo).update(
        rollout, low_evaluator=evaluate, high_evaluator=evaluate)
    assert result.low['factor_count'] == 4
    assert result.high['factor_count'] == 2
    assert result.high_advantages[1] == 0


def test_cross_engine_replay_comparison_finds_order_and_nav_drift():
    forge = [{"trade_date": "2026-01-05", "decision_id": "d1",
              "actual_cash_after": 90000, "nav_after": 100000,
              "actual_positions_after": {"600000.SH": {"quantity": 100}},
              "orders": [{"order_id": "o1", "client_order_id": "c1",
                          "submitted_at": "2026-01-05T09:30:00+08:00",
                          "symbol": "600000.SH", "side": "BUY", "qty": 100,
                          "price_type": "LIMIT", "limit_price": 10.0, "status": "FILLED",
                          "filled_qty_before": 0, "notional_reference_price": 10.0,
                          "submitted_qty_today": 100,
                          "notional_reference_time": "2026-01-02T15:00:00+08:00"}],
              "fills": [{"order_id": "o1", "symbol": "600000.SH", "side": "BUY",
                         "qty": 100, "price": 10.0, "reference_price": 10.0,
                         "commission": 5.0, "stamp_tax": 0.0, "transfer_fee": 0.0,
                         "fee": 5.0, "slippage_cost": 0.0,
                         "fill_time": "2026-01-05T09:31:00+08:00"}]}]
    atropos = [{"trade_date": "2026-01-05", "decision_id": "d1",
                "actual_cash_after": 89999.99, "nav_after": 99999.99,
                "actual_positions_after": {"600000.SH": {"quantity": 100}},
                "orders": [{"order_id": "o1", "client_order_id": "c1",
                            "submitted_at": "2026-01-05T09:30:00+08:00",
                            "symbol": "600000.SH", "side": "BUY", "qty": 100,
                            "price_type": "LIMIT", "limit_price": 10.0, "status": "FILLED",
                            "filled_qty_before": 0, "notional_reference_price": 10.0,
                            "submitted_qty_today": 100,
                            "notional_reference_time": "2026-01-02T15:00:00+08:00"}],
                "fills": [{"order_id": "o1", "symbol": "600000.SH", "side": "BUY",
                           "qty": 100, "price": 10.0, "reference_price": 10.0,
                           "commission": 5.0, "stamp_tax": 0.0, "transfer_fee": 0.0,
                           "fee": 5.0, "slippage_cost": 0.0,
                           "fill_time": "2026-01-05T09:31:00+08:00"}]}]
    assert compare_replays(forge, atropos)["status"] == "PASS"
    atropos[0]["fills"][0]["qty"] = 200
    assert compare_replays(forge, atropos)["status"] == "FAIL"
