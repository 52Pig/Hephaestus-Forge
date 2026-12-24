from execution_simulator import AShareExecutionSimulator, Bar, Order, RejectReason


def bar(**kwargs):
    values = dict(close=10, open=10, high=10, low=10, volume=10000, amount=100000,
                  limit_up=11, limit_down=9, suspended=False,
                  buy_queue_empty=False, sell_queue_empty=False)
    values.update(kwargs)
    return Bar(**values)


def test_limit_up_buy_is_rejected():
    sim = AShareExecutionSimulator(100000)
    fill = sim.execute(Order("000001.SZ", "buy", 100), bar(open=11, close=11, sell_queue_empty=True))
    assert fill.reason == RejectReason.LIMIT_UP
    assert fill.filled == 0


def test_t1_blocks_same_day_sell():
    sim = AShareExecutionSimulator(100000)
    sim.execute(Order("000001.SZ", "buy", 100), bar())
    fill = sim.execute(Order("000001.SZ", "sell", 100), bar())
    assert fill.reason == RejectReason.T1
    sim.next_trading_day()
    fill = sim.execute(Order("000001.SZ", "sell", 100), bar())
    assert fill.filled == 100


def test_lot_size_and_partial_fill():
    sim = AShareExecutionSimulator(100000)
    fill = sim.execute(Order("000001.SZ", "buy", 150), bar(volume=100))
    assert fill.reason == RejectReason.LOT
    fill = sim.execute(Order("000001.SZ", "buy", 200), bar(volume=1000))
    assert fill.reason == RejectReason.PARTIAL
    assert fill.filled == 100


def test_no_opening_volume_means_no_fill():
    sim = AShareExecutionSimulator(100000)
    fill = sim.execute(Order("000001.SZ", "buy", 100), bar(volume=0))
    assert fill.reason == RejectReason.LIQUIDITY
    assert fill.filled == 0


def test_open_order_is_not_rejected_by_same_day_close():
    sim = AShareExecutionSimulator(100000)
    fill = sim.execute(Order("000001.SZ", "buy", 100), bar(open=10, close=0))
    assert fill.filled == 100


def test_missing_open_price_rejects_order_even_if_close_is_positive():
    sim = AShareExecutionSimulator(100000)
    fill = sim.execute(Order("000001.SZ", "buy", 100), bar(open=0, close=10))
    assert fill.reason == RejectReason.SUSPENDED
    assert fill.filled == 0
