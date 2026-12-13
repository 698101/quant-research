"""Round two. Reuse the archived independent market builders, with corrected oracles."""
from dataclasses import replace
from importlib import import_module
import math

import pandas as pd
import pytest

from qr.backtest.engine import BacktestError, DelistingPolicy, run_backtest, run_cost_scenarios
from qr.backtest.invariance import check_prefix_invariance
from qr.data.model import MarketData
from qr.data.quality import assess
from qr.metrics import (MetricsConfig, MetricsInputError, backtest_metrics, compute_metrics, cost_sensitivity,
                        downside_deviation, sortino_ratio)

fixture = import_module('docs.audit.2a99480.review_cases')
D, O, C = fixture.D, fixture.O, fixture.C
bar, bars, other = fixture.bar, fixture.bars, fixture.other
member, action, recovery = fixture.membership, fixture.actions, fixture.delist
buy, run = fixture.buy_a, fixture.run


@pytest.mark.parametrize('execution', ['next_open', 'next_close'])
@pytest.mark.parametrize('dated', [True, False])
def test_confirmation(execution, dated):
    m = member(('A', 0, None), ('B', 0, None)) if dated else None
    cfg = replace(fixture.config(m, execution), decision_lag='1h')
    decision = C[1] + pd.Timedelta(hours=1)
    def factory(seed):
        def rotate(ctx):
            if ctx.date == D[1]:
                return {'B': 1} if ctx.cash == 0 else None
            return buy(ctx)
        return rotate

    delayed = []
    for offset, volume in [(-1, 100), (0, 100), (1, 100), (1, 0)]:
        stamp = decision + pd.Timedelta(offset, unit='ns')
        data = MarketData(bars([bar('A', 0), bar('A', 1, t=stamp, v=volume), bar('A', 2), *other(3), bar('B', 3, 20)]))
        result = run_backtest(data, factory(0), cfg, membership=m)
        state = result.snapshots.iloc[1]
        if offset <= 0:
            assert (state.cash, state.positions, state.reserved_cash) == (0, (('A', 10),), 0)
            assert result.daily.value.iloc[-1] == 200
        else:
            assert (state.cash, state.positions, state.reserved_cash, state.pending_symbols) == (100, (), 100, ('A',))
            assert result.daily.value.iloc[-1] == 100
            delayed.append(state)
        if volume:
            assert result.trades.confirmed_at.iloc[0] == stamp
    pd.testing.assert_series_equal(*delayed)
    assert check_prefix_invariance(data, factory, cfg, membership=m, cuts=D[:3]) == 3


def test_reserved_and_exit():
    rows = [bar('A', 0), bar('A', 1, t=O[2]), *other(4)]
    def rotate(ctx):
        return {'B': 1} if ctx.date == D[1] else buy(ctx)
    r = run(rows, rotate)
    assert r.orders.reason.iloc[1] == 'cash reserved pending confirmation'
    m = member(('A', 0, 1), ('B', 0, None))
    for extra in [[], [bar('A', 2, t=O[3])]]:
        r = run(rows + extra, buy, m=m)
        state = r.snapshots.iloc[2]
        assert state.cash == 0 and state.positions == (('A', 10),) and not state.claims
    r = run(rows, buy, m=m)
    assert r.events.confirmed_at.item() == O[3]
    assert r.snapshots.iloc[3].claims == (('A', D[1], 10, 10),)


def test_terminal_hidden():
    rows = [bar('A', i) for i in range(4)]
    r = run(rows, buy, a=action(('A', 2, 'dividend', 2, O[8]), ('A', 3, 'split', 2, O[8])),
            dl=recovery(('A', 3, 3, O[8])))
    assert r.assumptions == run(rows, buy).assumptions
    assert r.unsettled.empty and r.events.empty
    later = [bar('A', 0), bar('A', 1), *other(7)]
    dl = recovery(('A', 1, 2, O[5]))
    assert run(later + [bar('A', 3, t=O[8])], buy, dl=dl).daily.equals(run(later, buy, dl=dl).daily)


@pytest.mark.parametrize('mode', ['cash', 'claim'])
def test_two_estates(mode):
    assert DelistingPolicy().unverified == 'claim'
    rows = [bar('A', 0), bar('A', 1), bar('A', 3, 20), bar('A', 4, 20), *other(8)]
    m = member(('A', 0, 1), ('A', 3, 4), ('B', 0, None))
    targets = pd.DataFrame({'A': [10., 5.]}, index=D[[0, 3]])
    def simulate(dl):
        return run(rows, targets, m=m, dl=dl, cash=200, mode=mode, target_kind='shares')
    estimates = simulate(None)
    assert estimates.unsettled.last_session.tolist() == [D[1], D[4]]
    assert estimates.unsettled.shares.tolist() == [10, 5]
    assert estimates.daily.cash.iloc[-1] == (0 if mode == 'claim' else 200)
    latest = simulate(recovery(('A', 4, 4, O[5])))
    assert latest.events.cash.iloc[-1] == 20 and latest.unsettled.shares.tolist() == [10]
    r = simulate(recovery(('A', 4, 4, O[6]), ('A', 1, 2, O[7])))
    assert r.trades.quantity.tolist() == [10, 5] and r.unsettled.empty
    assert r.daily.value.tolist() == [200]*6 + [120, 40]
    assert r.daily.realized_pnl.iloc[-1] == -160 and r.daily.cash.iloc[-1] == 40
    assert r.events.cash.tolist() == ([0, 0, 20, 20] if mode == 'claim' else [100, 100, -80, -80])
    assert r.daily.delisted_claims.iloc[5] == (200 if mode == 'claim' else 0)
    with pytest.raises(BacktestError, match='duplicate'):
        simulate(recovery(('A', 1, 2, O[6]), ('A', 1, 2, O[7])))


@pytest.mark.parametrize('mode', ['cash', 'claim'])
def test_combined(mode):
    rows = [bar('A', 0), bar('A', 1), *other(7)]
    m = member(('A', 0, 2), ('B', 0, None))
    a = action(('A', 2, 'split', 2, O[2]), ('A', 2, 'dividend', 1, O[5]))
    for fraction in (0, 1):
        r = run(rows, buy, m=m, a=a, dl=recovery(('A', 2, 2, O[6])), mode=mode, recovery=fraction)
        assert r.daily.value.tolist() == [100, 100, 100, 100*fraction, 100*fraction, 100*fraction+20, 60]
        assert r.daily.realized_pnl.iloc[-1] == -60
        assert r.daily.cum_dividends.iloc[-1] == 20
        metrics = backtest_metrics(r)
        assert metrics['total_return'] == pytest.approx(-.4)
        if not fraction:
            assert metrics['max_drawdown'] == 1 and math.isnan(r.daily.net_return.iloc[5])
        fixture.ledger(r)


@pytest.mark.parametrize('mode', ['next_open', 'next_close'])
def test_liquidity(mode):
    rows = [bar('A', 0), bar('A', 1, v=1), bar('A', 2)]
    r = run(rows, buy, execution=mode)
    assert r.trades.quantity.tolist() == [1] and r.daily.cash.iloc[-1] == 90
    rows = [bar('A', 0), bar('A', 1), bar('A', 2, low=11), bar('A', 3), *other(3), bar('B', 3, 20)]
    targets = pd.DataFrame({'A': [1., 0.], 'B': [0., 1.]}, index=D[:2])
    results = run_cost_scenarios(MarketData(bars(rows)), targets, fixture.config(execution=mode), multipliers=(0, 1))
    assert results[1].execution_uncertain
    with pytest.raises(MetricsInputError, match='unresolved'):
        cost_sensitivity(results)


def test_provenance():
    def factory_for(symbol):
        def factory(seed):
            return lambda ctx: {symbol: 1} if ctx.date == D[0] else None
        return factory
    data = MarketData(bars([bar('A', 0), bar('A', 1), bar('A', 2, 20), *other(2), bar('B', 2, 5)]))
    def scenario(factory):
        return run_cost_scenarios(data, config=fixture.config(), strategy_factory=factory, multipliers=(0, 1))
    a, b = [scenario(factory_for(s)) for s in ('A', 'B')]
    assert a[0].identity != b[1].identity
    assert cost_sensitivity(a).cost_drag_total_return.tolist() == [0, 0]
    for second in (b, scenario(factory_for('A'))):
        with pytest.raises(MetricsInputError, match='experiment'):
            cost_sensitivity({0: a[0], 1: second[1]})
    builds = 0
    def alternating(seed):
        nonlocal builds
        builds += 1
        return factory_for('A' if builds % 2 else 'B')(seed)
    with pytest.raises(BacktestError, match='not reproducible'):
        scenario(alternating)


def test_downside():
    ret, mar = pd.Series([0., .5], index=[1, 2]), pd.Series([1e160, 0.], index=[1, 2])
    assert downside_deviation(ret, mar, 1) == pytest.approx(1e160 / math.sqrt(2))
    assert sortino_ratio(ret, mar, 1) == pytest.approx(-1/math.sqrt(2))
    metrics = compute_metrics([100, 100, 150], MetricsConfig(periods_per_year=1), mar=mar)
    assert metrics['sortino'] == pytest.approx(-1/math.sqrt(2))


def test_evidence():
    data = bars([bar('A', 0, 100), bar('A', 1, 120, t=C[3]), bar('A', 2, 150), *other(4)])
    f = assess(data).findings
    jumps = f[(f.check == 'unexplained_jump') & (f.date == D[2])].sort_values('known_at')
    assert jumps.known_at.tolist() == [C[2], C[3]]
    assert jumps.resolved_at.iloc[0] == C[3]
    assert '0.22314' in jumps.detail.iloc[-1]
    assert not f[f.check == 'missing_bar'].detail.any()


def test_forward_mark():
    rows = [bar('A', 0), bar('A', 1), bar('A', 2, 20, t=O[3]+pd.Timedelta(hours=1)), *other(6)]
    r = run(rows, buy, a=action(('A', 4, 'dividend', 12, O[4])))
    assert r.daily.value.tolist() == [100, 100, 100, 200, 320, 320]
    assert r.marks.mark_session.iloc[-1] == D[2]
    fixture.ledger(r)


def test_truth_guard():
    fixture.sources()


def test_single_net_order_and_capped_sell_funded_buy():
    rows = [bar('A', 0), bar('A', 1), bar('A', 2, v=3), *other(3)]
    duplicate = pd.DataFrame([[.5, .5]], columns=['A', 'A'], index=D[:1])
    with pytest.raises(BacktestError, match='duplicate target'):
        run(rows, duplicate)
    targets = pd.DataFrame({'A': [1., 0.], 'B': [0., 1.]}, index=D[:2])
    r = run(rows, targets)
    assert r.trades.quantity.tolist() == [10, -3, 3]
    assert r.orders.confirmed_at.tolist() == [C[1], C[2], C[2]]
    fixture.ledger(r)


def test_prefix_detects_intra_session_contamination(monkeypatch):
    from qr.backtest import engine
    from qr.backtest.invariance import LookAheadDetected

    original = engine._Market.decision_price
    def unsafe(self, i, s, t):
        return original(self, i, s, self.deadline[i])
    monkeypatch.setattr(engine._Market, 'decision_price', unsafe)
    data = MarketData(bars([bar('A', 0), bar('A', 1, 20, t=O[2]), *other(3)]))
    with pytest.raises(LookAheadDetected, match='decision state'):
        check_prefix_invariance(data, lambda seed: buy, fixture.config(), cuts=[D[1]])
