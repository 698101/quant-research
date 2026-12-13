"""Metamorphic tests: what must stay the same when the future, the scenario order or the strategy instance changes.

Markets are random and deliberately messy: gaps, defects, zero volume, splits, dividends, index exits, delistings and late
publication of bars, actions and proceeds.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

import qr.backtest.engine as engine
from qr.backtest.engine import (BacktestConfig, BacktestError, DelistingPolicy, run_backtest, run_cost_scenarios,
                                same_result)
from qr.backtest.invariance import LookAheadDetected, _history, check_prefix_invariance
from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData
from qr.data.quality import QualityPolicy, assess

from .test_quality import messy_market

CAL = TradingCalendar()
FLAG_ALL = {c: "flag" for c in ("invalid_ohlc", "missing_price", "nonpositive_price", "nonfinite_price",
                                "dividend_exceeds_price")}
STRICT = {c: "exclude" for c in ("missing_bar", "unexplained_jump", "stale_prices", "spike_reversal")}


def noisy_strategy(seed):
    """Random weights that also depend on everything visible, so any change of the visible past changes the orders."""
    rng = np.random.default_rng(seed)

    def strategy(ctx):
        if rng.random() < .4 or not ctx.eligible:
            return None
        w = rng.random(len(ctx.eligible))
        seen = len(ctx.view.bars()) * 7 + len(ctx.view.actions()) * 3 + int(ctx.cash) + int(sum(ctx.prices.values()))
        return dict(zip(ctx.eligible, (w / w.sum() * (.4 + (seen % 7) / 12)).tolist()))

    return strategy


@lru_cache
def case(seed):
    """(data, config, keyword arguments) of one random run; covers every execution and delisting mode."""
    b, a, m = messy_market(seed)
    rng = np.random.default_rng(seed)
    splits = a["kind"].eq("split")  # a split hidden from its holder is refused, so splits are timely here
    a.loc[splits, "available_at"] = CAL.session_opens(a["ex_date"][splits])
    a = a[splits | (a["value"] < 1)]
    end, delistings = m["end_date"].iloc[1], None
    if seed % 3:                    # B stops trading after leaving the index; otherwise it trades on
        b = b[~((b["symbol"] == "B") & (b["date"] > end))]
        delistings = pd.DataFrame({"symbol": ["B"], "last_date": [end], "proceeds_per_share": [[np.nan, 1000.][seed % 2]],
                                   "available_at": [CAL.session_close(end) + pd.Timedelta(days=int(rng.integers(12)))]})
    static = seed % 5 == 4
    cfg = BacktestConfig(initial_cash=1e5, execution=["next_open", "next_close"][seed % 2], commission_bps=5,
                         commission_min=1, half_spread_bps=3, participation_cap=None if seed % 4 else .3,
                         delisting=DelistingPolicy("recovery", .4, unverified=["cash", "claim"][seed // 2 % 2]),
                         ineligible_action=["exit", "hold"][seed // 3 % 2], allow_static_universe=static)
    policy = QualityPolicy(overrides=STRICT if seed % 4 == 0 else FLAG_ALL, exclude_for_sessions=3,
                           allow_static_universe=static)
    return MarketData(b, a), cfg, dict(membership=None if static else m, delistings=delistings), policy


def simulate(seed, data=None, membership="same", **cfg):
    md, config, kw, policy = case(seed)
    md = data or md
    if not isinstance(membership, str):
        kw = {**kw, "membership": membership}
    q = assess(md.full_history(), md.all_actions(), kw["membership"], calendar=CAL).apply(policy)
    return run_backtest(md, noisy_strategy(seed), config, quality=q, **kw)


def assert_same_history(a, b, last):
    x, y = _history(a, last, CAL), _history(b, last, CAL)
    for k in x:
        pd.testing.assert_frame_equal(x[k].reset_index(drop=True), y[k].reset_index(drop=True), check_exact=True,
                                      check_dtype=False, obj=k)


SEEDS = range(12)


@pytest.mark.parametrize("seed", SEEDS)
def test_removing_the_future_does_not_change_the_past(seed):
    md, cfg, kw, policy = case(seed)
    days = CAL.sessions(md.full_history()["date"].min(), md.full_history()["date"].max())
    assert check_prefix_invariance(md, noisy_strategy, cfg, cuts=days[3 + seed % 4:-1:9], seed=seed, policy=policy,
                                   **kw) >= 4


@pytest.mark.parametrize("seed", SEEDS)
def test_arbitrary_changes_to_future_records_do_not_change_the_past(seed):
    """Prices, volumes, publication times, existing and invented actions, missing bars and membership after a cut."""
    md, cfg, kw, policy = case(seed)
    base = simulate(seed)
    rng = np.random.default_rng(1000 + seed)
    b, a = md.full_history(), md.all_actions()
    cut = base.daily.index[[15, 22, 30][seed % 3]]
    t = CAL.session_open(CAL.next_session(cut))
    later = b["available_at"] > t
    n = int(later.sum())
    for c in ("open", "high", "low", "close"):                        # includes incoherent and impossible records
        b.loc[later, c] = b.loc[later, c] * rng.choice([.01, .5, 1, 3, 50], n)
    b.loc[later, "volume"] = rng.choice([0., 1., 1e9], n)
    b.loc[later, "available_at"] += pd.to_timedelta(rng.integers(0, 200, n), unit="h")
    b = b[~later | (rng.random(len(b)) > .2)]
    keep = a["available_at"] <= t
    a.loc[~keep & a["kind"].eq("dividend"), "value"] *= .5
    a = a[keep | a["kind"].eq("dividend")]
    free = [d for d in base.daily.index[base.daily.index > cut + pd.Timedelta(days=1)]
            if not ((a["symbol"] == "C") & (a["ex_date"] == d)).any()][1]
    a = pd.concat([a, pd.DataFrame([("C", free, "split", 4.0, CAL.session_open(free))], columns=a.columns)])
    if seed == 9:
        # The late low mark is now used, making a subsequent dividend impossible.
        with pytest.raises(BacktestError, match="impossible corporate action"):
            simulate(seed, MarketData(b, a))
        # Keep the entire perturbed market, with the post-cut dividend bounded.
        post_cut = (a.kind == "dividend") & (a.ex_date > cut) & (a.available_at > t)
        a.loc[post_cut, "value"] *= .01
    changed = simulate(seed, MarketData(b, a))
    assert_same_history(base, changed, cut)
    assert not same_result(base, changed)                             # the change was visible, only later


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_a_later_index_exit_does_not_change_the_past(seed):
    m = case(seed)[2]["membership"].copy()
    base = simulate(seed)
    cut = base.daily.index[20]
    m.loc[m["symbol"] == "A", "end_date"] = cut + pd.Timedelta(days=1)
    assert_same_history(base, simulate(seed, membership=m), cut)


@pytest.mark.parametrize("leak", ["actions", "prices", "deadline"])
def test_the_replay_check_detects_planted_leaks(leak, monkeypatch):
    """Power of the check: the audited defects, put back one by one, must be caught."""
    if leak == "actions":
        monkeypatch.setattr(MarketData, "_known_actions", lambda self, t: np.ones(len(self._actions), dtype=bool))
    elif leak == "prices":
        original = engine._Market.decision_price
        monkeypatch.setattr(engine._Market, "decision_price", lambda self, i, s, t: original(self, i, s, 2 ** 62))
    else:
        original_init = engine._Market.__init__

        def init(self, *args):
            original_init(self, *args)
            self.published, self.markable = self.has_bar, self.has_bar & self.coherent

        monkeypatch.setattr(engine._Market, "__init__", init)
    caught = 0
    for seed in (1, 2, 3, 5):
        md, cfg, kw, policy = case(seed)
        days = CAL.sessions(md.full_history()["date"].min(), md.full_history()["date"].max())
        try:
            check_prefix_invariance(md, noisy_strategy, cfg, cuts=days[5:-1:4], seed=seed, policy=policy, **kw)
        except LookAheadDetected:
            caught += 1
    assert caught


@pytest.mark.parametrize("seed", SEEDS)
def test_every_fill_has_an_admissible_record_and_the_ledger_replays(seed):
    r, md = simulate(seed), case(seed)[0]
    b = md.full_history().set_index(["date", "symbol"])
    cfg = case(seed)[1]
    # Under pending-cash locks two strict markets now have four fills.
    # Exercise those same markets with flag-only heuristics as well.
    if seed in (0, 4):
        assert len(r.trades) == 4
        _replay(r, b, cfg)
        md, cfg, kw, policy = case(seed)
        quality = assess(md.full_history(), md.all_actions(), kw["membership"]).apply(
            QualityPolicy(overrides=FLAG_ALL, allow_static_universe=cfg.allow_static_universe))
        r = run_backtest(md, noisy_strategy(seed), cfg, quality=quality, **kw)
    assert len(r.trades) >= 5
    _replay(r, b, cfg)


def _replay(r, b, cfg):
    cash, shares, cost, realized, dividends, fees = cfg.initial_cash, {}, {}, 0., 0., 0.
    trades, events, marks = {}, {}, {}
    for table, rows, column in ((trades, r.trades, "execution_time"), (events, r.events, "time"), (marks, r.marks, "date")):
        for row in rows.itertuples():
            t = getattr(row, column)
            table.setdefault(t if column == "date" else CAL.local_date(t), []).append(row)
    for d in r.daily.index:
        for e in events.get(d, ()):
            s, q = e.symbol, shares.get(e.symbol, 0.)
            cash += e.cash
            if e.kind == "split":
                shares[s], cost[s] = q * e.value, cost[s] / e.value
            elif e.kind == "dividend":
                dividends += e.cash
            elif e.kind == "delisting":
                assert e.cash == pytest.approx(q * e.value)
                realized += q * (e.value - cost[s])
                shares[s] = 0.
            elif e.kind == "delisting_true_up":
                realized += e.cash
        for f in trades.get(d, ()):
            bar, s, q = b.loc[(d, f.symbol)], f.symbol, shares.get(f.symbol, 0.)
            assert 0 < bar["low"] <= min(bar["open"], bar["close"]) <= max(bar["open"], bar["close"]) <= bar["high"]
            assert np.isfinite(bar["high"]) and bar["volume"] >= abs(f.quantity) > 0
            assert bar["available_at"] <= CAL.session_open(CAL.next_session(d))
            assert f.price == bar["open" if cfg.execution == "next_open" else "close"]
            assert f.decision_time < f.execution_time
            cash -= f.quantity * f.price + f.total_cost
            fees += f.total_cost
            if f.quantity > 0:
                cost[s] = (cost.get(s, 0.) * q + f.quantity * f.price) / (q + f.quantity)
            else:
                realized -= f.quantity * (f.price - cost[s])
            shares[s] = q + f.quantity
        unreal = holdings = 0.
        for m in marks.get(d, ()):
            assert m.shares == pytest.approx(shares[m.symbol]) and m.average_cost == pytest.approx(cost[m.symbol])
            assert m.mark_available_at <= CAL.session_open(CAL.next_session(d))
            holdings += m.shares * m.mark
            unreal += m.shares * (m.mark - m.average_cost)
        row = r.daily.loc[d]
        got = [row[c] for c in ("cash", "holdings", "value", "realized_pnl", "unrealized_pnl", "cum_dividends", "cum_costs")]
        assert got == pytest.approx([cash, holdings, cash + holdings, realized, unreal, dividends, fees], abs=1e-6)
        assert row["value"] - cfg.initial_cash == pytest.approx(realized + unreal + dividends - fees, abs=1e-6)


@pytest.mark.parametrize("seed", [1, 2])
def test_scenarios_do_not_depend_on_their_order_or_on_each_other(seed):
    md, cfg, kw, policy = case(seed)
    q = assess(md.full_history(), md.all_actions(), kw["membership"]).apply(policy)
    go = lambda ms: run_cost_scenarios(md, config=cfg, multipliers=ms, strategy_factory=noisy_strategy, seed=seed,
                                       quality=q, **kw)
    forward, backward, alone = go((0, 1, 2, 3)), go((3, 2, 1, 0)), go((2,))
    assert all(same_result(forward[m], backward[m]) for m in forward)
    assert same_result(forward[2.], alone[2.]) and same_result(simulate(seed), forward[1.])
    assert len({float(r.daily["value"].iloc[-1]) for r in forward.values()}) == 4


def test_cut_must_be_a_session():
    md, cfg, kw, policy = case(1)
    with pytest.raises(BacktestError, match="not a session"):
        check_prefix_invariance(md, noisy_strategy, cfg, cuts=["2024-01-06"], policy=policy, **kw)
