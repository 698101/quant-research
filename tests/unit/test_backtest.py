"""Implementation tests for qr.backtest.engine (task 4). Expected values are computed by hand in the comments."""
import numpy as np
import pandas as pd
import pytest

from qr.backtest.engine import (BacktestConfig, BacktestError, DelistingPolicy, run_backtest, run_cost_scenarios)
from qr.data.calendar import TradingCalendar
from qr.data.model import LookAheadError, MarketData, availability_at_close
from qr.data.quality import QualityPolicy, QualityStop, UniverseUnknownError, assess
from qr.data.sources import SyntheticConfig, SyntheticSource

CAL = TradingCalendar()
DATES = CAL.sessions("2024-01-02", "2024-01-12")  # Jan 2,3,4,5,8,9,10,11,12


def D(i):
    return DATES[i]


def market(prices: dict, volume=1e6, actions=None, end=None, **vol_overrides):
    """prices: symbol -> list of (open, close) per session from DATES[0]; None = no bar."""
    rows = []
    for sym, seq in prices.items():
        for i, oc in enumerate(seq):
            if oc is None:
                continue
            o, c = oc
            v = vol_overrides.get(f"{sym}{i}", volume)
            rows.append({"symbol": sym, "date": D(i), "open": o, "high": max(o, c), "low": min(o, c), "close": c,
                         "volume": v})
    bars = pd.DataFrame(rows)
    bars["available_at"] = availability_at_close(pd.DatetimeIndex(bars["date"]), CAL)
    return MarketData(bars, actions)


def members(*symbols, ends=None):
    ends = ends or {}
    return pd.DataFrame({"symbol": list(symbols), "start_date": [D(0)] * len(symbols),
                         "end_date": [ends.get(s, pd.NaT) for s in symbols]})


def weights(rows: dict):
    """rows: session index -> {symbol: weight}"""
    return pd.DataFrame([r for r in rows.values()], index=[D(i) for i in rows]).fillna(0.0)


def run(md, targets, mem, **cfg):
    kw = {k: cfg.pop(k) for k in ("delistings", "quality", "target_kind") if k in cfg}
    return run_backtest(md, targets, BacktestConfig(initial_cash=cfg.pop("cash", 10_000.0), **cfg), membership=mem,
                        **kw)


def value(r, i):
    return r.daily["value"].iloc[i]


# ----------------------------------------------------------------------------------------------- basics

def test_no_trade_portfolio_keeps_its_cash():
    md = market({"A": [(100, 100)] * 5})
    r = run(md, weights({0: {"A": 0.0}}), members("A"))
    assert (r.daily["value"] == 10_000.0).all() and r.trades.empty
    assert (r.daily["turnover"] == 0).all() and (r.daily["gross_exposure"] == 0).all()


def test_single_profitable_trade():
    # Decide at close D0 (100): 10,000 / 100 = 100 shares. Fill at D1 open 100. D1 close 110 -> value 11,000.
    # Decide at D1 close: target 0. Sell 100 at D2 open 105 -> cash 10,500, realised +500.
    md = market({"A": [(100, 100), (100, 110), (105, 104), (104, 104)]})
    r = run(md, weights({0: {"A": 1.0}, 1: {"A": 0.0}}), members("A"))
    assert r.trades["quantity"].tolist() == [100.0, -100.0]
    assert r.trades["price"].tolist() == [100.0, 105.0]
    assert value(r, 1) == 11_000.0 and value(r, 2) == 10_500.0 and value(r, 3) == 10_500.0
    assert r.daily["realized_pnl"].iloc[-1] == 500.0
    assert r.daily["unrealized_pnl"].iloc[1] == 1_000.0
    assert r.daily["turnover"].iloc[1] == pytest.approx(10_000 / 10_000) and r.daily["gross_exposure"].iloc[1] == 1.0


def test_single_losing_trade():
    md = market({"A": [(100, 100), (100, 90), (80, 85)]})
    r = run(md, weights({0: {"A": 1.0}, 1: {"A": 0.0}}), members("A"))
    assert value(r, 1) == 9_000.0 and value(r, 2) == 8_000.0
    assert r.daily["realized_pnl"].iloc[-1] == -2_000.0


def test_decision_and_execution_timestamps():
    md = market({"A": [(100, 100), (100, 110), (105, 104)]})
    for mode, t_exec in (("next_open", CAL.session_open(D(1))), ("next_close", CAL.session_close(D(1)))):
        r = run(md, weights({0: {"A": 1.0}}), members("A"), execution=mode)
        o = r.orders.iloc[0]
        assert o["decision_time"] == CAL.session_close(D(0)) and o["execution_time"] == t_exec
        assert (r.orders["execution_time"] > r.orders["decision_time"]).all()
    # next_close fills at the D1 close of 110: 10,000 / 100 = 100 shares cost 11,000 > cash -> 90 shares
    r = run(md, weights({0: {"A": 1.0}}), members("A"), execution="next_close")
    assert r.trades["price"].iloc[0] == 110.0 and r.trades["quantity"].iloc[0] == 90.0
    assert r.orders["status"].iloc[0] == "partial" and r.orders["reason"].iloc[0] == "insufficient cash"


def test_multi_asset_rebalancing():
    # D0 closes A 100, B 50; 50/50 of 10,000: A 50 sh, B 100 sh, filled at D1 opens (same) -> cash 0.
    # D1 closes A 120, B 40: value 6,000 + 4,000 = 10,000. Rebalance 25/75 at D1 prices:
    #   A target floor(2,500/120) = 20 (sell 30), B target floor(7,500/40) = 187 (buy 87).
    # D2 opens A 120, B 40: sell 30 x 120 = 3,600; buy 87 x 40 = 3,480 -> cash 120.
    md = market({"A": [(100, 100), (100, 120), (120, 130)], "B": [(50, 50), (50, 40), (40, 42)]})
    r = run(md, weights({0: {"A": 0.5, "B": 0.5}, 1: {"A": 0.25, "B": 0.75}}), members("A", "B"))
    assert r.positions.loc[D(1)].tolist() == [50.0, 100.0]
    assert r.positions.loc[D(2)].tolist() == [20.0, 187.0]
    assert r.daily["cash"].iloc[2] == pytest.approx(120.0)
    assert value(r, 2) == pytest.approx(120 + 20 * 130 + 187 * 42)
    assert r.daily["turnover"].iloc[2] == pytest.approx((3_600 + 3_480) / 10_000)
    assert r.trades.loc[r.trades.execution_time == CAL.session_open(D(2)), "symbol"].tolist() == ["A", "B"]  # sell first


# ----------------------------------------------------------------------------------------------- costs

def test_commission_spread_and_slippage():
    # 100 shares at 100 = 10,000 notional; 10 bps commission = 10, 5 bps half-spread = 5, 3 bps slippage = 3.
    md = market({"A": [(100, 100), (100, 100), (100, 100)]})
    r = run(md, weights({0: {"A": 1.0}}), members("A"), cash=20_036.0, commission_bps=10, half_spread_bps=5,
            slippage_bps=3)
    t = r.trades.iloc[0]
    assert t["quantity"] == 200.0  # floor(20,036 / 100); cost 20,000 + 36 = 20,036 exactly affordable
    assert r.daily["cash"].iloc[1] == pytest.approx(0.0, abs=1e-9)
    assert (t["commission"], t["spread_cost"], t["slippage_cost"]) == pytest.approx((20.0, 10.0, 6.0))
    # 200 x 100 + 36 = 20,036 > 20,000: scaled to floor(200 x 20,000/20,036) = 199 shares
    r = run(md, weights({0: {"A": 1.0}}), members("A"), cash=20_000.0, commission_bps=10, half_spread_bps=5,
            slippage_bps=3)
    t = r.trades.iloc[0]
    assert t["quantity"] == 199.0 and t["total_cost"] == pytest.approx(19_900 * 18 / 1e4)
    assert r.daily["cash"].iloc[1] == pytest.approx(20_000 - 19_900 - 35.82)
    assert value(r, 1) == pytest.approx(20_000 - 35.82) and r.daily["cost_addback_value"].iloc[1] == pytest.approx(20_000)


def test_per_share_commission_with_minimum():
    md = market({"A": [(100, 100), (100, 100), (100, 100)]})
    r = run(md, pd.DataFrame({"A": [10.0]}, index=[D(0)]), members("A"), target_kind="shares",
            commission_per_share=0.01, commission_min=1.0)
    assert r.trades["commission"].iloc[0] == 1.0  # 10 x 0.01 = 0.10 < minimum 1.00
    r = run(md, pd.DataFrame({"A": [90.0]}, index=[D(0)]), members("A"), target_kind="shares",
            commission_per_share=0.02, commission_min=1.0)
    assert r.trades["commission"].iloc[0] == pytest.approx(1.8)


def test_cost_scenarios_scale_costs_exactly():
    md = market({"A": [(100, 100), (100, 100), (100, 110)]})
    tg = pd.DataFrame({"A": [50.0]}, index=[D(0)])
    res = run_cost_scenarios(md, tg, BacktestConfig(initial_cash=10_000.0, commission_bps=10, half_spread_bps=5,
                                                    slippage_bps=5), membership=members("A"), target_kind="shares")
    base = res[1.0].daily["cum_costs"].iloc[-1]
    assert base == pytest.approx(5_000 * 20 / 1e4)
    for m in (2.0, 3.0):
        assert res[m].daily["cum_costs"].iloc[-1] == pytest.approx(m * base)
        drop = res[1.0].daily["value"].iloc[-1] - res[m].daily["value"].iloc[-1]
        assert drop == pytest.approx((m - 1) * base)  # identical trades: net value falls by the extra cost
        pd.testing.assert_series_equal(res[m].daily["cost_addback_value"], res[1.0].daily["cost_addback_value"])


# ----------------------------------------------------------------------------------------------- cash and fills

def test_insufficient_cash_after_overnight_gap():
    # Sized at the D0 close of 100 (100 shares) but D1 opens at 125: 10,000 / 125 = 80 shares affordable.
    md = market({"A": [(100, 100), (125, 125), (125, 125)]})
    r = run(md, weights({0: {"A": 1.0}}), members("A"))
    assert r.trades["quantity"].iloc[0] == 80.0 and r.daily["cash"].iloc[1] == 0.0
    o = r.orders.iloc[0]
    assert (o["requested"], o["filled"], o["status"], o["reason"]) == (100.0, 80.0, "partial", "insufficient cash")
    assert (r.daily["cash"] >= 0).all()


def test_volume_cap_uses_decision_bar_volume_only():
    # cap 10% of the D0 volume 300 = 30 shares; the D1 (execution day) volume is huge but unknown at decision.
    md = market({"A": [(100, 100), (100, 100), (100, 100)]}, A0=300.0, A1=1e12)
    r = run(md, weights({0: {"A": 1.0}}), members("A"), participation_cap=0.1)
    o = r.orders.iloc[0]
    assert (o["filled"], o["status"], o["reason"]) == (30.0, "partial", "volume cap")
    zero = market({"A": [(100, 100), (100, 100), (100, 100)]}, A0=0.0)
    r0 = run(zero, weights({0: {"A": 1.0}}), members("A"), participation_cap=0.1)
    assert r0.trades.empty and r0.orders["status"].iloc[0] == "unfilled"


def test_missing_execution_price_cancels_deterministically():
    md = market({"A": [(100, 100), None, (102, 103), (103, 103)]})
    r = run(md, weights({0: {"A": 1.0}, 2: {"A": 1.0}}), members("A"))
    first = r.orders.iloc[0]
    assert (first["status"], first["reason"], first["filled"]) == ("unfilled", "no execution price", 0.0)
    assert r.positions["A"].iloc[1] == 0.0
    # re-targeted at the D2 close: floor(10,000/103) = 97 shares at the D3 open of 103
    assert r.trades["quantity"].tolist() == [97.0] and r.trades["price"].tolist() == [103.0]
    nan_open = market({"A": [(100, 100), (np.nan, 100), (100, 100)]})
    assert run(nan_open, weights({0: {"A": 1.0}}), members("A")).orders["reason"].iloc[0] == "no execution price"


def test_stale_valuation_is_flagged():
    md = market({"A": [(100, 100), (100, 110), None, (120, 120)]})
    r = run(md, weights({0: {"A": 1.0}}), members("A"))
    assert value(r, 2) == 11_000.0 and r.daily["stale_positions"].iloc[2] == 1
    assert any("last available close" in a for a in r.assumptions)


# ----------------------------------------------------------------------------------------------- corporate actions

def test_split_and_dividend_accounting():
    # Hold 100 A from D1 open (100). D2 ex 2-for-1 split: 200 shares, opens 50, closes 51 -> value 10,200.
    # D3 ex-dividend 0.50 per (post-split) share: cash +100. D3 closes 50 -> value 200 x 50 + 100 = 10,100.
    acts = pd.DataFrame([
        {"symbol": "A", "ex_date": D(2), "kind": "split", "value": 2.0, "available_at": pd.Timestamp("2023-12-01", tz="UTC")},
        {"symbol": "A", "ex_date": D(3), "kind": "dividend", "value": 0.5, "available_at": pd.Timestamp("2023-12-01", tz="UTC")}])
    md = market({"A": [(100, 100), (100, 100), (50, 51), (50.5, 50), (50, 50)]}, actions=acts)
    r = run(md, weights({0: {"A": 1.0}}), members("A"))
    assert r.positions["A"].tolist() == [0.0, 100.0, 200.0, 200.0, 200.0]
    assert value(r, 1) == 10_000.0 and value(r, 2) == 10_200.0 and value(r, 3) == 10_100.0
    assert r.daily["cum_dividends"].iloc[-1] == 100.0
    ev = r.events
    assert ev["kind"].tolist() == ["split", "dividend"] and ev["cash"].tolist() == [0.0, 100.0]
    assert r.daily["realized_pnl"].iloc[-1] == 0.0  # splits create no P&L


def test_dividend_entitlement_requires_holding_before_ex_date():
    acts = pd.DataFrame([{"symbol": "A", "ex_date": D(1), "kind": "dividend", "value": 1.0,
                          "available_at": pd.Timestamp("2023-12-01", tz="UTC")}])
    md = market({"A": [(100, 100), (99, 99), (99, 99)]}, actions=acts)
    r = run(md, weights({0: {"A": 1.0}}), members("A"))  # bought at the ex-date open: not entitled
    assert r.daily["cum_dividends"].iloc[-1] == 0.0 and r.events.empty


def test_split_on_execution_day_scales_the_pending_order():
    # Sized at D0 close 100 -> 100 shares; 2-for-1 split at D1 open -> order becomes 200 shares at 50.
    acts = pd.DataFrame([{"symbol": "A", "ex_date": D(1), "kind": "split", "value": 2.0,
                          "available_at": pd.Timestamp("2023-12-01", tz="UTC")}])
    md = market({"A": [(100, 100), (50, 50), (50, 50)]}, actions=acts)
    r = run(md, weights({0: {"A": 1.0}}), members("A"), participation_cap=0.0001 * 2000, **{})
    t = r.trades.iloc[0]
    assert t["quantity"] == 200.0 and t["price"] == 50.0  # cap 0.2 x 1e6 x 2 is not binding


def test_synthetic_ground_truth_on_split_and_dividend_days():
    """With zero costs, a held position's value change equals holdings x (exp(r_t) - 1) on every day,
    including split and dividend days (dividends as cash)."""
    d = SyntheticSource(SyntheticConfig(seed=4, symbols=("X",), end="2020-06-30", splits=[("X", "2020-03-02", 3.0)],
                                        dividends=[("X", "2020-02-10", 0.04)])).load()
    md = MarketData(d.bars, d.actions)
    r = run_backtest(md, pd.DataFrame({"X": [1.0]}, index=[pd.Timestamp("2020-01-02")]),
                     BacktestConfig(initial_cash=1e6), membership=d.membership)
    lr = d.truth["log_returns"].set_index("date")["log_return"]
    daily = r.daily
    for day in (pd.Timestamp("2020-02-10"), pd.Timestamp("2020-03-02"), pd.Timestamp("2020-04-01")):
        k = daily.index.get_loc(day)
        hold_prev = daily["holdings"].iloc[k - 1]
        assert daily["value"].iloc[k] - daily["value"].iloc[k - 1] == pytest.approx(
            hold_prev * (np.exp(lr[day]) - 1), rel=1e-9)


# ----------------------------------------------------------------------------------------------- delisting

def test_delisting_settlement_policies():
    # Hold 100 A bought at 100; last listed session D2 closes at 80; settlement at the D3 open.
    md = market({"A": [(100, 100), (100, 90), (85, 80)], "B": [(10, 10)] * 5})
    mem = members("A", "B", ends={"A": D(2)})
    tg = weights({0: {"A": 1.0}})
    last = run(md, tg, mem, delisting=DelistingPolicy(unverified="cash"))
    ev = last.events.iloc[0]
    assert (ev["kind"], ev["time"], ev["value"], ev["cash"]) == ("delisting", CAL.session_open(D(3)), 80.0, 8_000.0)
    assert ev["source"] == "assumed: last close" and any("assumed" in a for a in last.assumptions)
    assert value(last, 3) == 8_000.0 and last.positions["A"].iloc[3] == 0.0
    half = run(md, tg, mem, delisting=DelistingPolicy("recovery", 0.5))
    assert value(half, 3) == 4_000.0
    bust = run(md, tg, mem, delisting=DelistingPolicy("recovery", 0.0, unverified="cash"))
    assert value(bust, 3) == 0.0 and bust.daily["realized_pnl"].iloc[-1] == -10_000.0
    verified = run(md, tg, mem, delistings=pd.DataFrame({"symbol": ["A"], "last_date": [D(2)],
                                                         "proceeds_per_share": [72.5]}))
    assert value(verified, 3) == 7_250.0 and verified.events["source"].iloc[0] == "verified proceeds"
    assert not any("delisting" in a for a in verified.assumptions)
    # the policy affects only the settlement, never earlier decisions or trades
    for other in (half, bust, verified):
        pd.testing.assert_frame_equal(other.trades, last.trades)
        pd.testing.assert_series_equal(other.daily["value"].iloc[:3], last.daily["value"].iloc[:3])


def test_no_exit_before_delisting_is_known():
    md = market({"A": [(100, 100), (100, 90), (85, 80)], "B": [(10, 10)] * 5})
    r = run(md, weights({0: {"A": 1.0}, 1: {"A": 1.0}, 2: {"A": 1.0}}), members("A", "B", ends={"A": D(2)}))
    assert r.trades["quantity"].tolist() == [100.0]  # no sale on D1/D2 although the delisting is in the data
    assert r.orders.loc[r.orders.reason == "ineligible", "symbol"].tolist() == []


# ----------------------------------------------------------------------------------------------- universe and quality

def test_quality_exclusion_exits_point_in_time():
    # A's D2 close is NaN: quality excludes A from the D2 close; the held position exits at the D3 open.
    md = market({"A": [(100, 100), (100, 101), (101, np.nan), (102, 102), (103, 103)], "B": [(10, 10)] * 5})
    r = run(md, weights({0: {"A": 1.0}}), members("A", "B"))
    exit_order = r.orders[r.orders.reason == "ineligible: exit"].iloc[0]
    assert exit_order["decision_time"] == CAL.session_close(D(2))
    assert r.trades["quantity"].tolist() == [100.0, -100.0] and r.trades["price"].iloc[1] == 102.0
    capped = run(md, weights({0: {"A": 1.0}}), members("A", "B"), participation_cap=0.5)
    assert capped.trades["quantity"].tolist() == [100.0, -100.0]  # forced exits respect the cap, not blocked by it
    r2 = run(md, weights({0: {"A": 1.0}}), members("A", "B"), ineligible_action="hold")
    assert r2.trades["quantity"].tolist() == [100.0]


def test_ineligible_buys_are_rejected_and_universe_must_be_known():
    md = market({"A": [(100, 100)] * 3, "B": [(10, 10)] * 3})
    r = run(md, weights({0: {"A": 0.5, "B": 0.5}}), members("A"))
    rej = r.orders[r.orders.status == "rejected"]
    assert rej[["symbol", "reason"]].values.tolist() == [["B", "ineligible"]]
    with pytest.raises(UniverseUnknownError):
        run(md, weights({0: {"A": 1.0}}), None)
    s = run(md, weights({0: {"A": 1.0}}), None, allow_static_universe=True)
    assert s.survivorship == "static universe: BIASED" and any("BIASED" in a for a in s.assumptions)


def test_quality_stop_and_mismatched_decision():
    md = market({"A": [(100, 100), (100, 100), (100, 200), (200, 200)]})
    with pytest.raises(QualityStop):
        rep = assess(md.full_history(), md.all_actions(), members("A"))
        run(md, weights({0: {"A": 1.0}}), members("A"),
            quality=rep.apply(QualityPolicy(overrides={"unexplained_jump": "stop"})))
    other = market({"A": [(100, 100), (100, 100)]})
    rep = assess(other.full_history(), other.all_actions(), members("A")).apply()
    with pytest.raises(BacktestError, match="different data"):
        run(md, weights({0: {"A": 1.0}}), members("A"), quality=rep)


# ----------------------------------------------------------------------------------------------- inputs

@pytest.mark.parametrize("tg, match", [
    (pd.DataFrame({"A": [0.7], "B": [0.7]}, index=[D(0)]), "sum"),
    (pd.DataFrame({"A": [np.nan]}, index=[D(0)]), "finite"),
    (pd.DataFrame({"A": [-0.1]}, index=[D(0)]), "non-negative"),
    (pd.DataFrame({"Z": [0.1]}, index=[D(0)]), "unknown"),
    (pd.DataFrame({"A": [0.1]}, index=[pd.Timestamp("2024-01-06")]), "not a session"),
])
def test_invalid_targets(tg, match):
    md = market({"A": [(100, 100)] * 3, "B": [(10, 10)] * 3})
    with pytest.raises(BacktestError, match=match):
        run(md, tg, members("A", "B"))


def test_invalid_configuration():
    with pytest.raises(BacktestError):
        BacktestConfig(execution="same_close")
    with pytest.raises(BacktestError):
        BacktestConfig(participation_cap=1.5)
    with pytest.raises(BacktestError):
        DelistingPolicy("recovery", 1.5)
    md = market({"A": [(100, 100)] * 3})
    with pytest.raises(BacktestError, match="at or before"):
        run(md, weights({0: {"A": 1.0}}), members("A"), decision_lag="18h")  # decision after the next open


# ----------------------------------------------------------------------------------------------- look-ahead

def momentum_signal(ctx):
    """Generic test signal (not a strategy): equal weight on symbols whose adjusted close rose over 5 bars."""
    hist = ctx.view.adjusted_bars(ctx.eligible)
    w = {}
    for sym, g in hist.groupby("symbol"):
        if len(g) > 5 and g["adj_close"].iloc[-1] > g["adj_close"].iloc[-6]:
            w[sym] = 1.0
    n = len(w)
    return {s: 0.95 / n for s in w} if n else {}


def synthetic_run(bars, d, **cfg):
    md = MarketData(bars, d.actions)
    return run_backtest(md, momentum_signal, BacktestConfig(initial_cash=1e6, commission_bps=1, half_spread_bps=2,
                                                            slippage_bps=1, participation_cap=0.05, **cfg),
                        membership=d.membership)


def test_future_data_perturbation_does_not_change_the_past():
    d = SyntheticSource(SyntheticConfig(seed=9, end="2020-08-31", splits=[("SYN0", "2020-04-01", 2.0)],
                                        dividends=[("SYN1", "2020-03-02", 0.02)])).load()
    base = synthetic_run(d.bars, d)
    assert len(base.trades) > 20
    cut = pd.Timestamp("2020-05-15")                       # decisions up to the close of the cut date
    nxt = CAL.next_session(cut)
    bars = d.bars.copy()
    rng = np.random.default_rng(1)
    later = bars["date"] > nxt
    for c in ("open", "high", "low", "close"):
        bars.loc[later, c] *= rng.uniform(0.5, 1.5, later.sum())
    bars.loc[later, "high"] = bars.loc[later, ["open", "high", "low", "close"]].max(axis=1)
    bars.loc[later, "low"] = bars.loc[later, ["open", "high", "low", "close"]].min(axis=1)
    on_next = bars["date"] == nxt                           # execution day: everything except the open changes
    bars.loc[on_next, "close"] *= 1.3
    bars.loc[on_next, "high"] = bars.loc[on_next, ["open", "close", "high"]].max(axis=1)
    bars.loc[later | on_next, "volume"] *= 7.0
    pert = synthetic_run(bars, d)
    t_cut = CAL.session_close(cut)
    o1 = base.orders[base.orders.decision_time <= t_cut].reset_index(drop=True)
    o2 = pert.orders[pert.orders.decision_time <= t_cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(o1, o2)
    e_cut = CAL.session_open(nxt)
    pd.testing.assert_frame_equal(base.trades[base.trades.execution_time <= e_cut].reset_index(drop=True),
                                  pert.trades[pert.trades.execution_time <= e_cut].reset_index(drop=True))
    pd.testing.assert_series_equal(base.daily["value"].loc[:cut], pert.daily["value"].loc[:cut])
    assert not base.daily["value"].loc[nxt:].equals(pert.daily["value"].loc[nxt:])  # the perturbation mattered


def test_signals_cannot_read_ahead():
    md = market({"A": [(100, 100)] * 4})
    seen = []

    def peek(ctx):
        with pytest.raises(LookAheadError):
            ctx.view.bars(end=CAL.next_session(ctx.date))
        seen.append(ctx.view.bars()["date"].max())
        return {"A": 1.0}

    run(md, peek, members("A"))
    assert seen == list(DATES[:4])


# ----------------------------------------------------------------------------------------------- identities

def test_accounting_identities_hold_throughout():
    d = SyntheticSource(SyntheticConfig(seed=21, end="2021-06-30", splits=[("SYN0", "2020-04-01", 2.0)],
                                        dividends=[("SYN1", "2020-03-02", 0.02), ("SYN1", "2020-09-01", 0.02)],
                                        delistings=[("SYN2", "2021-02-26")])).load()
    r = synthetic_run(d.bars, d, commission_min=1.0)
    x = r.daily
    np.testing.assert_allclose(x["value"], x["cash"] + x["holdings"], rtol=1e-12)
    np.testing.assert_allclose(x["value"] - 1e6, x["realized_pnl"] + x["unrealized_pnl"] + x["cum_dividends"]
                               - x["cum_costs"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(x["cost_addback_value"] - x["value"], x["cum_costs"], rtol=1e-12)
    assert (x["cash"] >= 0).all() and (r.positions >= 0).all().all()
    # cash conservation: initial - buys + sells - costs + dividends + delisting proceeds
    t = r.trades
    flows = (-(t["quantity"] * t["price"]).sum() - t["total_cost"].sum() + r.events["cash"].sum())
    assert x["cash"].iloc[-1] == pytest.approx(1e6 + flows, abs=1e-6)
    assert x["cum_costs"].iloc[-1] == pytest.approx(t["total_cost"].sum())
    assert (r.trades["notional"] > 0).all()
    assert "delisting" in set(r.events["kind"]) or r.positions["SYN2"].iloc[-1] == 0


def test_backtest_is_deterministic():
    d = SyntheticSource(SyntheticConfig(seed=9, end="2020-06-30")).load()
    a, b = synthetic_run(d.bars, d), synthetic_run(d.bars, d)
    pd.testing.assert_frame_equal(a.daily, b.daily)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    pd.testing.assert_frame_equal(a.orders, b.orders)
