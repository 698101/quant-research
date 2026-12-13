"""Regression tests for the independent audit of 131ed61, one block per finding (F01 to F18).

The fixtures are the auditor's (docs/audit/131ed61), the expected values are the corrected ones. The auditor's script
asserts the defects and is therefore expected to fail on corrected code.
"""
import gc
import math
import types
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qr.backtest.engine import (BacktestConfig, BacktestError, DelistingPolicy, UnobservableActionError, run_backtest,
                                run_cost_scenarios, same_result)
from qr.data.calendar import TradingCalendar
from qr.data.model import ACTION_COLUMNS, LookAheadError, MarketData, SchemaError
from qr.data.quality import QualityPolicy, assess
from qr.data.sources import CacheIntegrityError, CsvSource, DataCache, SyntheticConfig, SyntheticSource
from qr.metrics import MetricsConfig, MetricsInputError, compute_metrics, cost_sensitivity, gross_net_report

CAL = TradingCalendar()
D = pd.bdate_range("2024-01-08", periods=8)
CASH = BacktestConfig(initial_cash=100)
NONE = (None, None, 0)  # no bar


def bars(prices, symbol="A"):
    """One item per session: price, (open, close, volume) or None for no bar."""
    rows = [p if isinstance(p, tuple) else (p, p, 1000) for p in prices]
    return pd.DataFrame([dict(symbol=symbol, date=D[i], open=o, high=max(o, c) * 1.01, low=min(o, c) * .99, close=c,
                              volume=v, available_at=CAL.session_close(D[i]))
                         for i, (o, c, v) in enumerate(rows) if o is not None])


def members(*rows):
    return pd.DataFrame(rows or (("A", D[0], pd.NaT),), columns=["symbol", "start_date", "end_date"])


def actions(*rows):
    return pd.DataFrame(rows, columns=ACTION_COLUMNS)


def run(b, t, a=None, m=None, config=CASH, **kw):
    return run_backtest(MarketData(b, a), t, config, membership=members() if m is None else m, **kw)


def buy_first(c):
    return {"A": 1} if c.date == D[0] else None


def final(r):
    return float(r.daily["value"].iloc[-1])


# ------------------------------------------------------------------------------------------------ F01

def reachable(root):
    """Every object reachable from root through Python references, without entering modules, classes or functions."""
    skip = (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType, types.FrameType)
    seen, stack = {}, [root]
    while stack:
        o = stack.pop()
        if id(o) in seen or isinstance(o, skip):
            continue
        seen[id(o)] = o
        stack.extend(gc.get_referents(o))
        if isinstance(o, np.ndarray) and o.base is not None:
            stack.append(o.base)
    return list(seen.values())


def test_F01_context_holds_no_reference_to_unpublished_records():
    future = 777.25
    b = pd.concat([bars([10, 11, future, future]), bars([10, 12, future, future], "B")])
    a = actions(("A", D[3], "dividend", 0.123, CAL.session_open(D[3])))
    seen = []

    def spy(ctx):
        if ctx.date == D[1]:
            objects = reachable(ctx)
            assert not any(isinstance(o, MarketData) for o in objects)
            for o in objects:
                if isinstance(o, np.ndarray) and o.dtype.kind == "f":
                    assert not np.isin(o, [future, future * 1.01, future * .99, 0.123]).any()
            assert ctx.view.bars()["date"].max() == D[1] and ctx.view.actions().empty
            with pytest.raises(LookAheadError):
                ctx.view.bars(end=D[2])
            seen.append(len(objects))
        return None

    run(b, spy, a, members(("A", D[0], pd.NaT), ("B", D[0], pd.NaT)))
    assert len(seen) == 1 and seen[0] > 50


def test_F01_context_is_detached():
    """What a strategy does to its context does not reach the engine or the dataset."""
    b = bars([10, 11, 12, 13])

    def vandal(ctx):
        ctx.view._bars.loc[:, ["open", "close"]] = 1.0
        ctx.positions["A"], ctx.cash = 1e9, 1e9
        ctx.prices["A"] = 0.01
        return {"A": 1} if ctx.date == D[0] else None

    data = MarketData(b)
    r = run_backtest(data, vandal, CASH, membership=members())
    assert final(r) == final(run(b, buy_first))
    assert data.full_history()["close"].tolist() == [10, 11, 12, 13]


def test_F01_precomputed_targets_are_labelled_as_unverified():
    r = run(bars([10, 10, 10]), pd.DataFrame({"A": [1.0]}, index=[D[0]]))
    assert any("provenance is not verified" in x for x in r.assumptions)


# ------------------------------------------------------------------------------------------------ F02, F03

def test_F02_later_volume_changes_neither_eligibility_nor_an_earlier_fill():
    b = bars([10] * 7)
    b[["high", "low"]] = 10.
    b["volume"] = [1000, 0, 0, 0, 1000, 1000, 1000]
    b.loc[6, ["open", "high", "low", "close"]] = 5.
    t = CAL.session_close(D[3])
    for data in (b, b[b.available_at <= t]):
        assert assess(data, membership=members()).apply().eligible_symbols(t) == ["A"]
    changed = b.copy()
    changed.loc[5, ["open", "high", "low", "close"]] = 9.
    results = [run(x, lambda c: {"A": 1} if c.date == D[3] else None) for x in (b, changed)]
    assert [r.trades["quantity"].tolist() for r in results] == [[10], [10]]
    assert [final(r) for r in results] == [50, 50]


def test_F03_late_split_late_bar_and_late_dividend_basis_do_not_rewrite_exclusions():
    def eligible(b, a, m, policy, t):
        full = assess(b, a, m).apply(policy).eligible_symbols(t)
        known = assess(b[b.available_at <= t], None if a is None else a[a.available_at <= t], m).apply(policy)
        assert full == known.eligible_symbols(t)
        return full

    b = bars([10, 5, 5.1, 5.2, 5.3])
    t, late = CAL.session_close(D[1]), CAL.session_close(D[4])
    jump = QualityPolicy(overrides={"unexplained_jump": "exclude"})
    split = actions(("A", D[1], "split", 2, late))
    assert eligible(b, split, members(), jump, t) == []
    assert eligible(b, split, members(), jump, late) == ["A"]

    both = members(("A", D[0], pd.NaT), ("B", D[0], pd.NaT))
    gap = pd.concat([bars([10, NONE, 10]), bars([10, 10, 10], "B")], ignore_index=True)
    gap.loc[gap.date.eq(D[1]), "available_at"] = late
    missing = QualityPolicy(overrides={"missing_bar": "exclude"})
    eligible(gap, None, both, missing, CAL.session_close(D[2]))

    # a 6.00 dividend against a 10.00 prior close is possible; only the hidden split would make it look impossible
    a = actions(("A", D[1], "dividend", 6, t), ("A", D[1], "split", 2, late))
    assert eligible(b, a, members(), QualityPolicy(), t) == ["A"]


# ------------------------------------------------------------------------------------------------ F04

def test_F04_late_dividend_is_entitled_on_the_ex_date_but_spendable_after_its_announcement():
    b = bars([10, 11, 10, 10, 10, 10])
    a = actions(("A", D[2], "dividend", 1, CAL.session_close(D[3])))
    cash_seen = {}

    def strat(c):
        cash_seen[c.date] = c.cash
        if c.date == D[2]:
            return {"A": 1}  # tries to spend whatever is there
        return buy_first(c)

    r = run(b, strat, a)
    assert r.trades["quantity"].tolist() == [9]                      # $1 buys nothing; the hidden $9 is not used
    assert [cash_seen[D[i]] for i in range(1, 6)] == [1, 1, 1, 10, 10]
    assert r.events[["kind", "cash", "last_session"]].values.tolist() == [["dividend", 9, D[2]]]
    assert r.events["time"].iloc[0] == CAL.session_open(D[4])
    assert any("booked at their announcement" in x for x in r.assumptions)


def test_F04_late_dividend_belongs_to_the_ex_date_holder():
    """Sold after the ex-date but before the announcement: still paid on the 10 shares held at the ex-date."""
    a = actions(("A", D[2], "dividend", 1, CAL.session_close(D[3])))
    r = run(bars([10] * 5), lambda c: {"A": {D[0]: 1, D[2]: 0}[c.date]} if c.date in (D[0], D[2]) else None, a)
    assert r.trades["quantity"].tolist() == [10, -10]
    assert r.daily["value"].tolist() == [100, 100, 100, 100, 110]
    bought_later = run(bars([10] * 5), lambda c: {"A": 1} if c.date == D[2] else None, a)
    assert bought_later.events.empty


def test_F04_dividend_announced_after_the_sample_is_reported_as_unsettled():
    r = run(bars([10, 11, 10]), buy_first, actions(("A", D[2], "dividend", 1, CAL.session_close(D[2]))))
    assert r.events.empty and final(r) == 91
    assert r.unsettled[["kind", "expected_cash"]].values.tolist() == [["dividend pending payment", 9]]


def test_F04_hidden_split_does_not_change_the_decision_price():
    b = bars([10, 5, 5, 5.1])
    b.loc[1, "available_at"] = CAL.session_open(D[2])
    a = actions(("A", D[1], "split", 2, CAL.session_close(D[3])))
    seen = []
    run(b, lambda c: seen.append(c.prices["A"]), a)
    assert seen[1] == 10                                             # the basis that the strategy can verify


@pytest.mark.parametrize("decide", [D[0], D[1]])
def test_F04_hidden_split_of_a_position_or_order_is_refused(decide):
    a = actions(("A", D[2], "split", 2, CAL.session_close(D[3])))
    with pytest.raises(UnobservableActionError, match="announced only after the open"):
        run(bars([10, 10, 5, 5]), lambda c: {"A": 1} if c.date == decide else None, a)
    assert run(bars([10, 10, 5, 5]), lambda c: None, a).events.empty  # unaffected portfolios run


# ------------------------------------------------------------------------------------------------ F05

BAD_OPEN = dict(open=1.0, high=10.1, low=9.0, close=10.0)  # the open is below the session's low


@pytest.mark.parametrize("execution", ["next_open", "next_close"])
@pytest.mark.parametrize("change, reason", [
    (BAD_OPEN, "inadmissible execution record: incoherent prices"),
    (dict(high=9.9), "inadmissible execution record: incoherent prices"),
    (dict(high=np.inf), "inadmissible execution record: incoherent prices"),
    (dict(low=np.nan), "inadmissible execution record: incoherent prices"),
    (dict(low=-1.0), "inadmissible execution record: incoherent prices"),
    (dict(volume=0), "no trading: zero volume"),
    (dict(volume=np.nan), "inadmissible execution record: invalid volume"),
    (dict(volume=-5), "inadmissible execution record: invalid volume"),
    (dict(available_at=CAL.session_close(D[2])), "no execution price"),
])
def test_F05_inadmissible_records_never_fill_whatever_the_policy_says(change, reason, execution):
    b = bars([10, 10, 11])
    b["volume"] = b["volume"].astype(float)
    for k, v in change.items():
        b.loc[1, k] = v
    lenient = QualityPolicy(overrides={c: "flag" for c in ("invalid_ohlc", "missing_price", "nonpositive_price",
                                                           "nonfinite_price", "invalid_volume")})
    q = assess(b, membership=members()).apply(lenient)
    r = run(b, buy_first, quality=q, config=replace(CASH, execution=execution, participation_cap=.5))
    assert r.trades.empty and r.orders["reason"].tolist() == [reason] and final(r) == 100


def test_F05_incoherent_close_is_not_a_valuation_mark():
    b = bars([10, 10, 10])
    b.loc[2, "close"] = 50.0                                         # above the session's high
    r = run(b, buy_first)
    assert final(r) == 100 and r.marks["status"].tolist() == ["close", "stale"]


def test_F05_suspicious_but_coherent_prices_stay_executable():
    r = run(bars([10, 30, 30]), buy_first)                            # +200% overnight: flagged, not impossible
    assert r.trades["price"].tolist() == [30]


def test_F05_fills_are_clipped_to_reported_volume():
    r = run(bars([10, (10, 10, 4), 10]), buy_first)
    assert r.trades.quantity.tolist() == [4]
    assert r.orders.reason.tolist() == ["session volume"]


# ------------------------------------------------------------------------------------------------ F06

M2 = members(("A", D[0], D[1]), ("B", D[0], pd.NaT))
TOTAL_LOSS = replace(CASH, delisting=DelistingPolicy("recovery", 0))


def test_F06_later_bars_do_not_change_an_earlier_settlement():
    b = pd.concat([bars([10, 10, NONE, NONE, 5]), bars([10] * 5, "B")])
    without, with_later = (run(x, buy_first, m=M2, config=TOTAL_LOSS) for x in (b[b.date < D[4]], b))
    assert without.daily["value"].tolist() == [100, 100, 0, 0]
    assert with_later.daily["value"].tolist() == [100, 100, 0, 0, 0]
    assert any("presumed" in x for x in with_later.assumptions)


def test_F06_index_exit_with_continued_trading_is_not_a_delisting():
    r = run(pd.concat([bars([10, 10, 11, 12]), bars([10] * 4, "B")]), buy_first, m=M2, config=TOTAL_LOSS)
    assert r.events.empty and r.trades["price"].tolist() == [10, 12]  # sold as ineligible on the next open


def verified(last, proceeds, *available):
    d = {"symbol": ["A"], "last_date": [last], "proceeds_per_share": [proceeds]}
    return pd.DataFrame({**d, "available_at": list(available)} if available else d)


def test_F06_settlement_beyond_the_sample_is_reported():
    r = run(bars([10, 10]), buy_first, m=members(("A", D[0], D[1])), delistings=verified(D[1], 0.0))
    assert final(r) == 100 and r.events.empty
    row = r.unsettled.iloc[0]
    assert (row["symbol"], row["marked_value"], row["expected_cash"]) == ("A", 100, 0)
    assert any("terminal value excludes" in x for x in r.assumptions)


def test_F06_proceeds_are_used_only_from_their_publication():
    b = pd.concat([bars([10, 10]), bars([10] * 5, "B")])
    late = verified(D[1], 2.0, CAL.session_close(D[2]))
    estimate = replace(CASH, delisting=DelistingPolicy("recovery", .5, unverified="cash"))
    r = run(b, buy_first, m=M2, config=estimate, delistings=late)
    assert r.daily["value"].tolist() == [100, 100, 50, 20, 20]       # estimate, then true-up to the real proceeds
    assert r.events["kind"].tolist() == ["delisting", "delisting_true_up"]
    claim = replace(CASH, delisting=DelistingPolicy("recovery", .5, unverified="claim"))
    r = run(b, buy_first, m=M2, config=claim, delistings=late)
    assert r.daily["value"].tolist() == [100, 100, 50, 20, 20]
    assert r.daily["cash"].tolist() == [100, 0, 0, 20, 20]           # an estimate is never spendable cash
    assert r.daily["delisted_claims"].tolist() == [0, 0, 50, 0, 0]
    undated = run(b, buy_first, m=M2, delistings=verified(D[1], 2.0))
    assert undated.daily["value"].tolist() == [100, 100, 20, 20, 20]
    assert any("without available_at" in x for x in undated.assumptions)


def test_F06_true_up_never_creates_negative_cash():
    b = pd.concat([bars([10, 10]), bars([10] * 5, "B")])

    def spend(c):
        return {"B": 1} if c.date == D[2] else buy_first(c)

    with pytest.raises(BacktestError, match="already spent"):
        run(b, spend, m=M2, config=replace(CASH, delisting=DelistingPolicy(unverified="cash")), delistings=verified(D[1], 0.0, CAL.session_close(D[3])))


# ------------------------------------------------------------------------------------------------ F07, F08

@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_F07_decisions_must_precede_the_next_open(execution):
    b = bars([10, 11, 10, 10])
    for lag, ok in (("17h29min", True), ("17h30min", False), ("18h", False)):  # 16:00 to 09:30 is 17h30min
        cfg = replace(CASH, execution=execution, decision_lag=lag)
        if ok:
            run(b, lambda c: None, config=cfg)
        else:
            with pytest.raises(BacktestError, match="at or before"):
                run(b, lambda c: None, config=cfg)


class OneShot:
    def __init__(self, seed=0):
        self.traded = False

    def __call__(self, c):
        if not self.traded:
            self.traded = True
            return {"A": 1}


FEE = BacktestConfig(initial_cash=100, commission_min=1)
RISE = MarketData(bars([10, 10, 19]))


def test_F08_every_cost_scenario_starts_with_a_new_strategy():
    r = run_cost_scenarios(RISE, config=FEE, strategy_factory=OneShot, membership=members())
    assert [final(r[m]) for m in (0., 1., 2., 3.)] == [190, 180, 179, 178]
    assert gross_net_report(r)["attribution"]["cost_drag_total_return"] == pytest.approx(.10)
    reordered = run_cost_scenarios(RISE, config=FEE, strategy_factory=OneShot, multipliers=(3, 0, 2, 1),
                                   membership=members())
    assert all(same_result(r[m], reordered[m]) for m in r)


def test_F08_shared_state_is_refused_or_detected():
    shared = OneShot()
    with pytest.raises(BacktestError, match="cannot be shared"):
        run_cost_scenarios(RISE, shared, FEE, membership=members())
    with pytest.raises(BacktestError, match="same strategy instance"):
        run_cost_scenarios(RISE, config=FEE, strategy_factory=lambda seed: shared, membership=members())

    class Global(OneShot):
        memory = {}

        def __call__(self, c):
            self.memory["n"] = self.memory.get("n", 0) + 1           # leaks through the class
            return {"A": 1 / self.memory["n"]}

    with pytest.raises(BacktestError, match="not reproducible"):
        run_cost_scenarios(RISE, config=FEE, strategy_factory=Global, membership=members())


def test_F08_report_compares_only_matching_runs():
    good = run_cost_scenarios(RISE, config=FEE, strategy_factory=OneShot, membership=members())
    bare = {m: run_backtest(RISE, OneShot(), replace(FEE, cost_multiplier=m), membership=members()) for m in (0., 1.)}
    with pytest.raises(MetricsInputError, match="unverified"):
        cost_sensitivity(bare)
    other_data = run_cost_scenarios(MarketData(bars([10, 10, 18])), config=FEE, strategy_factory=OneShot,
                                    membership=members())
    with pytest.raises(MetricsInputError, match="data"):
        cost_sensitivity({0.: good[0.], 1.: other_data[1.]})
    other_config = run_cost_scenarios(RISE, config=replace(FEE, slippage_bps=1), strategy_factory=OneShot,
                                      membership=members())
    with pytest.raises(MetricsInputError, match="config"):
        cost_sensitivity({0.: good[0.], 1.: other_config[1.]})
    other_seed = run_cost_scenarios(RISE, config=FEE, strategy_factory=OneShot, seed=1, membership=members())
    with pytest.raises(MetricsInputError, match="targets"):
        cost_sensitivity({0.: good[0.], 1.: other_seed[1.]})


# ------------------------------------------------------------------------------------------------ F09, F10

def test_F09_drawdown_starts_at_the_last_peak_and_runs_to_the_last_valuation():
    p = compute_metrics([100, 100, 80, 100, 100, 90])
    assert p.drawdowns["peak_period"].tolist() == [1, 4]
    assert p.drawdowns["duration_periods"].tolist() == [2, 1] and p["longest_drawdown_periods"] == 2
    ruin = compute_metrics([100, 50, 0, 0, 0])
    assert ruin["max_drawdown_duration"] == 4 and ruin["observations"] == 2 and ruin["max_drawdown"] == 1
    assert ruin["in_drawdown_at_end"] and ruin["current_drawdown"] == 1


def test_F10_extreme_values_give_finite_metrics_or_a_stated_reason():
    p = compute_metrics([1., 1e160, 1.], MetricsConfig(periods_per_year=1))
    # returns 1e160 and -1: mean 5e159, sample standard deviation 1e160 / sqrt(2), ratio 1 / sqrt(2)
    assert p["annualised_volatility"] == pytest.approx(1e160 / math.sqrt(2))
    assert p["sharpe"] == pytest.approx(1 / math.sqrt(2)) and p["total_return"] == 0
    with pytest.raises(MetricsInputError, match="floating-point range"):
        compute_metrics([1e-250, 1e250])
    grow = compute_metrics([1e-200, 1., 1e200], MetricsConfig(periods_per_year=1))  # total 1e400, CAGR 1e200
    assert math.isnan(grow["total_return"]) and "range" in grow.undefined["total_return"]
    assert grow["cagr"] == pytest.approx(1e200)
    r = compute_metrics([1., 1e-20, 1.], MetricsConfig(periods_per_year=1))
    assert r["total_return"] == 0 and r.drawdowns["recovered"].tolist() == [True] and not r["in_drawdown_at_end"]
    for rep in (p, grow, r):
        bad = [k for k, v in rep.metrics.items() if isinstance(v, float) and not math.isfinite(v)]
        assert set(bad) <= set(rep.undefined) and not any(math.isinf(rep.metrics[k]) for k in bad)


def test_F10_sensitivity_table_states_why_a_metric_is_undefined():
    flat = run_cost_scenarios(RISE, pd.DataFrame({"A": [0.]}, index=[D[0]]), FEE, (0, 1), membership=members())
    assert "sharpe: zero volatility" in cost_sensitivity(flat)["undefined"].iloc[0]


# ------------------------------------------------------------------------------------------------ F11 to F13, F18

@pytest.mark.parametrize("bad", ['"10\n"', "1_000", " 10", "10 ", "١٠"])
def test_F11_numbers_must_match_the_whole_field(tmp_path, bad):
    f = tmp_path / "bars.csv"
    f.write_bytes(f"symbol,date,open,high,low,close,volume\nA,2024-01-08,{bad},11,9,10,100\n".encode())
    with pytest.raises(SchemaError):
        CsvSource(f, publication_lag="0min").load()


@pytest.mark.parametrize("config", [dict(seed=7),              # no events at all
                                    dict(seed=7, splits=(("SYN0", "2020-03-02", 2),))])
def test_F12_cache_keeps_truth_and_rejects_redirected_files(tmp_path, config):
    s = SyntheticSource(SyntheticConfig(**config))
    cache = DataCache(tmp_path / "cache", fmt="csv")
    cold, warm = cache.get_or_load(s), cache.get_or_load(s)
    assert set(cold.truth) == set(warm.truth)
    for k in cold.truth:
        pd.testing.assert_frame_equal(cold.truth[k], warm.truth[k], check_exact=True)
    entry = cache.entry(s.cache_key())
    truth_files = [p for p in entry.iterdir() if "truth" in p.name]
    assert truth_files
    raw = truth_files[0].read_bytes()
    truth_files[0].write_bytes(raw + b"\n")
    with pytest.raises(CacheIntegrityError):
        cache.load(s.cache_key())
    truth_files[0].write_bytes(raw)
    f = entry / "bars.csv"
    (tmp_path / "copy.csv").write_bytes(f.read_bytes())
    f.unlink()
    try:
        f.symlink_to(tmp_path / "copy.csv")
    except OSError:
        pytest.skip("no permission to create symbolic links")
    with pytest.raises(CacheIntegrityError):
        cache.load(s.cache_key())


def test_F13_delisting_on_the_last_session_is_recorded():
    out = SyntheticSource(SyntheticConfig(seed=7, symbols=("A",), start=str(D[0].date()), end=str(D[3].date()),
                                          delistings=(("A", str(D[3].date())),))).load()
    assert out.membership["end_date"].iloc[0] == D[3]
    assert "delisting" in out.truth["events"]["kind"].tolist()


def test_F18_synthetic_cache_key_is_bound_to_the_generator_environment(monkeypatch):
    import qr.data.sources as sources
    s = SyntheticSource(SyntheticConfig(seed=7))
    here = s.cache_key()
    assert s.cache_key() == here
    other = {**sources.generator_identity(), "numpy": "0.0"}
    monkeypatch.setattr(sources, "generator_identity", lambda: other)
    assert SyntheticSource(SyntheticConfig(seed=7)).cache_key() != here


# ------------------------------------------------------------------------------------------------ F14 to F17

def test_F14_marks_make_unrealised_pnl_replayable():
    a, b = (run(bars([10, (10, 11, 1000), last]), buy_first) for last in (12, 9))
    assert a.trades.equals(b.trades) and a.marks["mark"].tolist() == [11, 12] and b.marks["mark"].tolist() == [11, 9]
    for r in (a, b):
        unreal = (r.marks["shares"] * (r.marks["mark"] - r.marks["average_cost"])).groupby(r.marks["date"]).sum()
        assert unreal.tolist() == r.daily["unrealized_pnl"].iloc[1:].tolist()


def test_F14_stale_marks_name_their_source():
    r = run(pd.concat([bars([10, 10, NONE, 12]), bars([1] * 4, "B")]), buy_first,
            m=members(("A", D[0], pd.NaT), ("B", D[0], pd.NaT)))
    row = r.marks[r.marks["date"] == D[2]].iloc[0]
    assert (row["status"], row["mark_session"], row["mark_available_at"]) == ("stale", D[1], CAL.session_close(D[1]))


def test_F15_quality_decision_must_use_the_same_calendar():
    b, m = bars([10, 11, 12]), members(("A", D[0], D[1]))
    for other in (TradingCalendar(tz="Asia/Tokyo"), TradingCalendar(holidays=frozenset({"2024-07-04"}))):
        q = assess(b, membership=m, calendar=other).apply()
        with pytest.raises(BacktestError, match="different exchange calendar"):
            run(b, lambda c: None, m=m, quality=q)


def test_F16_a_coherent_reversal_does_not_force_a_sale():
    r = run(bars([100, 80, 100, (100, 60, 1000)]), buy_first)
    assert final(r) == 80 and len(r.trades) == 1


def test_F17_dividend_after_a_split_without_a_bar():
    a = actions(("A", D[1], "split", 2, CAL.session_open(D[1])), ("A", D[2], "dividend", 5, CAL.session_open(D[2])))
    v = MarketData(bars([100, NONE, 45]), a).as_of(CAL.session_close(D[2])).adjusted_bars()
    assert v["adj_close"].tolist() == pytest.approx([45, 45])        # 100 / 2 x (1 - 5/50)
    r = run(bars([100, 100, NONE, 45]), buy_first,
            actions(("A", D[2], "split", 2, CAL.session_open(D[2])), ("A", D[3], "dividend", 5, CAL.session_open(D[3]))))
    assert final(r) == 100                                           # 2 shares x 45 + 2 x 5
