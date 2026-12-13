"""Synthetic re-review cases. Run from pinned archive with PYTHONPATH=. python -B <script>."""
import hashlib
import json
import math
import os
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from qr.backtest.engine import BacktestConfig, BacktestError, DelistingPolicy, run_backtest, run_cost_scenarios
from qr.backtest.invariance import check_prefix_invariance
from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData
from qr.data.quality import QualityPolicy, assess
from qr.data.sources import CacheIntegrityError, DataCache, SyntheticConfig, SyntheticSource
from qr.metrics import MetricsConfig, MetricsInputError, compute_metrics, cost_sensitivity, downside_deviation, sortino_ratio

CAL = TradingCalendar()
D = CAL.sessions("2024-01-08", "2024-01-19")
O, C = CAL.session_opens(D), CAL.session_closes(D)


def bar(s, i, p=10, *, v=1000, t=None, low=None):
    return (s, D[i], p, p, p if low is None else low, p, v, C[i] if t is None else t)


def other(n):
    return [bar("B", i) for i in range(n)]


def bars(rows):
    return pd.DataFrame(rows, columns="symbol date open high low close volume available_at".split())


def membership(*rows):
    return pd.DataFrame([(s, D[i], pd.NaT if j is None else D[j]) for s, i, j in rows],
                        columns="symbol start_date end_date".split())


def actions(*rows):
    return pd.DataFrame([(s, D[i], k, v, t) for s, i, k, v, t in rows],
                        columns="symbol ex_date kind value available_at".split())


def delist(*rows):
    return pd.DataFrame([(s, D[i], p, t) for s, i, p, t in rows],
                        columns="symbol last_date proceeds_per_share available_at".split())


def config(m=None, execution="next_open", cash=100, mode="cash", recovery=1):
    delisting = DelistingPolicy(unverified=mode)
    if recovery != 1:
        delisting = DelistingPolicy(method="recovery", recovery_fraction=recovery, unverified=mode)
    return BacktestConfig(initial_cash=cash, execution=execution, allow_static_universe=m is None, delisting=delisting)


def run(rows, strategy, *, m=None, a=None, dl=None, target_kind="weights", **kwargs):
    return run_backtest(MarketData(bars(rows), a), strategy, config(m, **kwargs), membership=m, delistings=dl, target_kind=target_kind)


def buy_a(ctx):
    return {"A": 1.0} if ctx.date == D[0] else None


def raises(error, match, call):
    try:
        call()
    except error as exc:
        assert match in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f"expected {error.__name__}: {match}")


def timing():
    for execution in ("next_open", "next_close"):
        for m in (None, membership(("A", 0, None), ("B", 0, None))):
            seen = []

            def factory(seed):
                def strategy(ctx):
                    if ctx.date == D[1]:
                        assert ctx.view.bars("A").date.tolist() == [D[0]]
                        seen.append((ctx.cash, ctx.positions.copy()))
                        return {"B": 1} if ctx.cash == 0 else None
                    return buy_a(ctx)
                return strategy

            def data(vol):
                return MarketData(bars([bar("A", 0), bar("A", 1, v=vol, t=C[1] + pd.Timedelta(hours=1)),
                                       bar("A", 2)] + other(3) + [bar("B", 3, 20)]))

            cfg = config(m, execution)
            full, zero = [run_backtest(data(v), factory(0), cfg, membership=m) for v in (100, 0)]
            assert seen[:2] == [(0.0, {"A": 10.0}), (100.0, {})]
            assert full.positions.loc[D[2], "B"] == 10 and zero.positions.loc[D[2], "B"] == 0
            assert (full.daily.value.iloc[-1], zero.daily.value.iloc[-1]) == (200, 100)
            assert check_prefix_invariance(data(100), factory, cfg, cuts=[D[1]], membership=m) == 1
        print("R01", execution, "callback cash 0/100, next B trade 10/0, terminal NAV 200/100, replay returns 1")

    seen = []
    def watch(ctx):
        if ctx.date == D[2]:
            seen.append(ctx.cash)
        return buy_a(ctx)

    rows = [bar("A", 0), bar("A", 1)] + other(4)
    m = membership(("A", 0, 1), ("B", 0, None))
    run(rows, watch, m=m)
    run(rows + [bar("A", 2, t=C[2] + pd.Timedelta(hours=1))], watch, m=m)
    assert seen == [100, 0]
    print("R01 presumed settlement: same decision-time records, callback cash 100/0")


def terminal():
    rows = [bar("A", i) for i in range(4)]
    a = actions(("A", 2, "dividend", 2, O[8]))
    dl = delist(("A", 3, 3, O[8]))
    plain, future = run(rows, buy_a), run(rows, buy_a, a=a, dl=dl)
    pd.testing.assert_frame_equal(plain.daily, future.daily)
    assert plain.unsettled.empty and future.unsettled.expected_cash.tolist() == [20, 30]
    assert plain.assumptions != future.assumptions
    print("R02 terminal NAV 100 in both; undisclosed-at-cutoff dividend $20 and proceeds $30 appear in artifacts")
    late = actions(("A", 2, "split", 2, O[8]))
    print("R02 fail-closed:", raises(BacktestError, "while a position or order depends on it",
                                      lambda: run(rows, buy_a, a=late)))
    rows = [bar("A", 0), bar("A", 1)] + other(7)
    dl = delist(("A", 1, 2, O[5]))
    run(rows, buy_a, dl=dl)
    print("R02 preflight:", raises(BacktestError, "has bars after its delisting date",
                                     lambda: run(rows + [bar("A", 3, t=O[8])], buy_a, dl=dl)))


def recovery():
    rows = [bar("A", 0), bar("A", 1), bar("A", 3, 20), bar("A", 4, 20)] + other(7)
    m = membership(("A", 0, 1), ("A", 3, 4), ("B", 0, None))
    targets = pd.DataFrame({"A": [10., 5.]}, index=D[[0, 3]])
    for mode, nav, q, pay in [("cash", 120, 5, 20), ("claim", 140, 10, 40)]:
        res = run(rows, targets, m=m, dl=delist(("A", 4, 4, O[5])), cash=200, mode=mode, target_kind="shares")
        e = res.events.iloc[-1]
        assert (res.daily.value.iloc[-1], e.shares_before, e.cash) == (nav, q, pay)
        assert res.unsettled.empty
        print("R03", mode, "terminal NAV", nav, "latest recovery pays", pay, "on", q, "shares")
        both = delist(("A", 1, 2, O[5]), ("A", 4, 4, O[6]))
        print("R03 both recoveries:", raises(BacktestError, "has bars after its delisting date",
                                               lambda: run(rows, targets, m=m, dl=both, cash=200, mode=mode, target_kind="shares")))
    overwritten = run(rows, targets, m=m, dl=delist(("A", 4, 4, O[6])), cash=200, target_kind="shares")
    assert overwritten.events.cash.tolist() == [100, 100, -80]
    assert overwritten.daily.value.iloc[-1] == 120 and overwritten.unsettled.empty
    print("R03 cash overwrite: two $100 estimates, only latest true-up of -$80")
    res = run([bar("A", 0), bar("A", 1)] + other(5), buy_a,
              m=membership(("A", 0, 1), ("B", 0, None)), dl=delist(("A", 1, 2, O[6])))
    assert res.unsettled.empty and res.daily.cash.iloc[-1] == 100
    print("R03 single episode with eventual $80 downward true-up is absent from unsettled")


def execution():
    for mode in ("next_open", "next_close"):
        rows = [bar("A", 0), bar("A", 1), bar("A", 3), *other(3), bar("B", 3, 20)]
        targets = pd.DataFrame({"A": [1., 0.], "B": [0., 1.]}, index=D[:2])
        a, b = [run(rows + [bar("A", 2, low=x)], targets, execution=mode) for x in (10, 11)]
        assert (a.daily.value.iloc[-1], b.daily.value.iloc[-1]) == (200, 100)
        assert list(a.trades.quantity) == [10, -10, 10]
        assert not (b.trades.symbol == "B").any()
        print("R04", mode, "only A low changes: terminal NAV 200/100, B buy 10/0")
    sized = run([bar("A", 0), bar("A", 1, v=1), bar("A", 2)], buy_a)
    assert sized.trades.quantity.item() == 10 and any("not achievable" in x for x in sized.assumptions)
    print("R04 filled 10 shares on reported daily volume 1, flagged")


def scenarios():
    def factory_for(symbol):
        def factory(seed):
            def strategy(ctx):
                return {symbol: 1.0} if ctx.date == D[0] else None
            return strategy
        return factory

    rows = [bar("A", 0), bar("A", 1), bar("A", 2, 20), *other(2), bar("B", 2, 5)]
    def scenario(factory):
        return run_cost_scenarios(MarketData(bars(rows)), config=config(), strategy_factory=factory, multipliers=(0, 1))
    a, b = [scenario(factory_for(s)) for s in ("A", "B")]
    assert a[0].identity == b[1].identity
    assert cost_sensitivity({0: a[0], 1: b[1]}).loc[1, "cost_drag_total_return"] == 1.5
    build = 0
    def shared(seed):
        nonlocal build
        build += 1
        return factory_for("A" if build % 2 else "B")(seed)
    assert cost_sensitivity(scenario(shared)).loc[1, "cost_drag_total_return"] == 1.5
    print("R05 mixed independent results and alternating factory both report 150 pp cost drag at zero costs")


def ledger(res):
    cash = res.config.initial_cash
    qty, basis = {}, {}
    realized = dividends = costs = 0.
    for day in res.daily.index:
        for e in res.events.itertuples():
            if CAL.local_date(e.time) != day:
                continue
            cash += e.cash
            s = e.symbol
            if e.kind == "split":
                qty[s] *= e.value
                basis[s] /= e.value
            elif e.kind == "dividend":
                dividends += e.cash
            elif e.kind == "delisting":
                realized += e.cash - qty.pop(s) * basis.pop(s)
            elif e.kind == "delisting_true_up":
                realized += e.cash
            else:
                assert e.kind == "delisting_claim"
        for t in res.trades.itertuples():
            if CAL.local_date(t.execution_time) != day:
                continue
            s, q = t.symbol, t.quantity
            cash -= q * t.price + t.total_cost
            costs += t.total_cost
            old = qty.get(s, 0.)
            if q > 0:
                basis[s] = (old * basis.get(s, 0.) + q * t.price) / (old + q)
            else:
                realized -= q * (t.price - basis[s])
            qty[s] = old + q
            if qty[s] == 0:
                del qty[s], basis[s]
        marks = res.marks[res.marks.date == day]
        assert set(marks.symbol) == set(qty)
        holdings = unrealized = 0.
        for m in marks.itertuples():
            s = m.symbol
            np.testing.assert_allclose([qty[s], basis[s]], [m.shares, m.average_cost], rtol=1e-12, atol=1e-12)
            holdings += qty[s] * m.mark
            unrealized += qty[s] * (m.mark - basis[s])
        fields = ["cash", "holdings", "value", "realized_pnl", "unrealized_pnl", "cum_dividends", "cum_costs"]
        np.testing.assert_allclose(res.daily.loc[day, fields].to_numpy(float),
                                   [cash, holdings, cash + holdings, realized, unrealized, dividends, costs],
                                   rtol=1e-12, atol=1e-12)


def combined_and_metrics():
    rows = [bar("A", 0), bar("A", 1)] + other(7)
    m = membership(("A", 0, 2), ("B", 0, None))
    a = actions(("A", 2, "split", 2, O[2]), ("A", 2, "dividend", 1, O[5]))
    dl = delist(("A", 2, 2, O[6]))
    for mode in ("cash", "claim"):
        r = run(rows, buy_a, m=m, a=a, dl=dl, mode=mode)
        assert list(r.daily.value) == [100, 100, 100, 100, 100, 120, 60]
        assert list(r.events.cash) == ([0, 100, 20, -60] if mode == "cash" else [0, 0, 20, 40])
        assert r.daily.realized_pnl.iloc[-1] == -60
        ledger(r)
        zero = run(rows, buy_a, m=m, a=a, dl=dl, mode=mode, recovery=0)
        assert list(zero.daily.value) == [100, 100, 100, 0, 0, 20, 60]
        ledger(zero)
        print("R06", mode, "ledger ties; metrics rejects recoverable zero:",
              raises(MetricsInputError, "recovers from zero", lambda: compute_metrics(pd.Series([100, *zero.daily.value]))))
    ret, mar = pd.Series([0., .5], index=[1, 2]), pd.Series([1e160, 0.], index=[1, 2])
    with np.errstate(over="ignore"):
        assert math.isinf(downside_deviation(ret, mar=mar, periods_per_year=1))
        assert sortino_ratio(ret, mar=mar, periods_per_year=1) == 0.
        r = compute_metrics(pd.Series([100, 100, 150]), MetricsConfig(periods_per_year=1), mar=mar)
    assert math.isnan(r["downside_deviation"]) and r["sortino"] == 0.
    print("R06 extreme downside expected", 1e160/math.sqrt(2), "and Sortino", -1/math.sqrt(2),
          "actual inf and -0.0; report reason", r.undefined["downside_deviation"])
    assert compute_metrics([100, 100 - 5e-11, 80, 100]).drawdowns.duration_periods.tolist() == [2]


def quality():
    b = bars([bar("A", 0, 100), bar("A", 1, 120, t=C[3]), bar("A", 2, 150), *other(4)])
    def detail(report):
        f = report.findings
        x = f[(f.symbol == "A") & (f.date == D[2]) & (f.check == "unexplained_jump")
              & (f.known_at <= C[3]) & (f.resolved_at.isna() | (C[3] < f.resolved_at))]
        return x.detail.item()
    for m in (None, membership(("A", 0, None), ("B", 0, None))):
        full = detail(assess(b, membership=m))
        without_late = detail(assess(b[b.available_at < C[3]], membership=m))
        assert full == without_late and "0.405" in full
    print("R07 active detail", full, "after delayed prior close; correct log return", math.log(150/120))

    prices = bars([bar("A", 0, 100), bar("A", 1, 50), bar("A", 2, 50)])
    split = actions(("A", 1, "split", 2, C[2]))
    q = assess(prices, split, membership(("A", 0, None)))
    f = q.findings
    j = f[f.check == "unexplained_jump"].iloc[0]
    e = f[f.check == "jump_explained_late"].iloc[0]
    assert (j.known_at, j.resolved_at, e.known_at) == (C[1], C[2], C[2])
    p = q.apply(QualityPolicy(overrides={"unexplained_jump": "exclude"}))
    assert p.eligible_symbols(C[1]) == [] and p.eligible_symbols(C[2]) == ["A"]
    adjusted = MarketData(prices, split)
    assert adjusted.as_of(C[1]).adjusted_bars().adj_close.tolist() == [100, 50]
    assert adjusted.as_of(C[2]).adjusted_bars().adj_close.tolist() == [50, 50, 50]
    print("F03 changed test is correct: visible raw decline 50%, explained economic move 0% on publication")


def delayed_mark():
    seen = []
    def watch(ctx):
        if ctx.date == D[3]:
            seen.append((ctx.prices["A"], ctx.value))
        return buy_a(ctx)

    rows = [bar("A", 0), bar("A", 1), bar("A", 2, 20, t=O[3] + pd.Timedelta(hours=1)), *other(6)]
    res = run(rows, watch)
    assert seen == [(20., 200.)]
    assert res.daily.value.loc[D[2]:].tolist() == [100.]*4
    assert (res.marks.loc[res.marks.date == D[3], "mark_session"].item(),
            res.marks.loc[res.marks.date == D[3], "mark"].item()) == (D[1], 10)
    a = actions(("A", 4, "dividend", 12, O[4]))
    print("R08 timely available late close is $20, marked NAV $100 vs observable $200; valid $12 dividend:",
          raises(BacktestError, "not below the last price 10.0", lambda: run(rows, watch, a=a)))


def prefix_controls():
    m = membership(("A", 0, None), ("B", 0, None))
    base = [bar("A", i, 10 + i) for i in range(6)] + other(6)
    future = [bar("A", 3, 75, v=123, t=C[4]), bar("A", 5, 125)] + other(6)[3:]
    past = [row for row in base if row[1] <= D[2]]
    runs = [run(base, buy_a, m=m),
            run(past + future, buy_a, m=membership(("A", 0, 4), ("B", 0, None)),
                a=actions(("A", 4, "dividend", 1, O[4])),
                dl=delist(("B", 5, 2, O[6]))),
            run(past, buy_a, m=m)]
    for r in runs[1:]:
        for name in ("daily", "positions"):
            pd.testing.assert_frame_equal(getattr(runs[0], name).loc[:D[2]], getattr(r, name).loc[:D[2]])
        for name, column, cutoff in [("orders", "execution_time", C[2]), ("trades", "execution_time", C[2]),
                                      ("marks", "date", D[2]), ("events", "time", C[2])]:
            a, b = getattr(runs[0], name), getattr(r, name)
            pd.testing.assert_frame_equal(a[a[column] <= cutoff].reset_index(drop=True),
                                          b[b[column] <= cutoff].reset_index(drop=True), check_dtype=False, check_exact=True)
    print("Control: future OHLCV changes/removal/delay, membership end, action and proceeds preserve earlier ledger")


def sources():
    source = SyntheticSource(SyntheticConfig(seed=41, start=str(D[0].date()), end=str(D[-1].date()),
                             listings=(("SYN0", str(D[0].date())),),
                             delistings=(("SYN0", str(D[-1].date())),)))
    for fmt in ("csv", "parquet"):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            a, b = DataCache(first, fmt), DataCache(second, fmt)
            data, repeat = a.get_or_load(source), b.get_or_load(source)
            key = source.cache_key()
            assert data.fingerprint == repeat.fingerprint == a.load(key).fingerprint
            assert data.truth_fingerprint == repeat.truth_fingerprint == a.load(key).truth_fingerprint
            assert set(data.truth["events"].kind) == {"listing", "delisting"}
            p, q = a.entry(key), b.entry(key)
            for f in p.iterdir():
                assert f.read_bytes() == (q / f.name).read_bytes()
            events = p / f"truth_events.{fmt}"
            events.write_bytes(events.read_bytes() + b"!")
            raises(CacheIntegrityError, "missing or modified", lambda: a.load(key))
            if os.name != "nt":
                events.unlink()
                events.symlink_to(q / events.name)
                raises(CacheIntegrityError, "not a regular file", lambda: a.load(key))
            if fmt == "csv":
                events.unlink()
                altered = (q / events.name).read_bytes().replace(b"delisting", b"listing")
                events.write_bytes(altered)
                path = p / "manifest.json"
                manifest = json.loads(path.read_text())
                manifest["files"]["truth_events"]["sha256"] = hashlib.sha256(altered).hexdigest()
                path.write_text(json.dumps(manifest))
                raises(CacheIntegrityError, "truth fingerprint mismatch", lambda: a.load(key))
    print("F12/F13/F18 cold/warm truth, exact bytes on repeat, truth checksums and boundary events")


if __name__ == "__main__":
    for case in (timing, terminal, recovery, execution, scenarios, combined_and_metrics, quality, delayed_mark, prefix_controls, sources):
        case()
