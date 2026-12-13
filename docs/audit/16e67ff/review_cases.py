"""Independent review cases for 16e67ff. Synthetic, hand-calculated. Run from a clean archive: PYTHONPATH=. python -B <this file>.
Assertions under N1-N3 state the DEFECTIVE behaviour observed at 16e67ff; they must fail once it is corrected.
Assertions under R01-R08 state the correct values."""
import math
import sys

import numpy as np
import pandas as pd

from qr.backtest.engine import (BacktestConfig, BacktestError, DelistingPolicy, _strategy_digest, run_backtest,
                                run_cost_scenarios)
from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData
from qr.data.quality import assess
from qr.metrics import MetricsInputError, compute_metrics, cost_sensitivity, downside_deviation, sortino_ratio

CAL = TradingCalendar()
D = CAL.sessions("2024-01-08", "2024-01-31")
O, C, H = CAL.session_opens(D), CAL.session_closes(D), pd.Timedelta(hours=1)


def bar(s, i, p=10, v=1000, t=None, low=None):
    return (s, D[i], p, p, p if low is None else low, p, v, C[i] if t is None else t)


def frame(rows, columns):
    return pd.DataFrame(rows, columns=columns.split())


def bars(rows):
    return frame(rows, "symbol date open high low close volume available_at")


def mem(*r):
    return frame([(s, D[i], pd.NaT if j is None else D[j]) for s, i, j in r], "symbol start_date end_date")


def verified(*r):
    return frame([(s, D[i], p, t) for s, i, p, t in r], "symbol last_date proceeds_per_share available_at")


def act(*r):
    return frame([(s, D[i], k, v, t) for s, i, k, v, t in r], "symbol ex_date kind value available_at")


def once(symbol):
    return lambda c: {symbol: 1.0} if c.date == D[0] else None


def go(rows, strategy=None, m=None, a=None, dl=None, mode="claim", cash=100, kind="weights", **kw):
    cfg = BacktestConfig(initial_cash=cash, allow_static_universe=m is None, delisting=DelistingPolicy(unverified=mode), **kw)
    return run_backtest(MarketData(bars(rows), a), strategy if strategy is not None else once("A"), cfg, membership=m,
                        delistings=dl, target_kind=kind)


def nav(r):
    return r.daily.value.round(9).tolist()


def refused(call):
    try:
        call()
    except (BacktestError, MetricsInputError) as exc:
        return str(exc)
    raise AssertionError("expected a refusal")


B = [bar("B", i) for i in range(12)]


def n1_lost_recovery():
    """Buy 10 A at $10 with $100. A leaves the universe on one session and trades for the last time on another. Verified
    proceeds of $4 per share are published later. Correct terminal NAV: 10 x 4 = $40."""
    for mode in ("claim", "cash"):
        grid = []
        for ended in range(1, 5):
            for last in range(1, 5):
                r = go([bar("A", i) for i in range(last + 1)] + B, m=mem(("A", 0, ended), ("B", 0, None)),
                       dl=verified(("A", last, 4, O[8])), mode=mode, ineligible_action="hold")
                grid.append(r.daily.value.iloc[-1])
                assert grid[-1] == (40 if ended == last else 100)
                assert len(r.unsettled) == (ended != last) and not any("match" in x for x in r.assumptions)
        print("N1", mode, "terminal NAV, rows = membership end 1..4, columns = last trade 1..4, correct 40 everywhere:",
              np.array(grid).reshape(4, 4).tolist())
    # default exit policy; the same facts published before the presumption settle correctly
    rows, m = [bar("A", 0), bar("A", 1), bar("A", 2)] + B, mem(("A", 0, 1), ("B", 0, None))
    late, early = go(rows, m=m, dl=verified(("A", 2, 4, O[6]))), go(rows, m=m, dl=verified(("A", 2, 4, O[3])))
    assert (nav(late)[-1], nav(early)[-1]) == (100, 40)
    print("N1 notice after / before the presumption: terminal NAV", nav(late)[-1], "/", nav(early)[-1])
    print("N1 encoding last_date = membership end instead:", refused(lambda: go(rows, m=m, dl=verified(("A", 1, 4, O[6])))))
    # ranking reversal: A pays $1 per share, B falls 30%. Correct: X 10, Y 70
    fall = rows[:3] + [bar("B", i, 10 if i < 4 else 7) for i in range(10)]
    x, y = [go(fall, once(s), m=m, dl=verified(("A", 2, 1, O[6]))) for s in "AB"]
    assert (nav(x)[-1], nav(y)[-1]) == (100, 70)
    print("N1 ranking: X holds A", nav(x)[-1], "Y holds B", nav(y)[-1], "| correct 10 and 70")
    # two estates of one symbol. $200 buys 10 A at $10, later 5 A at $20. Correct: 10 x 2 + 5 x 4 = $40
    rows = [bar("A", 0), bar("A", 1), bar("A", 2), bar("A", 4, 20), bar("A", 5, 20)] + B
    targets = pd.DataFrame({"A": [10., 5.]}, index=D[[0, 4]])
    for mode in ("claim", "cash"):
        r = go(rows, targets, m=mem(("A", 0, 1), ("A", 4, 5), ("B", 0, None)), mode=mode, cash=200, kind="shares",
               dl=verified(("A", 2, 2, O[8]), ("A", 5, 4, O[7])), ineligible_action="hold")
        assert nav(r)[-1] == 120
        print("N1 two estates", mode, "terminal NAV", nav(r)[-1], "| correct 40")


def n2_claim_ignores_later_close():
    """A's last close is $5, published an hour after the open that presumed the delisting. The strategy sees $5, the claim
    stays at $10. The same data without a presumption is marked at $5."""
    rows = [bar("A", 0), bar("A", 1), bar("A", 2, 5, t=O[3] + H)] + B
    r, live = go(rows, m=mem(("A", 0, 1), ("B", 0, None))), go(rows)
    assert dict(r.snapshots.prices.iloc[4])["A"] == 5 and nav(r)[-1] == 100 and nav(live)[-1] == 50
    print("N2 NAV with claim", nav(r)[-1], "live lot", nav(live)[-1], "| visible last close 5, 10 shares")


def n3_one_delisting_voids_cost_report():
    """Every bar on time and coherent. A delists. A daily rebalanced strategy has an order in A for the first missing day."""
    rows = [bar("A", i, 10 + .1 * i, 1e6) for i in range(5)] + [bar("B", i, 10 - .1 * i, 1e6) for i in range(9)]
    r = run_cost_scenarios(MarketData(bars(rows)), config=BacktestConfig(initial_cash=1e5, commission_bps=10), multipliers=(0, 1),
                           strategy_factory=lambda seed: (lambda c: {s: .45 for s in c.eligible}),
                           membership=mem(("A", 0, 4), ("B", 0, None)))
    assert r[1].execution_uncertain
    print("N3 cost report after one ordinary delisting:", refused(lambda: cost_sensitivity(r)))


def stateful(seed):
    state = {"last": None}

    def strategy(c):
        state["last"] = (0.37, "x", 12345.678)
        return {"B": 0.37}
    return strategy


def stateful_twin(seed):                    # a definition that nothing has called yet
    state = {"last": None}

    def strategy(c):
        state["last"] = (0.41, "y", 54321.123)
        return {"B": 0.41}
    return strategy


def n4_unstable_strategy_digest():
    """marshal output depends on reference counts, so a legitimate strategy changes identity by being called."""
    before = _strategy_digest(stateful_twin, stateful_twin(0), 0)
    kept = stateful_twin(0)
    kept(None)
    after = _strategy_digest(stateful_twin, stateful_twin(0), 0)
    changed = "changed" if before != after else "unchanged here, depends on how the module was loaded"
    print("N4 identity of one definition after being called:", changed)
    print("N4 numpy parameter:", refused(lambda: _strategy_digest(once, (lambda w: lambda c: {"A": w[0]})(np.array([.4])), 0)))


def n4_false_refusal():
    run = lambda: run_cost_scenarios(MarketData(bars(B)), config=BacktestConfig(allow_static_universe=True), multipliers=(0, 1),
                                     strategy_factory=stateful)
    try:
        run()
        print("N4 cost scenarios on Python", sys.version.split()[0], "accepted")
    except BacktestError as exc:
        print("N4 cost scenarios on Python", sys.version.split()[0], "REFUSED:", exc)


def r_cases():
    rotate = lambda c: ({"B": 1} if c.cash == 0 else None) if c.date == D[1] else once("A")(c)
    for ex in ("next_open", "next_close"):
        ends = [nav(go([bar("A", 0), bar("A", 1, v=v, t=C[1] + H), bar("A", 2)] + B[:3] + [bar("B", 3, 20)], rotate, execution=ex))[-1]
                for v in (100, 0)]
        assert ends == [100, 100]
    print("R01 delayed confirmation, volume 100 / 0: NAV", ends)
    rows = [bar("A", i) for i in range(4)]
    hidden = go(rows, a=act(("A", 2, "dividend", 2, O[8])), dl=verified(("A", 3, 3, O[8])))
    assert hidden.unsettled.empty and hidden.assumptions == go(rows).assumptions and nav(hidden)[-1] == 100
    print("R02 unpublished dividend and proceeds absent from every output")
    one = go([bar("A", 0), bar("A", 1, v=1), bar("A", 2)])
    assert one.trades.quantity.tolist() == [1] and one.daily.cash.iloc[-1] == 90
    print("R04 one reported share, one filled")

    def scenario(factory):
        return run_cost_scenarios(MarketData(bars([bar("A", 0), bar("A", 1), bar("A", 2, 20)] + B[:2] + [bar("B", 2, 5)])), multipliers=(0, 1),
                                  config=BacktestConfig(initial_cash=100, allow_static_universe=True), strategy_factory=factory)
    a, b = scenario(lambda seed: once("A")), scenario(lambda seed: once("B"))
    refused(lambda: cost_sensitivity({0: a[0], 1: b[1]}))
    turn = iter("ABABABAB")
    refused(lambda: scenario(lambda seed: once(next(turn))))
    assert cost_sensitivity(a).cost_drag_total_return.tolist() == [0, 0]
    print("R05 mixed experiments and alternating factory refused; zero-cost drag 0")
    q = compute_metrics(pd.Series([100., 100, 100, 100, 0, 0, 20, 60]), allow_recovery=True)
    assert math.isclose(q["total_return"], -.4) and q["max_drawdown"] == 1 and math.isclose(q["cagr"], .6 ** 36 - 1)
    ret, mar = pd.Series([0., .5], index=[1, 2]), pd.Series([1e160, 0.], index=[1, 2])
    assert math.isclose(downside_deviation(ret, mar, 1), 1e160 / math.sqrt(2)) and math.isclose(sortino_ratio(ret, mar, 1), -1 / math.sqrt(2))
    print("R06 total return -40%, drawdown 100%, CAGR 0.6^(252/7)-1; Sortino -0.7071")
    f = assess(bars([bar("A", 0, 100), bar("A", 1, 120, t=C[3]), bar("A", 2, 150)] + B[:4])).findings
    f = f[(f.check == "unexplained_jump") & (f.date == D[2])].sort_values("known_at")
    assert f.known_at.tolist() == [C[2], C[3]] and "0.2231" in f.detail.iloc[-1] and f.resolved_at.iloc[0] == C[3]
    print("R07 evidence re-dated:", f.detail.tolist())
    r = go([bar("A", 0), bar("A", 1), bar("A", 2, 20, t=O[3] + H)] + B[:6], a=act(("A", 4, "dividend", 12, O[4])))
    assert nav(r) == [100, 100, 100, 200, 320, 320]
    print("R08 late $20 close: NAV", nav(r))


if __name__ == "__main__":
    n4_false_refusal()                      # first: later calls change the reference counts
    for case in (n1_lost_recovery, n2_claim_ignores_later_close, n3_one_delisting_voids_cost_report,
                 n4_unstable_strategy_digest, r_cases):
        case()
