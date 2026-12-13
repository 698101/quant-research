"""Random-market oracle for round three, derived from docs/audit/16e67ff/review_fuzz.py. It adds verified last trading dates that
differ from the membership end, pairs claims with payments by episode, and recomputes every claim mark independently.
Run from the archive root: PYTHONPATH=. python -B docs/fuzz_round3.py <start> <count>"""
import sys, collections, warnings
import numpy as np, pandas as pd
from qr.backtest.engine import BacktestConfig, BacktestError, DelistingPolicy, run_backtest
from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData
from qr.data.quality import QualityPolicy, assess
warnings.filterwarnings("ignore")
CAL = TradingCalendar(); D = CAL.sessions("2024-01-08", "2024-02-09"); n = len(D)
O, C = CAL.session_opens(D), CAL.session_closes(D); H = pd.Timedelta(hours=1); S = list("ABCD")
from qr.data.quality import CHECKS
FLAG = {k: "flag" for k, c in CHECKS.items() if c.severity == "error"}

def pub(r, i):
    x = r.random()
    if x < .7: return C[i]
    if x < .85: return C[i] + r.integers(1, 10) * H            # after the decision, before the next open
    k = min(i + int(r.integers(1, 4)), n - 1); return (O[k] if r.random() < .5 else O[k] + 2 * H) if k > i else C[i] + H

def market(seed):
    r = np.random.default_rng(seed); rows, acts, mem, dl = [], [], [], []
    for s in S:
        p = 20.; eps = [(0, None)]
        if s == "C": e = int(r.integers(5, 10)); eps = [(0, e), (int(r.integers(e + 3, 16)), None)]
        if s == "D": e = int(r.integers(6, 15)); eps = [(0, e)]
        for a, b in eps:
            gone = b is not None and r.random() < .8
            off = int(r.integers(-2, 3)) if b is not None and gone else 0
            mem.append((s, D[a], pd.NaT if b is None else D[min(max(a, b + off), b + 2)]))
            for i in range(a, n if b is None else (b + 1 if gone or s == "C" else n)):
                if r.random() < .08 and i > a:
                    v = float(r.choice([2., .5])); p /= v
                    acts.append((s, D[i], "split", v, O[i] - H))
                elif r.random() < .1 and i > a:
                    late = r.random() < .5; k = min(i + int(r.integers(1, 5)), n - 1)
                    acts.append((s, D[i], "dividend", round(.03 * p, 3), O[k] + H if late and k > i else O[i] - H))
                op = p * float(np.exp(r.normal(0, .01))); p *= float(np.exp(r.normal(0, .03)))
                if r.random() < .05: continue
                hi, lo = max(op, p) * 1.01, min(op, p) * .99
                x = r.random(); vol = float(r.integers(5, 400)) if x < .9 else (0. if x < .95 else 1.)
                if r.random() < .03: lo = hi * 1.1
                rows.append((s, D[i], op, hi, lo, p, vol, pub(r, i)))
            if gone and r.random() < .7 and b + 1 < n:
                dl.append((s, D[b], round(p * r.random(), 2), O[min(b + int(r.integers(1, 7)), n - 1)] - H))
    bars = pd.DataFrame(rows, columns="symbol date open high low close volume available_at".split())
    a = pd.DataFrame(acts, columns="symbol ex_date kind value available_at".split())
    m = pd.DataFrame(mem, columns="symbol start_date end_date".split())
    d = pd.DataFrame(dl, columns="symbol last_date proceeds_per_share available_at".split())
    return bars, a, m, d, r

class Strat:
    """Stateful, stochastic; records everything it is shown."""
    def __init__(self, seed): self.r = np.random.default_rng(seed); self.seen = {}; self.k = 0
    def __call__(self, c):
        self.seen[c.date] = repr((c.decision_time, c.eligible, sorted(c.positions.items()), c.cash, c.value, sorted(c.prices.items()),
            c.reserved_cash, c.pending_symbols, c.claims, {s: c.view.bars(s).to_csv() for s in S}, c.view.adjusted_bars().to_csv()))
        self.k += 1; w = self.r.dirichlet(np.ones(len(S))) * .97; go = self.r.random() < .6
        mom = {s: p for s, p in c.prices.items()}
        w = w * np.array([1.2 if mom.get(s, 0) * 7 % 1 > .5 else .6 for s in S]); w = w / max(w.sum(), 1) * .97   # depends on data seen
        return dict(zip(S, w)) if go else None

def run(seed, bars, a, m, d, r_cfg):
    cfg = BacktestConfig(initial_cash=10000, **r_cfg); md = MarketData(bars, a)
    q = assess(md.full_history(), md.all_actions(), m, calendar=CAL).apply(QualityPolicy(overrides=FLAG))
    st = Strat(seed); return run_backtest(md, st, cfg, membership=m, quality=q, delistings=d), st

def perturb(bars, a, d, t, r):
    b = bars.copy(); hid = b.available_at > t
    u = r.random(len(b)); drop = hid & (u < .2) & (b.date > D[2])
    for c in ("open", "high", "low", "close"): b.loc[hid & (u > .5), c] *= 1.07
    b.loc[hid & (u > .6), "volume"] = np.where(u[hid & (u > .6)] > .8, 0., 3.)
    b.loc[hid & (u > .9), "low"] = b.loc[hid & (u > .9), "high"] * 1.2
    last = b.date == D[-1]; b = b[~drop | last]                      # keep the horizon
    a = a.copy(); ha = (a.available_at > t) & (a.kind == "dividend"); a.loc[ha, "value"] *= .3
    d = d.copy(); hd = d.available_at > t; d.loc[hd, "proceeds_per_share"] *= .5
    return b, a, d

def MEND(m, s, e): return m[(m.symbol == s) & (m.start_date == e)].end_date.iloc[0]

def ledger(res, bars):
    cash, q, basis, est = res.config.initial_cash, {}, {}, {}; R = DV = K = 0.; b = bars.set_index(["date", "symbol"])
    for day in res.daily.index:
        for e in res.events.itertuples():
            if CAL.local_date(e.time) != day: continue
            cash += e.cash; s = e.symbol
            if e.kind == "split": q[s] *= e.value; basis[s] /= e.value
            elif e.kind == "dividend": DV += e.cash
            elif e.kind == "delisting_claim": est[s, e.episode] = (q.pop(s), basis.pop(s), e.value)
            elif e.kind == "delisting_true_up": R += e.cash
            elif (s, e.episode) in est: stat["paid claims"] += 1; stat["paid, dates differ"] += e.last_session != MEND(M, s, e.episode); x = est.pop((s, e.episode)); R += e.cash - x[0] * x[1]; assert abs(x[0] * e.value - e.cash) < 1e-8
            else: R += e.cash - q.pop(s) * basis.pop(s)
        tot = collections.Counter()
        for t in res.trades.itertuples():
            if CAL.local_date(t.execution_time) != day: continue
            s, x = t.symbol, t.quantity; row = b.loc[(day, s)]
            assert t.decision_time < t.execution_time and t.price == row["open" if res.config.execution == "next_open" else "close"]
            assert 0 < row.low <= min(row.open, row.close) and max(row.open, row.close) <= row.high
            assert row.available_at <= t.confirmed_at <= CAL.session_open(CAL.next_session(day)); tot[s] += abs(x); assert tot[s] <= row.volume
            exp = max(res.config.commission_min, abs(x) * t.price * res.config.commission_bps / 1e4) + abs(x) * t.price * res.config.half_spread_bps / 1e4
            assert abs(exp * res.config.cost_multiplier - t.total_cost) < 1e-8
            cash -= x * t.price + t.total_cost; K += t.total_cost; old = q.get(s, 0.)
            if x > 0: basis[s] = (old * basis.get(s, 0.) + x * t.price) / (old + x)
            else: R -= x * (t.price - basis[s])
            q[s] = old + x
            if abs(q[s]) < 1e-9: del q[s], basis[s]
        mk = res.marks[res.marks.date == day]; live = mk[mk.status != "claim"]; cl = mk[mk.status == "claim"]
        assert set(live.symbol) == set(q), (day, set(live.symbol), set(q)); hold = U = 0.
        for x in live.itertuples():
            # independent mark: newest coherent close published by the next open, in today's share basis
            hist = bars[(bars.symbol == x.symbol) & (bars.date <= day) & (bars.available_at <= CAL.session_open(CAL.next_session(day)))]
            hist = hist[(hist.low <= hist[["open", "close"]].min(axis=1)) & (hist[["open", "close"]].max(axis=1) <= hist.high)].sort_values("date")
            f = np.prod([v.value for v in ACT.itertuples() if v.symbol == x.symbol and v.kind == "split" and hist.date.iloc[-1] < v.ex_date <= day] or [1.])
            assert abs(x.mark * f / hist.close.iloc[-1] - 1) < 1e-9, ("mark", day, x.symbol, x.mark, hist.close.iloc[-1] / f)
            hold += q[x.symbol] * x.mark; U += q[x.symbol] * (x.mark - basis[x.symbol])
        for x in cl.itertuples():
            nxt = M[(M.symbol == x.symbol) & (M.start_date > x.episode)].start_date.min(); dl_ = CAL.session_open(CAL.next_session(day))
            h_ = bars[(bars.symbol == x.symbol) & (bars.date >= x.episode) & (bars.date <= day) & (bars.available_at <= dl_)]
            if not pd.isna(nxt): h_ = h_[h_.date < nxt]
            h_ = h_[(h_.low <= h_[["open", "close"]].min(axis=1)) & (h_[["open", "close"]].max(axis=1) <= h_.high)].sort_values("date").iloc[-1]
            at = CAL.local_date(res.events[(res.events.symbol == x.symbol) & (res.events.episode == x.episode) & (res.events.kind == "delisting_claim")].time.iloc[0])
            f = np.prod([v.value for v in ACT.itertuples() if v.symbol == x.symbol and v.kind == "split" and h_.date < v.ex_date <= at] or [1.])
            f /= np.prod([v.value for v in ACT.itertuples() if v.symbol == x.symbol and v.kind == "split" and at < v.ex_date <= h_.date] or [1.])
            assert abs(x.mark * f / (.5 * h_.close) - 1) < 1e-9, ("claim mark", day, x.symbol, x.mark, h_.close); stat["claim marks"] += 1; stat["claim re-marked"] += x.mark_session == h_.date and CAL.session_open(CAL.next_session(h_.date)) < h_.available_at
            hold += x.shares * x.mark; U += x.shares * (x.mark - x.average_cost)
        if res.config.delisting.unverified == "claim": assert len(cl) == len(est)
        np.testing.assert_allclose(res.daily.loc[day, ["cash", "value", "realized_pnl", "unrealized_pnl", "cum_dividends", "cum_costs"]].astype(float),
                                   [cash, cash + hold, R, U, DV, K], rtol=1e-9, atol=1e-6); assert cash > -1e-6

stat = collections.Counter()
for seed in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
    bars, a, m, d, r = market(seed); ACT = a; M = m
    kw = dict(execution=("next_open", "next_close")[seed % 2], decision_lag=("0min", "3h")[seed // 2 % 2], commission_bps=5., commission_min=1.,
              half_spread_bps=3., delisting=DelistingPolicy("recovery", .5, unverified=("claim", "cash")[seed // 4 % 2]), participation_cap=(None, .3)[seed // 8 % 2],
              ineligible_action=("exit", "hold")[seed // 16 % 2])
    try: base, st = run(seed, bars, a, m, d, kw)
    except BacktestError as e: stat["base refused: " + str(e)[:45]] += 1; continue
    stat["runs"] += 1; stat["trades"] += len(base.trades); stat["reserved"] += (base.snapshots.reserved_cash > 0).sum()
    for k in base.events.kind: stat[k] += 1
    try: ledger(base, bars)
    except AssertionError as e: stat["LEDGER"] += 1; print("LEDGER", seed, str(e)[:300])
    lag = pd.Timedelta(kw["decision_lag"])
    for k in r.choice(np.arange(3, n - 2), 4, replace=False):
        t, dead = C[k] + lag, O[k + 1]
        for clock, when in (("decision", t), ("ledger", dead)):
            try: alt, s2 = run(seed, *perturb(bars, a, d, when, r)[:2], m, perturb(bars, a, d, when, r)[2], kw)
            except BacktestError as e: stat["perturbed refused: " + str(e)[:40]] += 1; continue
            stat[clock] += 1
            bad = [x for x in D[:k + 1] if st.seen[x] != s2.seen[x]]
            if bad: stat["LEAK context"] += 1; print("LEAK context", clock, seed, k, bad[0])
            if clock == "ledger":
                for name, col in (("daily", None), ("positions", None), ("marks", "date"), ("trades", "execution_time"), ("events", "time"), ("orders", "execution_time")):
                    x, y = getattr(base, name), getattr(alt, name)
                    x, y = (x.loc[:D[k]], y.loc[:D[k]]) if col is None else (x[x[col] <= (D[k] if col == "date" else C[k])].reset_index(drop=True), y[y[col] <= (D[k] if col == "date" else C[k])].reset_index(drop=True))
                    if x.to_csv() != y.to_csv(): stat["LEAK " + name] += 1; print("LEAK", name, seed, k)
print(dict(stat))
