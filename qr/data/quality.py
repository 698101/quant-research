"""Data quality engine (task 3; acceptance criteria A4 and A5).

`assess(...)` inspects raw bars, corporate actions and universe membership and returns a `QualityReport`.
`QualityReport.apply(policy)` turns the findings into explicit stop, exclusion and flag decisions
(`QualityDecision`), and `QualityDecision.eligibility(t)` answers point-in-time trading eligibility.

Principles:
- Nothing is repaired, interpolated, filled or dropped. The input is preserved, and every finding and every
  exclusion is recorded with its reason.
- A large move is not an error by itself. Moves explained by a split or dividend are recorded as `info`.
  Unexplained moves are reported as *suspicious*. Automatic exclusion is reserved for `structural` defects: records
  that cannot be true whatever the market did (NaN, negative or incoherent prices). Heuristic patterns that a real
  market can produce, such as a jump that reverses or frozen prices, are flagged by default whatever their severity.
- Every point-in-time finding carries `known_at`, the earliest instant at which it was detectable from
  information available then. Eligibility at time t uses only findings with known_at <= t, so a future defect,
  delisting or corporate action never changes an earlier decision. Retrospective diagnostics (findings that need
  the whole history) have no `known_at`. They can stop a run, but they can never drive point-in-time exclusion.
- Prefix invariance: the findings active at t on the full history equal those computed from only the records
  published by t. Late bars and late corporate actions start a new epoch at their publication (see
  `_sequence_checks`); they never relabel the past.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from .calendar import TradingCalendar, to_utc_instant
from .model import PRICE_FIELDS, validate_actions, validate_bars, validate_membership
from .sources import content_fingerprint

SEVERITIES = ("info", "warning", "error", "critical")
POLICY_ACTIONS = ("ignore", "flag", "exclude", "stop")
DEFAULT_ACTION = {"critical": "stop", "error": "exclude", "warning": "flag", "info": "flag"}


@dataclass(frozen=True)
class Check:
    severity: str
    pit: bool          # has a point-in-time known_at and is symbol-specific, so it may drive exclusion
    description: str
    structural: bool = True   # False: a heuristic that genuine market behaviour can trigger (never excluded by default)


CHECKS: dict[str, Check] = {
    # availability and timestamps
    "missing_availability": Check("critical", False, "bar has no available_at; it cannot be placed in time"),
    "available_before_close": Check("critical", True, "bar available before its own session close (look-ahead)"),
    "late_availability": Check("warning", True, "bar published later than the configured maximum lag"),
    "availability_out_of_order": Check("warning", True, "bar published before the symbol's previous bar"),
    "non_session_bar": Check("error", True, "bar dated on a non-session day of the calendar"),
    "duplicate_bar": Check("critical", True, "more than one bar for (symbol, date)"),
    # values
    "missing_price": Check("error", True, "open/high/low/close is missing (NaN)"),
    "nonfinite_price": Check("error", True, "price is infinite"),
    "nonpositive_price": Check("error", True, "price is zero or negative"),
    "invalid_ohlc": Check("error", True, "high < low, or open/close outside [low, high]"),
    "invalid_volume": Check("error", True, "volume is missing, infinite or negative"),
    "zero_volume_with_price_change": Check("warning", True, "no volume reported but the price moved"),
    # series behaviour
    "missing_bar": Check("warning", True, "expected session has no bar while the symbol is listed"),
    "calendar_session_no_data": Check("warning", False, "no symbol has data for a calendar session (holiday?)"),
    "stale_prices": Check("error", True, "OHLC frozen at the previous close for several sessions with volume", False),
    "no_trading_run": Check("warning", True, "OHLC frozen with zero volume for several sessions (illiquid/halt?)"),
    "unexplained_jump": Check("warning", True, "return beyond the jump threshold with no corporate action"),
    "spike_reversal": Check("error", True, "jump reversed by the next return (bad print or genuine reversal)", False),
    "corporate_action_mismatch": Check("warning", True, "action-adjusted return still beyond the jump threshold"),
    "jump_explained_late": Check("warning", True, "past jump explained only by an action announced after the bar"),
    "explained_by_corporate_action": Check("info", True, "raw move explained by a split or dividend"),
    # corporate actions
    "action_non_session": Check("error", True, "corporate action ex_date is not a session"),
    "dividend_exceeds_price": Check("error", True, "dividend >= prior close in the ex-date share basis"),
    "action_announced_late": Check("info", True, "corporate action announced after its ex-date open"),
    "action_without_bars": Check("warning", False, "corporate action for a symbol with no bars"),
    "action_without_prior_close": Check("warning", False, "dividend with no valid prior close"),
    "action_outside_membership": Check("warning", False, "corporate action outside the symbol's membership"),
    # universe membership
    "member_without_data": Check("warning", False, "universe member has no bars at all"),
    "membership_non_session": Check("warning", False, "membership start or end is not a session"),
    "bar_outside_membership": Check("info", True, "bars exist while the symbol is not a universe member"),
}

FINDING_COLUMNS = ("finding_id", "check", "severity", "pit", "symbol", "date", "row", "known_at", "resolved_at",
                   "detail")
DATASET = "*"  # symbol value for dataset-wide findings


class QualityStop(Exception):
    """Raised when findings with a `stop` policy exist."""


class UniverseUnknownError(Exception):
    """No membership data was supplied and the policy does not allow a static universe."""


@dataclass(frozen=True)
class QualityConfig:
    stale_sessions: int = 3                 # frozen bars in a row before stale/no-trading is reported
    jump_min_log: float = 0.15              # jump threshold floor, |log return|
    jump_sigmas: float = 8.0                # jump threshold in robust daily sigmas
    jump_window: int = 60                   # trailing returns used for the robust sigma
    jump_min_history: int = 20              # returns needed before the sigma is used
    spike_reversal: float = 0.8             # next return reverses at least this share of the jump
    max_publication_lag: str = "3D"         # later availability is reported

    def __post_init__(self):
        if self.stale_sessions < 2 or self.jump_window < self.jump_min_history or self.jump_min_history < 2:
            raise ValueError("invalid stale/jump window settings")
        if not (self.jump_min_log > 0 and self.jump_sigmas > 0 and 0 < self.spike_reversal <= 1):
            raise ValueError("invalid jump settings")
        if pd.Timedelta(self.max_publication_lag) < pd.Timedelta(0):
            raise ValueError("max_publication_lag cannot be negative")


# =========================================================================== assessment

class _Findings:
    def __init__(self):
        self.rows = []

    def add(self, check, symbol, date, row, known_at, detail="", resolved_at=pd.NaT):
        c = CHECKS[check]
        self.rows.append({"check": check, "severity": c.severity, "pit": c.pit, "symbol": symbol,
                          "date": pd.NaT if date is None else pd.Timestamp(date), "row": int(row),
                          "known_at": known_at if c.pit else pd.NaT, "resolved_at": resolved_at, "detail": detail})

    def frame(self) -> pd.DataFrame:
        cols = [c for c in FINDING_COLUMNS if c != "finding_id"]
        df = pd.DataFrame(self.rows, columns=cols)
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        for c in ("known_at", "resolved_at"):
            df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[ns, UTC]")
        df["row"] = df["row"].astype("int64")
        df["pit"] = df["pit"].astype(bool)
        df = df.sort_values(["symbol", "date", "check", "row", "detail"], kind="mergesort", na_position="first")
        df.insert(0, "finding_id", np.arange(len(df), dtype="int64"))
        return df.reset_index(drop=True)


def _fmt(x: float) -> str:
    return repr(float(x))


def assess(bars: pd.DataFrame, actions: pd.DataFrame | None = None, membership: pd.DataFrame | None = None, *,
           calendar: TradingCalendar | None = None, config: QualityConfig | None = None) -> "QualityReport":
    """Inspect data without modifying it. Structural schema errors still raise; everything else is a finding."""
    cal = calendar or TradingCalendar()
    cfg = config or QualityConfig()
    b = validate_bars(bars, allow_missing_availability=True)
    a = validate_actions(actions)
    m = validate_membership(membership)
    f = _Findings()

    avail = b["available_at"]
    closes = pd.Series(cal.session_closes(b["date"]), index=b.index)
    max_lag = pd.Timedelta(cfg.max_publication_lag)

    # ---- row-level checks
    for i in np.flatnonzero(avail.isna().to_numpy()):
        f.add("missing_availability", b.at[i, "symbol"], b.at[i, "date"], i, pd.NaT)
    known = avail.notna()
    for i in np.flatnonzero((known & (avail < closes)).to_numpy()):
        f.add("available_before_close", b.at[i, "symbol"], b.at[i, "date"], i, avail[i],
              f"available_at {avail[i].isoformat()} < close {closes[i].isoformat()}")
    for i in np.flatnonzero((known & (avail > closes + max_lag)).to_numpy()):
        f.add("late_availability", b.at[i, "symbol"], b.at[i, "date"], i, avail[i],
              f"published {avail[i] - closes[i]} after the close")
    sessions = set(cal.sessions(b["date"].min(), b["date"].max())) if len(b) else set()
    for i in np.flatnonzero(~b["date"].isin(sessions).to_numpy()):
        f.add("non_session_bar", b.at[i, "symbol"], b.at[i, "date"], i, avail[i])

    px = b[list(PRICE_FIELDS)].to_numpy()
    vols = b["volume"].to_numpy()
    with np.errstate(invalid="ignore"):
        suspect = (~np.isfinite(px) | (px <= 0)).any(axis=1) | (px[:, 1] < px[:, 2]) \
            | (px[:, 0] < px[:, 2]) | (px[:, 0] > px[:, 1]) | (px[:, 3] < px[:, 2]) | (px[:, 3] > px[:, 1]) \
            | ~np.isfinite(vols) | (vols < 0)
    for i in np.flatnonzero(suspect):
        row = px[i]
        nan, inf = np.isnan(row), np.isinf(row)
        nonpos = ~nan & ~inf & (row <= 0)
        sym, date, t = b.at[i, "symbol"], b.at[i, "date"], avail[i]
        if nan.any():
            f.add("missing_price", sym, date, i, t, ",".join(np.array(PRICE_FIELDS)[nan]))
        if inf.any():
            f.add("nonfinite_price", sym, date, i, t, ",".join(np.array(PRICE_FIELDS)[inf]))
        if nonpos.any():
            f.add("nonpositive_price", sym, date, i, t,
                  ",".join(f"{k}={_fmt(v)}" for k, v, bad in zip(PRICE_FIELDS, row, nonpos) if bad))
        if not (nan.any() or inf.any() or nonpos.any()):
            o, h, lo, c = row
            bad = [msg for cond, msg in ((h < lo, "high<low"), (not lo <= o <= h, "open outside [low,high]"),
                                         (not lo <= c <= h, "close outside [low,high]")) if cond]
            if bad:
                f.add("invalid_ohlc", sym, date, i, t, "; ".join(bad))
        v = b.at[i, "volume"]
        if not np.isfinite(v) or v < 0:
            f.add("invalid_volume", sym, date, i, t, f"volume={_fmt(v)}")

    # ---- duplicates
    # the first *published* row of each (symbol, date) is the reference, so a later copy never replaces it
    by_publication = b.sort_values("available_at", kind="mergesort", na_position="last")
    first = ~by_publication.duplicated(["symbol", "date"], keep="first").reindex(b.index)
    for (sym, date), g in by_publication[by_publication.duplicated(["symbol", "date"], keep=False)].groupby(
            ["symbol", "date"], sort=True):
        ref = g.iloc[0]
        for k in range(1, len(g)):
            row = g.iloc[k]
            same = all((ref[c] == row[c]) or (pd.isna(ref[c]) and pd.isna(row[c]))
                       for c in (*PRICE_FIELDS, "volume", "available_at"))
            seen = g["available_at"].iloc[:k + 1]
            f.add("duplicate_bar", sym, date, g.index[k], seen.max() if seen.notna().all() else pd.NaT,
                  "identical copy" if same else "conflicting values")

    # ---- per-symbol sequences (first row per date, with availability)
    for sym, g in b[first & known].groupby("symbol", sort=True):
        _sequence_checks(f, cfg, sym, g, a[a["symbol"] == sym])

    # ---- expected sessions and missing bars
    _missing_bar_checks(f, cal, b, m, first & known)

    # ---- corporate actions
    _action_checks(f, cal, b, a, m, first & known)

    # ---- membership
    if m is not None:
        _membership_checks(f, cal, b, m, first & known)

    findings = f.frame()
    return QualityReport(findings=findings, bars=b, actions=a, membership=m, calendar=cal, config=cfg,
                         input_fingerprint=content_fingerprint(b, a, m))


def _valid_close(c: np.ndarray) -> np.ndarray:
    return np.isfinite(c) & (c > 0)


_NS_MAX = np.iinfo("int64").max
_NS_MIN = np.iinfo("int64").min


def _ns(s) -> np.ndarray:
    """UTC instants as int64 nanoseconds."""
    return pd.DatetimeIndex(s).tz_convert(None).to_numpy("datetime64[ns]").view("int64")


def _instant(ns):
    return pd.NaT if ns is None or ns == _NS_MAX else pd.Timestamp(int(ns), tz="UTC")


def _sequence_checks(f: _Findings, cfg: QualityConfig, sym: str, g: pd.DataFrame, acts: pd.DataFrame) -> None:
    """Checks on one symbol's date-ordered bars, evaluated on what had been published at each instant.

    Invariant: the findings active at instant t are a function of the bars and actions published by t. A verdict
    triggered by a newly appended bar uses earlier rows only, so it stays valid while information arrives in order.
    Information that arrives late (a bar after a later-dated bar; an action after a bar it affects) can change
    older verdicts. Each such arrival therefore starts a new epoch, in which the checks are re-evaluated on
    everything known by then. Verdicts that no longer hold are resolved at that instant, and new ones start there.
    """
    idx, dates, av = g.index.to_numpy(), g["date"].to_numpy(), _ns(g["available_at"])
    cols = {c: g[c].to_numpy() for c in ("open", "high", "low", "close", "volume")}
    earliest_from = np.minimum.accumulate(av[::-1])[::-1]            # earliest publication among rows >= k
    late_bar = np.zeros(len(g), dtype=bool)
    late_bar[:-1] = earliest_from[1:] < av[:-1]
    for k in np.flatnonzero(late_bar):
        f.add("availability_out_of_order", sym, dates[k], idx[k], _instant(av[k]),
              "published after a later-dated bar of the same symbol")
    # same-day order: split before dividend, because dividends are quoted in the post-split basis
    acts = acts.sort_values(["ex_date", "kind"], ascending=[True, False], kind="mergesort")
    a_ex, a_split = acts["ex_date"].to_numpy(), (acts["kind"] == "split").to_numpy()
    a_val, a_av = acts["value"].to_numpy(), _ns(acts["available_at"]) if len(acts) else np.array([], dtype="int64")
    first_affected = np.searchsorted(dates, a_ex, side="left")
    late_act = np.array([p < len(g) and a_av[j] > earliest_from[p] for j, p in enumerate(first_affected)], dtype=bool)

    starts = [_NS_MIN, *np.unique(np.concatenate([av[late_bar], a_av[late_act]])).tolist()]
    active: dict = {}
    closed: list = []
    for w, begin in enumerate(starts):
        until = starts[w + 1] if w + 1 < len(starts) else None
        kb = np.ones(len(g), dtype=bool) if until is None else av < until
        ka = np.ones(len(acts), dtype=bool) if until is None else a_av < until
        verdicts = _verdicts(cfg, idx[kb], dates[kb], av[kb], {c: v[kb] for c, v in cols.items()},
                             a_ex[ka], a_split[ka], a_val[ka], a_av[ka]) if kb.any() else {}
        for key in [k for k in active if k not in verdicts or verdicts[k][0] > begin]:
            closed.append((*active.pop(key), begin))
        for key, (start, end, date, row, detail) in verdicts.items():
            start = max(start, begin)
            if end is not None and max(end, begin) <= start:
                if key in active:
                    closed.append((*active.pop(key), begin))
                continue
            if key not in active:
                active[key] = (key[0], date, row, start, detail)
            if end is not None:
                closed.append((*active.pop(key), end))
    for check, date, row, start, detail, end in closed + [(*v, None) for v in active.values()]:
        if end is None or end > start:
            f.add(check, sym, date, row, _instant(start), detail, resolved_at=_instant(end))


def _verdicts(cfg, idx, dates, av, cols, a_ex, a_split, a_val, a_av) -> dict:
    """(check, date) -> (start, end or None, date, row, detail) for a date-ordered set of known bars and actions.

    Every `start` is the publication of the last row the verdict depends on, so each verdict is causal in the row
    order. Details must not mention anything observed after `start`.
    """
    out: dict = {}

    def put(check, start, date, row, detail="", end=None):
        out[(check, pd.Timestamp(date))] = (int(start), None if end is None else int(end), date, int(row), detail)

    o, h, lo, c, vol = (cols[x] for x in ("open", "high", "low", "close", "volume"))
    n = len(c)
    # frozen prices: OHLC all equal to the previous bar's close. The label uses volume observed so far.
    frozen = np.zeros(n, dtype=bool)
    frozen[1:] = (o[1:] == c[:-1]) & (h[1:] == c[:-1]) & (lo[1:] == c[:-1]) & (c[1:] == c[:-1]) & _valid_close(c[:-1])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], frozen.astype("int8"), [0]])))
    for k, stop in zip(edges[::2], edges[1::2]):
        if stop - k < cfg.stale_sessions:
            continue
        hit = k + cfg.stale_sessions - 1                             # the bar that makes the run detectable
        traded = np.flatnonzero(vol[k:stop] != 0)
        first_traded = k + traded[0] if len(traded) else None
        detail = f"at least {cfg.stale_sessions} sessions at {_fmt(c[k])}"
        if first_traded is None or first_traded > hit:
            put("no_trading_run", av[hit], dates[k], idx[k], detail,
                end=None if first_traded is None else av[first_traded])
        if first_traded is not None:
            put("stale_prices", av[max(hit, first_traded)], dates[k], idx[k], detail)
    # zero volume with a price change
    zero = np.zeros(n, dtype=bool)
    zero[1:] = (vol[1:] == 0) & _valid_close(c[1:]) & ((c[1:] != c[:-1]) | (h[1:] != lo[1:]))
    for k in np.flatnonzero(zero):
        put("zero_volume_with_price_change", av[k], dates[k], idx[k])
    valid = np.flatnonzero(_valid_close(c))
    # dividends against the last valid close before the ex-date, translated through every split in between
    for j in np.flatnonzero(~a_split):
        at = np.searchsorted(dates, a_ex[j], side="left")
        prior = valid[valid < at]
        if at == n or not len(prior):
            continue
        p = prior[-1]
        between = a_split & (a_ex > dates[p]) & (a_ex <= a_ex[j])
        basis = c[p] / float(np.prod(a_val[between]))
        if a_val[j] >= basis:
            put("dividend_exceeds_price", max(av[at], a_av[j]), a_ex[j], -1,
                f"dividend {_fmt(a_val[j])} >= prior close {_fmt(basis)}")
    # economic returns between consecutive valid closes: hold one share and replay every action in between
    if len(valid) < 2:
        return out
    prev, cur = valid[:-1], valid[1:]
    shares, cash = np.ones(len(cur)), np.zeros(len(cur))
    has_act, act_known = np.zeros(len(cur), dtype=bool), np.full(len(cur), _NS_MIN)
    for ex, is_split, value, known in zip(a_ex, a_split, a_val, a_av):
        j = np.searchsorted(dates[cur], ex, side="left")
        if j == len(cur) or ex <= dates[prev[j]]:
            continue
        if is_split:
            shares[j] *= value
        else:
            cash[j] += shares[j] * value
        has_act[j], act_known[j] = True, max(act_known[j], known)
    raw = np.log(c[cur] / c[prev])
    adj = np.log((c[cur] * shares + cash) / c[prev])
    sigma = (pd.Series(np.abs(adj)).shift(1)
             .rolling(cfg.jump_window, min_periods=cfg.jump_min_history).median() * 1.4826).to_numpy()
    thr = np.where(np.isnan(sigma), cfg.jump_min_log, np.maximum(cfg.jump_min_log, cfg.jump_sigmas * sigma))
    for j in np.flatnonzero((np.abs(adj) > thr) | (has_act & (np.abs(raw) > thr))):
        q = cur[j]
        d, row = dates[q], idx[q]
        if abs(adj[j]) > thr[j]:
            put("corporate_action_mismatch" if has_act[j] else "unexplained_jump", max(av[q], act_known[j]), d, row,
                f"log return {_fmt(adj[j])} > threshold {_fmt(thr[j])}")
            if j + 1 < len(cur) and np.sign(adj[j + 1]) == -np.sign(adj[j]) \
                    and abs(adj[j + 1]) >= cfg.spike_reversal * abs(adj[j]):
                put("spike_reversal", av[cur[j + 1]], d, row, f"{_fmt(adj[j])} then {_fmt(adj[j + 1])}")
        else:
            t = max(av[q], act_known[j])
            put("explained_by_corporate_action", t, d, row, f"raw {_fmt(raw[j])}, adjusted {_fmt(adj[j])}")
            if act_known[j] > av[q]:
                put("jump_explained_late", t, d, row,
                    f"unexplained from {_instant(av[q]).isoformat()} until the action was announced")
    return out


def _missing_bar_checks(f: _Findings, cal: TradingCalendar, b: pd.DataFrame, m, usable: pd.Series) -> None:
    """Expected sessions without a published bar, as a function of what had been published at each instant.

    Session d is overdue for symbol s once a later-dated bar has been published (of any symbol when membership says
    s is listed, otherwise of s itself) and s has some published bar. While no symbol has a bar for d and at least two
    expect one, d looks like a holiday: that is not a missing bar of any single symbol. A bar published later
    resolves the finding at its publication.
    """
    ub = b[usable]
    if ub.empty:
        if m is not None:
            for sym in sorted(m["symbol"].unique()):
                f.add("member_without_data", sym, None, -1, pd.NaT)
        return
    never = _NS_MAX
    first_bar = pd.Series(_ns(ub["available_at"]), index=ub["date"]).groupby(level=0).min().sort_index()
    day_index, day_first = first_bar.index, first_bar.to_numpy()
    after_min = np.append(np.minimum.accumulate(day_first[::-1])[::-1], never)  # earliest publication of days >= k
    upto_min = np.concatenate([[never], np.minimum.accumulate(day_first)])       # ... of the first k days
    published: dict = {}                                                         # symbol -> {date: (instant, row)}
    for sym, g in ub.groupby("symbol", sort=True):
        published[sym] = dict(zip(g["date"], zip(_ns(g["available_at"]).tolist(), g.index)))
    expected: dict[str, pd.DatetimeIndex] = {}
    overdue: dict[str, np.ndarray] = {}
    if m is not None:
        for sym, rows in m.groupby("symbol", sort=True):
            if sym not in published:
                f.add("member_without_data", sym, None, -1, pd.NaT)
                continue
            parts = []
            for r in rows.itertuples():
                lo = max(r.start_date, day_index[0])
                hi = day_index[-1] if pd.isna(r.end_date) else min(r.end_date, day_index[-1])
                if lo <= hi:
                    parts.extend(cal.sessions(lo, hi))
            days = pd.DatetimeIndex(parts, dtype="datetime64[ns]")
            seen = min(t for t, _ in published[sym].values())
            expected[sym] = days
            at = day_index.searchsorted(days, side="right")
            # overdue needs later data, data for that session or before (the sample has started), and a bar of s
            overdue[sym] = np.maximum(np.maximum(after_min[at], upto_min[at]), seen)
    else:
        for sym, bars in published.items():
            own = pd.DatetimeIndex(sorted(bars))
            t = np.array([bars[d][0] for d in own], dtype="int64")
            before = np.concatenate([[never], np.minimum.accumulate(t)])
            later = np.append(np.minimum.accumulate(t[::-1])[::-1], never)
            days = cal.sessions(own[0], own[-1])
            expected[sym] = days
            overdue[sym] = np.maximum(before[own.searchsorted(days, side="left")],
                                      later[own.searchsorted(days, side="right")])
    by_day: dict = {}

    def expecting(day) -> list:
        """Sorted instants at which each symbol expecting a bar on `day` becomes overdue."""
        if not by_day:
            for s, days in expected.items():
                for d, t in zip(days, overdue[s].tolist()):
                    by_day.setdefault(d, []).append(t)
        return sorted(by_day[day])

    first_of = dict(zip(day_index, day_first.tolist()))
    unseen_days = set()
    for sym in sorted(expected):
        own = published[sym]
        for d, start in zip(expected[sym], overdue[sym].tolist()):
            at, row = own.get(d, (never, -1))
            if at <= start and at != never:
                continue
            day_seen = first_of.get(d, never)
            detail = "" if at == never else f"bar published only at {_instant(at).isoformat()}"
            if day_seen == never and len(expecting(d)) >= 2:
                unseen_days.add(d)
            if start == never:
                if day_seen != never:
                    f.add("missing_bar", sym, d, row, pd.NaT, detail)  # not established yet
                continue
            spans = [(start, at)]
            if day_seen > start and len(expecting(d)) >= 2:
                holiday_from = expecting(d)[1]                         # two symbols overdue, none with a bar
                if holiday_from < day_seen:
                    spans = [(start, min(holiday_from, at)), (day_seen, at)]
            for lo, hi in spans:
                if lo < hi:
                    f.add("missing_bar", sym, d, row, _instant(lo), detail, resolved_at=_instant(hi))
    for d in sorted(unseen_days):
        f.add("calendar_session_no_data", DATASET, d, -1, pd.NaT, f"{len(by_day[d])} expected symbols, none has data")


def _action_checks(f: _Findings, cal: TradingCalendar, b: pd.DataFrame, a: pd.DataFrame, m, usable) -> None:
    ub = b[usable]
    by_sym = {s: g for s, g in ub.groupby("symbol", sort=True)}
    opens = cal.session_opens(a["ex_date"]) if len(a) else []
    for k, r in enumerate(a.itertuples()):
        if not cal.is_session(r.ex_date):
            f.add("action_non_session", r.symbol, r.ex_date, -1, r.available_at, r.kind)
        if r.available_at > opens[k]:
            f.add("action_announced_late", r.symbol, r.ex_date, -1, r.available_at,
                  f"{r.kind} announced {r.available_at.isoformat()}")
        g = by_sym.get(r.symbol)
        if g is None:
            f.add("action_without_bars", r.symbol, r.ex_date, -1, pd.NaT, r.kind)
            continue
        if m is not None:
            rows = m[m["symbol"] == r.symbol]
            inside = ((rows["start_date"] <= r.ex_date) & (rows["end_date"].isna() | (r.ex_date <= rows["end_date"])))
            if not inside.any():
                f.add("action_outside_membership", r.symbol, r.ex_date, -1, pd.NaT, r.kind)
        if r.kind == "dividend":
            prior = g[(g["date"] < r.ex_date) & _valid_close(g["close"].to_numpy())]
            if prior.empty:
                f.add("action_without_prior_close", r.symbol, r.ex_date, -1, pd.NaT)


def _membership_checks(f: _Findings, cal: TradingCalendar, b: pd.DataFrame, m: pd.DataFrame, usable) -> None:
    for r in m.itertuples():
        for label, d in (("start", r.start_date), ("end", r.end_date)):
            if not pd.isna(d) and not cal.is_session(d):
                f.add("membership_non_session", r.symbol, d, -1, pd.NaT, f"{label}_date")
    ub = b[usable]
    for sym, g in ub.groupby("symbol", sort=True):
        rows = m[m["symbol"] == sym]
        dates = g["date"]
        inside = pd.Series(False, index=g.index)
        for r in rows.itertuples():
            cond = dates >= r.start_date
            if not pd.isna(r.end_date):
                cond &= dates <= r.end_date
            inside |= cond
        # one finding per gap between membership intervals, dated at its first *published* bar
        gap = pd.Series(np.searchsorted(rows["start_date"].to_numpy(), dates.to_numpy(), side="right"), index=g.index)
        for _, run in g[~inside].groupby(gap[~inside], sort=True):
            i = run["available_at"].idxmin()
            f.add("bar_outside_membership", sym, g.at[i, "date"], i, g.at[i, "available_at"],
                  "never a member" if rows.empty else "outside membership interval")


# =========================================================================== reports and policies

@dataclass(frozen=True)
class QualityReport:
    findings: pd.DataFrame
    bars: pd.DataFrame            # canonical copy of the input; `row` in findings indexes this frame
    actions: pd.DataFrame
    membership: pd.DataFrame | None
    calendar: TradingCalendar
    config: QualityConfig
    input_fingerprint: str

    def summary(self) -> pd.DataFrame:
        if self.findings.empty:
            return pd.DataFrame({"check": [], "severity": [], "count": []})
        return (self.findings.groupby(["check", "severity"], sort=True).size().rename("count").reset_index())

    def apply(self, policy: "QualityPolicy | None" = None) -> "QualityDecision":
        policy = policy or QualityPolicy()
        fd = self.findings.copy()
        fd["action"] = [policy.action_for(c) for c in fd["check"]]
        ex = fd[fd["action"] == "exclude"].copy()
        ends = []
        for r in ex.itertuples():
            end = r.resolved_at
            if policy.exclude_for_sessions is not None and not pd.isna(r.known_at):
                d = self.calendar.local_date(r.known_at)
                for _ in range(policy.exclude_for_sessions):
                    d = self.calendar.next_session(d)
                window_end = self.calendar.session_close(d)
                end = window_end if pd.isna(end) else min(end, window_end)
            ends.append(end)
        exclusions = pd.DataFrame({
            "finding_id": ex["finding_id"].to_numpy(), "symbol": ex["symbol"].to_numpy(dtype=object),
            "check": ex["check"].to_numpy(dtype=object), "severity": ex["severity"].to_numpy(dtype=object),
            "start": ex["known_at"].to_numpy(), "end": pd.Series(ends, dtype="datetime64[ns, UTC]").to_numpy(),
            "detail": ex["detail"].to_numpy(dtype=object)})
        exclusions["start"] = pd.to_datetime(exclusions["start"], utc=True)
        exclusions["end"] = pd.to_datetime(exclusions["end"], utc=True)
        return QualityDecision(report=self, policy=policy, findings=fd,
                               stops=fd[fd["action"] == "stop"].reset_index(drop=True),
                               exclusions=exclusions.reset_index(drop=True))


@dataclass(frozen=True)
class QualityPolicy:
    """What to do with each check: `stop` (refuse the run), `exclude` (point-in-time ineligibility from
    `known_at`), `flag` (record only) or `ignore` (record, marked ignored).

    Defaults by severity: critical=stop, error=exclude (structural checks only; heuristic errors are flagged),
    warning=flag, info=flag. Excluding on a heuristic must be requested explicitly, as a predeclared trading rule.
    Retrospective checks cannot be set to `exclude`. `exclude_for_sessions=None` keeps an exclusion until the finding is resolved (usually
    never); an integer ends it at the close of that many sessions after detection.
    """
    overrides: tuple = ()
    exclude_for_sessions: int | None = None
    allow_static_universe: bool = False

    def __post_init__(self):
        items = tuple(sorted(dict(self.overrides).items()))
        for check, action in items:
            if check not in CHECKS:
                raise ValueError(f"unknown check {check!r}")
            if action not in POLICY_ACTIONS:
                raise ValueError(f"unknown action {action!r}")
            if action == "exclude" and not CHECKS[check].pit:
                raise ValueError(f"{check} is a retrospective diagnostic and cannot drive point-in-time exclusion")
        object.__setattr__(self, "overrides", items)
        if self.exclude_for_sessions is not None and self.exclude_for_sessions < 1:
            raise ValueError("exclude_for_sessions must be >= 1 or None")

    def action_for(self, check: str) -> str:
        explicit = dict(self.overrides).get(check)
        if explicit is not None:
            return explicit
        c = CHECKS[check]
        default = DEFAULT_ACTION[c.severity]
        return "flag" if default == "exclude" and not (c.pit and c.structural) else default


@dataclass(frozen=True)
class QualityDecision:
    report: QualityReport
    policy: QualityPolicy
    findings: pd.DataFrame        # findings plus the policy action
    stops: pd.DataFrame
    exclusions: pd.DataFrame      # auditable: finding_id, symbol, check, start, end (NaT = open-ended)

    @property
    def survivorship(self) -> str:
        return "point-in-time universe" if self.report.membership is not None else "static universe: BIASED"

    def raise_on_stop(self) -> None:
        if len(self.stops):
            counts = self.stops.groupby("check").size().to_dict()
            raise QualityStop(f"{len(self.stops)} findings require a stop: {counts}")

    @cached_property
    def _index(self) -> dict:
        """Arrays for fast point-in-time eligibility (computed once; the decision is immutable)."""
        rep = self.report
        big = np.iinfo("int64").max
        out = {}
        if rep.membership is not None:
            m = rep.membership
            out["symbols"] = sorted(set(m["symbol"]) | set(rep.bars["symbol"]))
            out["m_sym"] = m["symbol"].to_numpy(dtype=object)
            out["m_start"] = m["start_date"].to_numpy("datetime64[ns]").view("int64")
            out["m_end"] = np.where(m["end_date"].isna(), big,
                                    m["end_date"].to_numpy("datetime64[ns]").view("int64"))
        else:
            out["symbols"] = sorted(set(rep.bars["symbol"]))
            seen = rep.bars[rep.bars["available_at"].notna()]
            first = seen.groupby("symbol")["available_at"].min()
            out["first_sym"] = first.index.to_numpy(dtype=object)
            out["first_seen"] = first.dt.tz_convert(None).to_numpy("datetime64[ns]").view("int64")
        ex = self.exclusions
        out["x_sym"] = ex["symbol"].to_numpy(dtype=object)
        out["x_check"] = ex["check"].to_numpy(dtype=object)
        out["x_start"] = np.where(ex["start"].isna(), big,
                                  ex["start"].dt.tz_convert(None).to_numpy("datetime64[ns]").view("int64"))
        out["x_end"] = np.where(ex["end"].isna(), big,
                                ex["end"].dt.tz_convert(None).to_numpy("datetime64[ns]").view("int64"))
        return out

    def _state(self, decision_time):
        t = to_utc_instant(decision_time)
        ix = self._index
        if self.report.membership is not None:
            day = self.report.calendar.local_date(t).value
            on = (ix["m_start"] <= day) & (day <= ix["m_end"])
            members = set(ix["m_sym"][on])
        else:
            if not self.policy.allow_static_universe:
                raise UniverseUnknownError("no membership data; pass allow_static_universe=True to accept a "
                                           "survivorship-biased static universe")
            members = set(ix["first_sym"][ix["first_seen"] <= t.value])
        active = (ix["x_start"] <= t.value) & (t.value < ix["x_end"])
        reasons: dict = {}
        for sym, check in zip(ix["x_sym"][active], ix["x_check"][active]):
            reasons.setdefault(sym, set()).add(check)
        return ix["symbols"], members, reasons

    def eligibility(self, decision_time) -> pd.DataFrame:
        """Point-in-time eligibility at `decision_time`, using only findings known by then.

        Columns: symbol, member, excluded, eligible, reasons. An empty membership on that date gives a frame
        with no eligible symbol. Missing membership data raises UniverseUnknownError unless the policy allows a
        static universe (labelled `static universe: BIASED`).
        """
        symbols, members, reasons = self._state(decision_time)
        out = pd.DataFrame({"symbol": pd.Series(symbols, dtype=object)})
        out["member"] = out["symbol"].isin(members)
        out["excluded"] = out["symbol"].isin(reasons.keys())
        out["eligible"] = out["member"] & ~out["excluded"]
        out["reasons"] = [",".join(sorted(reasons.get(s, ()))) for s in out["symbol"]]
        return out

    def eligible_symbols(self, decision_time) -> list[str]:
        symbols, members, reasons = self._state(decision_time)
        return [s for s in symbols if s in members and s not in reasons]
