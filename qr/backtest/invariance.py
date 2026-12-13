"""Look-ahead detection by replay on truncated data (A1).

`check_prefix_invariance` runs a strategy on the full dataset and again on only the records published by a cut-off, then
requires everything up to the cut-off to be identical: orders, fills, positions, marks, settlements and portfolio value.
The truncated run cannot contain the future, so any difference proves that future records influenced the past, whatever
route they took through the supplied dataset.

It does not prove the opposite. It cannot see information the strategy brought along itself (hard-coded dates, a closure
over the full data, a model trained on later data), and it covers only the cut-offs tested.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from ..data.calendar import to_utc_instant
from ..data.model import MarketData, validate_membership
from ..data.quality import QualityConfig, QualityPolicy, assess
from .engine import BacktestConfig, BacktestError, BacktestResult, run_backtest


class LookAheadDetected(AssertionError):
    """A result before the cut-off changed when later records were removed."""


def known_by(data: MarketData, t, membership=None, delistings=None):
    """(MarketData, membership, delistings) restricted to what was knowable at instant t.

    Membership has no publication dates, so its rows are assumed known on their effective dates: a later start is
    removed and a later end becomes open-ended. Undated delistings are assumed known at their settlement open.
    """
    t = to_utc_instant(t)
    cal = data.calendar
    bars, actions = data.full_history(), data.all_actions()
    out = MarketData(bars[bars["available_at"] <= t], actions[actions["available_at"] <= t], cal)
    membership = validate_membership(membership)
    if membership is not None:
        today = cal.local_date(t)
        membership = membership[membership["start_date"] <= today].reset_index(drop=True)
        membership["end_date"] = membership["end_date"].where(membership["end_date"] < today)
    if delistings is not None:
        if "available_at" in delistings.columns:
            known = [to_utc_instant(x) <= t for x in delistings["available_at"]]
        else:
            known = [cal.session_open(cal.next_session(x)) <= t for x in delistings["last_date"]]
        delistings = delistings[known].reset_index(drop=True)
    return out, membership, delistings


def _history(r: BacktestResult, last: pd.Timestamp, cal) -> dict:
    """Everything the result says about sessions up to `last`, and the decisions taken at its close."""
    end = cal.session_close(last)
    decided = r.orders[r.orders["decision_time"] >= end]
    decided = decided[decided["decision_time"] < cal.session_open(cal.next_session(last))]
    return {"snapshots": r.snapshots[r.snapshots.date <= last], "daily": r.daily.loc[:last], "marks": r.marks[r.marks["date"] <= last],
            "positions": r.positions.loc[:last].melt(ignore_index=False, var_name="symbol").query("value != 0"),
            "orders": r.orders[r.orders["execution_time"] <= end], "trades": r.trades[r.trades["execution_time"] <= end],
            "events": r.events[r.events["time"] <= end],
            "decisions": decided.sort_values("symbol", kind="mergesort")[["decision_time", "symbol", "target"]]}


def check_prefix_invariance(data: MarketData, strategy_factory: Callable[[int], Callable],
                            config: BacktestConfig | None = None, *, cuts=None, seed: int = 0, membership=None,
                            delistings=None, policy: QualityPolicy | None = None,
                            quality_config: QualityConfig | None = None) -> int:
    """Raise LookAheadDetected if any record published after a cut-off changes the results before it.

    cuts: sessions to test (default: ten spread over the sample). The records known at the open after the session are
    kept. Returns the number of cut-offs compared.
    """
    cfg = config or BacktestConfig()
    policy = policy or QualityPolicy(allow_static_universe=cfg.allow_static_universe)
    cal = data.calendar

    def simulate(d, m, dl, horizon=None):
        q = assess(d.full_history(), d.all_actions(), m, calendar=cal, config=quality_config).apply(policy)
        return run_backtest(d, strategy_factory(seed), cfg, membership=m, quality=q, delistings=dl, _sessions=horizon)

    full = simulate(data, membership, delistings)
    sessions = full.daily.index
    if cuts is None:
        cuts = sessions[:: max(1, len(sessions) // 10)]
    compared = 0
    for cut in pd.DatetimeIndex(cuts):
        if cut not in sessions:
            raise BacktestError(f"cut {cut.date()} is not a session of the sample")
        horizon = sessions[sessions <= cut]
        deadline = cal.session_open(cal.next_session(cut))
        decision = cal.session_close(cut) + pd.Timedelta(cfg.decision_lag)
        part = simulate(*known_by(data, deadline, membership, delistings), horizon)
        a, b = _history(full, cut, cal), _history(part, cut, cal)
        # Delivery between decision and accounting deadline may affect the ledger alone.
        observed = simulate(*known_by(data, decision, membership, delistings), horizon)
        a["decision state"] = a["snapshots"]
        b["decision state"] = observed.snapshots
        for name in a:
            try:
                pd.testing.assert_frame_equal(a[name].reset_index(drop=True), b[name].reset_index(drop=True),
                                              check_exact=True, check_dtype=False)
            except AssertionError as exc:
                raise LookAheadDetected(f"{name} up to {cut.date()} changes when records published after "
                                        f"{cut.date()} are removed:\n{exc}") from None
        compared += 1
    return compared
