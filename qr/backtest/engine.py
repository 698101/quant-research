"""Daily backtesting engine (task 4; acceptance criteria A2, A3, A5 and A6).

Strategy-agnostic and broker-independent. A run takes validated `MarketData` and targets, given either as a frame
of target weights or shares per decision date, or as a callable that receives a point-in-time `DecisionContext`
and returns target weights. It produces a fully audited `BacktestResult`.

Timeline of each session i (instants in UTC):
  open(i)   1. splits with ex_date i: shares x ratio, average cost / ratio (no P&L)
            2. dividends with ex_date i: cash += shares (after a same-day split) x D, once. A dividend announced only
               after the ex-date open is booked at the first session open after its announcement
            3. delisting settlements (see DelistingPolicy)
            4. execution of orders decided at session i-1, if `execution="next_open"`
  close(i)  5. execution of orders decided at session i-1, if `execution="next_close"`
            6. mark to market at raw closes; accounting identity verified
  close(i) + decision_lag (always before open(i+1))
            7. decision from confirmed state: targets become orders for session i+1
  open(i+1)   Deadline for reconciliation of i. A pending batch is invisible to the earlier decision
              except for its reservations. Inferred settlements cannot finance the execution batch of i.

Information rules:
- Central invariant: the ledger of session i (fills, cash, positions, marks, settlements) is a function of records
  published by open(i+1), its evidence deadline. Records published later can neither change nor confirm it.
  `qr.backtest.invariance` tests this by re-running on truncated data.
- Decisions see only records with available_at <= decision_time. They use the latest such coherent raw close in the
  share basis known then, quality eligibility at decision_time and membership on that date.
- A strategy receives a detached copy of the knowable records and no reference to the dataset. This prevents
  accidental look-ahead. It does not contain hostile Python code, which could inspect the process. Untrusted
  strategies need a separate process that only ever receives the detached context.
- Execution-day data never set the submitted quantity. Actual volume bounds feasible fills. The volume cap uses
  the decision bar's volume. They do decide, afterwards, whether a fill can have happened at all: a missing,
  incoherent or zero-volume record is no evidence of a trade, so the order stays unfilled whatever the quality
  policy says about the record. Suspicious but coherent prices remain executable.
- A split announced only after its ex-date open makes the share count unobservable. The run is refused if a position
  or an order is affected (UnobservableActionError).
- Fills and valuation use raw prices. Adjusted prices are available to strategies only through `ctx.view`.

Order handling (deterministic): sells execute before buys, symbols in sorted order. An order is cancelled
(`unfilled`) if the execution record is missing or inadmissible. It is clipped (`partial`)
by the volume cap or by available cash. Unfilled remainders are not carried over; the next decision re-targets.
Long-only, no leverage and no negative cash in this milestone.
"""
from __future__ import annotations

import math
import types
import marshal
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, NamedTuple

import numpy as np
import pandas as pd

from ..data.calendar import to_session_date, to_utc_instant
from ..data.model import MarketData, PointInTimeView, validate_membership
from ..data.quality import QualityDecision, QualityPolicy, assess
from ..data.sources import calendar_descriptor, canonical_json, content_fingerprint, sha256_bytes


class BacktestError(ValueError):
    """Invalid inputs or configuration."""


class UnobservableActionError(BacktestError):
    """A corporate action unknown at its effective time would change the share basis of a position or an order."""


class AccountingError(AssertionError):
    """An accounting invariant was violated (a bug, never a data problem)."""


# =========================================================================== configuration

@dataclass(frozen=True)
class DelistingPolicy:
    """How a position in a delisted security is closed.

    Evidence. An explicit `delistings` row settles at the first session open after `last_date` at which the row is
    known (`available_at`). With `infer_from_membership`, a held symbol whose membership has ended and which has no
    record for the current session by its evidence deadline is *presumed* delisted at that session. Later records
    never undo a settlement. At that time a vendor gap right after an index exit cannot be told from a delisting, so
    presumptions are always reported as assumptions. infer_from_membership=False requires explicit evidence; the
    position then stays at its last mark until it trades.

    Attribution. The membership end, the last trading date, the announcement and the settlement are different dates.
    A right belongs to a listing episode: the sessions from one membership interval start up to the next. A verified
    row is matched through the episode that contains its `last_date`, whatever the other dates are.

    Proceeds per share without verified proceeds:
      method="last_close":  the last coherent raw close (the frozen milestone assumption)
      method="recovery":    recovery_fraction x that close (0.0 = bankruptcy, total loss)
    unverified="cash" explicitly opts into the legacy spendable estimate convention.
    The default unverified="claim" keeps it as a non-spendable, non-tradable claim marked at the estimate until verified proceeds
    are known. The estimate of a claim follows the latest coherent close of its episode, from that close's publication.
    Cash estimates are not revised by later closes. Verified proceeds that become known after an estimate was booked as cash are applied as a true-up.
    """
    method: str = "last_close"
    recovery_fraction: float = 1.0
    infer_from_membership: bool = True
    unverified: str = "claim"

    def __post_init__(self):
        if self.method not in ("last_close", "recovery"):
            raise BacktestError("delisting method must be 'last_close' or 'recovery'")
        if not 0.0 <= self.recovery_fraction <= 1.0:
            raise BacktestError("recovery_fraction must be in [0, 1]")
        if self.method == "last_close" and self.recovery_fraction != 1.0:
            raise BacktestError("recovery_fraction applies only to method='recovery'")
        if self.unverified not in ("cash", "claim"):
            raise BacktestError("unverified must be 'cash' or 'claim'")

    def proceeds(self, last_close: float) -> float:
        return last_close * (1.0 if self.method == "last_close" else self.recovery_fraction)

    @property
    def label(self) -> str:
        return "assumed: last close" if self.method == "last_close" else \
            f"assumed: {self.recovery_fraction:g} x last close"


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 1_000_000.0
    execution: str = "next_open"              # or "next_close"
    decision_lag: str = "0min"                # decision_time = session close + lag
    commission_bps: float = 0.0               # of traded notional
    commission_per_share: float = 0.0
    commission_min: float = 0.0               # per order with a fill
    half_spread_bps: float = 0.0
    slippage_bps: float = 0.0
    cost_multiplier: float = 1.0              # 2.0 and 3.0 for cost-sensitivity scenarios
    participation_cap: float | None = None    # max fill as a fraction of the decision bar's volume
    lot_size: float = 1.0                     # shares traded in multiples of this
    ineligible_action: str = "exit"           # held ineligible symbols: "exit" (target 0) or "hold"
    allow_static_universe: bool = False
    delisting: DelistingPolicy = DelistingPolicy()
    accounting_tolerance: float = 1e-9        # relative tolerance of the daily identity checks

    def __post_init__(self):
        if not (math.isfinite(self.initial_cash) and self.initial_cash > 0):
            raise BacktestError("initial_cash must be positive")
        if self.execution not in ("next_open", "next_close"):
            raise BacktestError("execution must be 'next_open' or 'next_close'")
        if pd.isna(pd.Timedelta(self.decision_lag)) or pd.Timedelta(self.decision_lag) < pd.Timedelta(0):
            raise BacktestError("decision_lag cannot be negative")
        for name in ("commission_bps", "commission_per_share", "commission_min", "half_spread_bps",
                     "slippage_bps", "cost_multiplier"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise BacktestError(f"{name} must be finite and non-negative")
        if self.participation_cap is not None and not 0 < self.participation_cap <= 1:
            raise BacktestError("participation_cap must be in (0, 1]")
        if not (math.isfinite(self.lot_size) and self.lot_size > 0):
            raise BacktestError("lot_size must be positive")
        if self.ineligible_action not in ("exit", "hold"):
            raise BacktestError("ineligible_action must be 'exit' or 'hold'")

    def costs(self, qty: float, price: float) -> tuple[float, float, float]:
        """(commission, half-spread, slippage) in cash for a fill of |qty| shares at raw price `price`."""
        q = abs(qty)
        if q == 0:
            return 0.0, 0.0, 0.0
        notional = q * price
        m = self.cost_multiplier
        commission = max(self.commission_min, self.commission_per_share * q + notional * self.commission_bps / 1e4)
        return commission * m, notional * self.half_spread_bps / 1e4 * m, notional * self.slippage_bps / 1e4 * m


# =========================================================================== decision context

@dataclass
class DecisionContext:
    """Detached decision inputs. Cash includes reservations. Spendable cash is cash minus reserved_cash.
    Claims list (symbol, last session, entitled shares, estimated price), including legacy cash estimates.
    """
    date: pd.Timestamp
    decision_time: pd.Timestamp
    eligible: tuple
    positions: dict          # symbol -> shares currently held (current share basis)
    cash: float
    value: float             # tradable portfolio value at decision prices
    prices: dict             # symbol -> latest raw close available at decision_time (share basis known then)
    reserved_cash: float
    pending_symbols: tuple
    claims: tuple
    view: PointInTimeView    # bars, adjusted bars and corporate actions knowable at decision_time


Strategy = Callable[[DecisionContext], "Mapping[str, float] | pd.Series | None"]


# =========================================================================== result

@dataclass(frozen=True)
class BacktestResult:
    # daily, per session: value, cost_addback_value, cash, holdings, costs, dividends, P&L, turnover, exposure,
    # net_return. cost_addback_value = value + cumulative costs is an accounting attribution, NOT a cost-free
    # portfolio; the zero-cost portfolio is an independent simulation (run_cost_scenarios, multiplier 0).
    daily: pd.DataFrame
    positions: pd.DataFrame      # shares held at each close (session x symbol)
    orders: pd.DataFrame         # every order with decision_time, execution_time, status and reason
    trades: pd.DataFrame         # every fill with raw price and cost breakdown
    events: pd.DataFrame         # splits, dividends and delisting settlements applied to the portfolio
    assumptions: tuple           # assumptions that affect the result and must be reported
    config: BacktestConfig
    survivorship: str
    marks: pd.DataFrame          # per held position and session: shares, average cost, mark, its source and status
    unsettled: pd.DataFrame      # items still open at the end of the sample (delistings, dividends, claims)
    snapshots: pd.DataFrame
    execution_uncertain: bool
    identity: dict
    _batch: object = field(default=None, repr=False, compare=False)


# =========================================================================== engine

class _Right(NamedTuple):
    """Recovery entitlement of one terminal lot, held under (symbol index, listing episode).

    Shares, estimate and basis stay in the share basis of the session that recognised the right. `last` is the assumed
    last listed session at recognition (the membership end, or the date of the explicit row). It is information only:
    the verified last trading date may differ, so it never identifies the entitlement.
    """
    shares: float
    estimate: float      # per share
    basis: float         # average cost per share
    row: int             # session whose close underlies the estimate
    last: int
    at: int              # session that recognised the right


def _floor_lot(x: float, lot: float) -> float:
    if x <= 0:
        return 0.0
    return math.floor(x / lot + 1e-9) * lot


def _valid(p) -> bool:
    return bool(np.isfinite(p) and p > 0)


def _ns(instants: pd.DatetimeIndex) -> np.ndarray:
    return instants.tz_convert(None).to_numpy("datetime64[ns]").view("int64")


class _Market:
    """Session x symbol matrices of the raw data (no look-ahead logic here: callers apply availability)."""

    def __init__(self, data: MarketData, symbols: list[str], sessions: pd.DatetimeIndex):
        bars = data.full_history()
        actions = data.all_actions()
        pos = {d: i for i, d in enumerate(sessions)}
        col = {s: j for j, s in enumerate(symbols)}
        off = bars.loc[~bars["date"].isin(pos)]
        if len(off):
            raise BacktestError(f"{len(off)} bars are not on calendar sessions (e.g. {off.iloc[0]['symbol']} "
                                f"{off.iloc[0]['date'].date()}); fix the calendar or remove them explicitly")
        shape = (len(sessions), len(symbols))
        self.open = np.full(shape, np.nan)
        self.high = np.full(shape, np.nan)
        self.low = np.full(shape, np.nan)
        self.close = np.full(shape, np.nan)
        self.volume = np.full(shape, np.nan)
        self.avail = np.full(shape, np.iinfo("int64").max, dtype="int64")
        self.has_bar = np.zeros(shape, dtype=bool)
        r = bars["date"].map(pos).to_numpy()
        c = bars["symbol"].map(col).to_numpy()
        self.open[r, c] = bars["open"].to_numpy()
        self.high[r, c] = bars["high"].to_numpy()
        self.low[r, c] = bars["low"].to_numpy()
        self.close[r, c] = bars["close"].to_numpy()
        self.volume[r, c] = bars["volume"].to_numpy()
        self.avail[r, c] = bars["available_at"].dt.tz_convert(None).to_numpy("datetime64[ns]").view("int64")
        self.has_bar[r, c] = True
        self.split = np.ones(shape)
        self.dividend = np.zeros(shape)
        self.split_avail = np.full(shape, np.iinfo("int64").max, dtype="int64")
        self.dividend_avail = np.full(shape, np.iinfo("int64").max, dtype="int64")
        for a in actions.itertuples():
            if a.symbol not in col or a.ex_date < sessions[0] or a.ex_date > sessions[-1]:
                continue
            if a.ex_date not in pos:
                raise BacktestError(f"corporate action {a.symbol} {a.kind} ex_date {a.ex_date.date()} is not a session")
            if a.kind == "split":
                self.split[pos[a.ex_date], col[a.symbol]] = a.value
                self.split_avail[pos[a.ex_date], col[a.symbol]] = a.available_at.value
            else:
                self.dividend[pos[a.ex_date], col[a.symbol]] = a.value
                self.dividend_avail[pos[a.ex_date], col[a.symbol]] = a.available_at.value
        # evidence deadline of each session: the next session's open
        self.deadline = _ns(data.calendar.session_opens([*sessions[1:], data.calendar.next_session(sessions[-1])]))
        ohlc = np.stack([self.open, self.high, self.low, self.close])
        with np.errstate(invalid="ignore"):
            self.coherent = ((np.isfinite(ohlc) & (ohlc > 0)).all(axis=0)
                             & (self.low <= np.minimum(self.open, self.close))
                             & (np.maximum(self.open, self.close) <= self.high))
        self.published = self.has_bar & (self.avail <= self.deadline[:, None])
        self.markable = self.published & self.coherent
        self.tradable = self.markable & np.isfinite(self.volume) & (self.volume > 0)

    def refusal(self, i: int, s: int, price: float) -> str:
        """Why the record of session i is no evidence that an order in s could trade ('' if it is)."""
        if self.tradable[i, s]:
            return ""
        if not self.published[i, s] or not _valid(price):
            return "no execution price"
        if not self.coherent[i, s]:
            return "inadmissible execution record: incoherent prices"
        return "no trading: zero volume" if self.volume[i, s] == 0 else \
            "inadmissible execution record: invalid volume"

    def decision_price(self, i: int, s: int, t_ns: int):
        """Latest coherent raw close available at t (row <= i) and its volume, converted to the share basis of
        session i through the splits announced by t. Returns (price, volume) or (nan, nan)."""
        f = 1.0
        for j in range(i, -1, -1):
            if self.coherent[j, s] and self.avail[j, s] <= t_ns:
                return self.close[j, s] / f, self.volume[j, s] * f
            if self.split[j, s] != 1.0 and self.split_avail[j, s] <= t_ns:
                f *= self.split[j, s]
        return np.nan, np.nan


def _explicit_delistings(delistings, sessions, opens_ns, col, market: _Market) -> dict:
    """(symbol index, episode end) -> dict(last, due, proceeds or None, dated). `due` is the first session open after the last session
    at which the row is known (it may lie beyond the sample)."""
    out: dict = {}
    if delistings is None:
        return out
    need = {"symbol", "last_date", "proceeds_per_share"}
    if not need <= set(delistings.columns) <= need | {"available_at"}:
        raise BacktestError(f"delistings columns must be {sorted(need)}, optionally with available_at")
    pos = {d: i for i, d in enumerate(sessions)}
    dated = "available_at" in delistings.columns
    for r in delistings.itertuples():
        if r.symbol not in col:
            continue
        known = to_utc_instant(r.available_at).value if dated else np.iinfo("int64").min
        if known > market.deadline[-1]:
            continue
        s, last_date = col[r.symbol], to_session_date(r.last_date)
        if last_date > sessions[-1]:
            continue
        if last_date not in pos:
            raise BacktestError(f"delisting last_date {last_date.date()} is not a session")
        proceeds = None if pd.isna(r.proceeds_per_share) else float(r.proceeds_per_share)
        if proceeds is not None and not (math.isfinite(proceeds) and proceeds >= 0):
            raise BacktestError("verified proceeds_per_share must be finite and non-negative")
        last = pos[last_date]
        if (s, last) in out:
            raise BacktestError("duplicate recovery episode")
        due = max(last + 1, int(np.searchsorted(opens_ns, known, side="left")))
        out[s, last] = { "due": due, "proceeds": proceeds, "dated": dated}
    return out


def _membership_matrices(membership, sessions, symbols) -> tuple[np.ndarray, np.ndarray]:
    """(member on session i, index of the last session of the latest interval that ended before session i, or -1)."""
    member = np.ones((len(sessions), len(symbols)), dtype=bool)
    ended = np.full((len(sessions), len(symbols)), -1)
    if membership is not None:
        member[:] = False
        col = {s: j for j, s in enumerate(symbols)}
        for r in membership.itertuples():
            on = np.asarray(sessions >= r.start_date)
            if not pd.isna(r.end_date):
                over = np.asarray(sessions > r.end_date)
                on &= ~over
                ended[over, col[r.symbol]] = int(np.searchsorted(sessions, r.end_date, side="right")) - 1
            member[on, col[r.symbol]] = True
    return member, ended


# =========================================================================== engine

def run_backtest(data: MarketData, targets, config: BacktestConfig | None = None, *,
                 membership: pd.DataFrame | None = None, quality: QualityDecision | None = None,
                 delistings: pd.DataFrame | None = None, target_kind: str = "weights",
                 _strategy_id: str | None = None, _sessions=None) -> BacktestResult:
    """Run a daily backtest.

    targets: a DataFrame (index: decision session dates; columns: symbols; one row = the complete target
             portfolio, symbols absent from the columns = 0) of weights (`target_kind="weights"`, each >= 0 and
             summing to <= 1) or shares (`target_kind="shares"`); or a Strategy callable returning target
             weights (or None for no rebalance) for each session.
    quality: a QualityDecision for exactly this data. If omitted, the data is assessed with the default policy.
             Stop findings refuse the run; excluded or non-member symbols are ineligible at decision time.
    delistings: optional explicit delistings (symbol, last_date, proceeds_per_share[, available_at]; NaN proceeds =
             unknown). Without available_at the row is assumed known at the settlement open, and this is flagged.

    Do not reuse one callable instance across runs: to compare costs use run_cost_scenarios with a strategy factory.
    """
    cfg = config or BacktestConfig()
    if target_kind not in ("weights", "shares"):
        raise BacktestError("target_kind must be 'weights' or 'shares'")
    cal = data.calendar
    bars = data.full_history()
    actions = data.all_actions()
    membership = validate_membership(membership)
    if quality is None:
        quality = assess(bars, actions, membership, calendar=cal).apply(
            QualityPolicy(allow_static_universe=cfg.allow_static_universe))
    elif quality.report.input_fingerprint != content_fingerprint(bars, actions, membership):
        raise BacktestError("the quality decision was computed for different data")
    elif quality.report.calendar != cal:
        raise BacktestError("the quality decision was computed with a different exchange calendar")
    quality.raise_on_stop()
    if len(bars) == 0 and _sessions is None:
        raise BacktestError("no bars")

    symbols = sorted(set(bars["symbol"]) | (set(membership["symbol"]) if membership is not None else set()))
    sessions = cal.sessions(bars["date"].min(), bars["date"].max()) if _sessions is None else _sessions
    market = _Market(data, symbols, sessions)
    col = {s: j for j, s in enumerate(symbols)}
    S, D = len(symbols), len(sessions)
    opens = cal.session_opens(sessions)
    closes = cal.session_closes(sessions)
    lag = pd.Timedelta(cfg.decision_lag)
    decision_times = closes + lag
    exec_times = opens if cfg.execution == "next_open" else closes
    if (_ns(decision_times) >= market.deadline).any():
        raise BacktestError("a decision must precede the next session open, otherwise execution could be at or before "
                            "it and events at that open would be missed; reduce decision_lag")
    opens_ns = _ns(opens)
    explicit = _explicit_delistings(delistings, sessions, opens_ns, col, market)
    member, ended = _membership_matrices(membership, sessions, symbols)
    infer = cfg.delisting.infer_from_membership and membership is not None

    schedule = None
    if not callable(targets):
        schedule = _validate_targets(targets, sessions, col, target_kind)

    cash = cfg.initial_cash
    shares = np.zeros(S)
    avg_cost = np.zeros(S)
    last_mark = np.full(S, np.nan)
    mark_row = np.full(S, -1)                # session whose close is the current mark
    settled = np.zeros(S, dtype=bool)
    # Each terminal lot leaves the live book. Its basis and entitlement are frozen.
    rights: dict = {}                        # (symbol index, listing episode) -> _Right
    attributed = set()                       # verified rows applied to a lot or a right
    snapshots = []
    uncertain = False
    late_splits = []
    horizon = market.deadline[-1]
    cash_mode = cfg.delisting.unverified == "cash"
    # Latest membership start distinguishes a resumed listing from a previous estate.
    starts = np.full((D, S), -1)
    if membership is not None:
        for row in membership.itertuples():
            first = sessions.searchsorted(row.start_date)
            starts[first:, col[row.symbol]] = first
    # Listing episode of a verified row: the one containing its last trading date. Rows before the first membership
    # cannot concern a holding.
    episodes = [(s, starts[last, s]) for s, last in explicit if membership is None or starts[last, s] >= 0]
    if len(set(episodes)) != len(episodes):
        raise BacktestError("duplicate recovery episode: several verified rows for one listing")
    receivables: list[dict] = []             # dividends entitled on the ex-date but not yet announced
    realized = dividends = costs = 0.0
    prev_value = cfg.initial_cash
    pending: list[dict] = []
    daily, pos_rows, mark_rows, orders, trades, events = [], [], [], [], [], []
    assumptions = set()
    if quality.survivorship != "point-in-time universe":
        assumptions.add("static universe: BIASED (no point-in-time membership)")
    if schedule is not None:
        assumptions.add("precomputed targets: their point-in-time provenance is not verified")
    if any(not x["dated"] and x["due"] <= D for x in explicit.values()):
        assumptions.add("verified proceeds supplied without available_at: assumed known at the settlement open")

    def check_identity(i, value, holdings):
        unreal = float(np.sum(shares * (np.where(shares > 0, last_mark, 0.0) - avg_cost)))
        if not cash_mode:
            unreal += sum(x.shares * (x.estimate - x.basis) for x in rights.values())
        lhs = value - cfg.initial_cash
        rhs = realized + unreal + dividends - costs
        tol = cfg.accounting_tolerance * max(1.0, abs(value), cfg.initial_cash)
        if abs(lhs - rhs) > tol or cash < -tol or (shares < -1e-12).any():
            raise AccountingError(f"session {sessions[i].date()}: value change {lhs!r} != P&L {rhs!r} "
                                  f"(cash {cash!r})")
        return unreal

    def drop_orders(s, reason, at):
        nonlocal pending
        for order in pending:
            if order["s"] == s:
                order["record"]["confirmed_at"] = at
                _cancel(order, orders, reason)
        pending = [o for o in pending if o["s"] != s]

    def credit_dividend(i, s, held, per_share, reference, ex_i):
        nonlocal cash, dividends
        if per_share >= reference:
            raise BacktestError(f"{symbols[s]}: dividend {float(per_share)!r} with ex-date {sessions[ex_i].date()} is not "
                                f"below the last price {float(reference)!r}; impossible corporate action")
        cash += held * per_share
        dividends += held * per_share
        events.append({"time": opens[i], "symbol": symbols[s], "kind": "dividend", "value": per_share,
                       "shares_before": held, "shares_after": held, "cash": held * per_share,
                       "last_session": sessions[ex_i]})

    def episode_start(first):
        return pd.NaT if first < 0 else sessions[first]

    def rebase(s, at, j, cutoff):
        """Factor that turns a per-share amount of session j into the share basis of session `at`. As for a live
        lot, the run is refused once a split that was still hidden at the cutoff becomes known."""
        span = slice(min(at, j) + 1, max(at, j) + 1)
        ratios, published = market.split[span, s], market.split_avail[span, s]
        late_splits.extend(published[(ratios != 1) & (published > cutoff)])
        factor = float(np.prod(ratios[published <= cutoff]))
        return factor if j > at else 1 / factor

    def settle(i, s, proceeds, last_i, inferred=False):
        nonlocal cash, realized
        key = (s, starts[last_i, s])
        prior = rights.get(key)
        if prior is not None and proceeds is None:
            return
        if prior is None:
            q, basis, source_row = shares[s], avg_cost[s], mark_row[s]
            if q == 0:
                return
            shares[s] = avg_cost[s] = 0.
        else:
            q, estimate, basis, source_row, _, at = rights.pop(key)
            if last_i > at:  # trading resumed after the presumption: express the payment in the right's share basis
                proceeds *= rebase(s, at, last_i, opens_ns[i])
        source = "verified proceeds"
        kind = "delisting"
        if proceeds is None:
            source = cfg.delisting.label
            assumptions.add(f"delisting proceeds {source}")
            proceeds = cfg.delisting.proceeds(last_mark[s])
            rights[key] = _Right(q, proceeds, basis, source_row, last_i, i)
            if not cash_mode:
                kind = "delisting_claim"
        amount = q * proceeds
        before = q
        if kind == "delisting_claim":
            amount = 0.
        elif prior is not None and cash_mode:
            kind = "delisting_true_up"
            before = 0.
            proceeds -= estimate
            amount = q * proceeds
            if cash + amount < 0:
                raise BacktestError("estimated recovery already spent; use claims")
            realized += amount
        else:
            realized += amount - q * basis
        cash += amount
        events.append(dict(time=opens[i], symbol=symbols[s], kind=kind, value=proceeds,
                           shares_before=before, shares_after=0., cash=amount, source=source,
                           last_session=sessions[last_i], episode=episode_start(key[1]),
                           confirmed_at=market.deadline[i] if inferred else opens_ns[i]))

    def refresh(i, cutoff):
        # Admit delayed closes prospectively. Never replace a newer mark with an older one.
        for s in np.flatnonzero(shares > 0):
            for j in range(i, mark_row[s], -1):
                if market.coherent[j, s] and market.avail[j, s] <= cutoff:
                    ratios = market.split[j + 1:i + 1, s]
                    known = market.split_avail[j + 1:i + 1, s] <= cutoff
                    last_mark[s] = market.close[j, s] / np.prod(ratios[known])
                    mark_row[s] = j
                    break
        # An outstanding claim is marked by the same rule, with closes of its own listing episode only. This changes
        # neither cash nor any verified payment. An estimate already booked as cash is not revised.
        for key, x in list(rights.items()):
            s, rows = key[0], slice(x.row + 1, i + 1)
            newer = np.flatnonzero(market.coherent[rows, s] & (market.avail[rows, s] <= cutoff)
                                   & (starts[rows, s] == key[1]))
            if len(newer) and cash_mode:
                assumptions.add("recovery estimates booked as cash ignore closes published after the booking")
            elif len(newer):
                j = x.row + 1 + int(newer[-1])
                rights[key] = x._replace(row=j, estimate=cfg.delisting.proceeds(
                    market.close[j, s] * rebase(s, x.at, j, cutoff)))

    for i in range(D):
        day_notional = 0.
        t_dec = decision_times[i]
        t_ns = t_dec.value
        settled[starts[i] == i] = False
        refresh(i - 1, opens_ns[i])
        for s in np.flatnonzero(market.split[i] != 1.0):
            r = market.split[i, s]
            if market.split_avail[i, s] > opens_ns[i]:
                if shares[s] > 0 or any(o["s"] == s for o in pending):
                    late_splits.append(market.split_avail[i, s])
                continue
            if shares[s] > 0:
                events.append({"time": opens[i], "symbol": symbols[s], "kind": "split", "value": r,
                               "shares_before": shares[s], "shares_after": shares[s] * r, "cash": 0.0})
            shares[s] *= r
            avg_cost[s] /= r
            last_mark[s] /= r
            for o in pending:
                if o["s"] == s:
                    o["target"] *= r
                    o["ref_volume"] *= r
        for x in [x for x in receivables if x["due"] == i]:
            receivables.remove(x)
            credit_dividend(i, x["s"], x["shares"], x["per_share"], x["reference"], x["ex"])
        for s in np.flatnonzero((market.dividend[i] != 0.0) & (shares > 0)):
            if market.dividend_avail[i, s] <= opens_ns[i]:
                credit_dividend(i, s, shares[s], market.dividend[i, s], last_mark[s], i)
            else:  # entitled, but nobody can know or spend it before the announcement
                due = int(np.searchsorted(opens_ns, market.dividend_avail[i, s], side="left"))
                receivables.append({"s": s, "shares": shares[s], "per_share": market.dividend[i, s], "ex": i,
                                    "due": due, "reference": last_mark[s]})
                if market.dividend_avail[i, s] <= horizon:
                    assumptions.add("dividends announced after the ex-date open are booked at their announcement")
        # Published settlement at this open belongs only to the named estate.
        for (s, last), x in sorted(explicit.items()):
            if x["due"] != i:
                continue
            current = starts[i, s] == starts[last, s]
            if current:
                drop_orders(s, "delisted", opens[i])
                settled[s] = True
            if current or (s, starts[last, s]) in rights:
                attributed.add((s, last))
                settle(i, s, x["proceeds"], last)

        # Take a pre-confirmation copy BEFORE inspecting today's execution record.
        candidates = (shares > 0) & ~member[i] & (ended[i] >= 0) & infer
        pending_ids = {o["s"] for o in pending}
        unresolved = any(market.avail[i, s] > t_ns for s in pending_ids)
        unknown_exit = candidates & (market.avail[i] > t_ns)
        blocked = unknown_exit.copy()
        if unresolved:
            for s in pending_ids:
                blocked[s] = True
        reserve = unresolved and any(o["target"] > shares[o["s"]] for o in pending)
        prior_cash, prior_shares = cash, shares.copy()
        prior_rights = rights.copy()
        # All legs use one confirmation clock because sale proceeds can finance purchases.
        if pending:
            confirmation = min(market.deadline[i], max(market.avail[i, s] for s in pending_ids))
            for order in pending:
                order["record"]["confirmed_at"] = confirmation
            uncertain |= any(not market.markable[i, s] or not np.isfinite(market.volume[i, s])
                             or market.volume[i, s] < 0 for s in pending_ids)
            price_row = market.open[i] if cfg.execution == "next_open" else market.close[i]
            cash, realized, costs, day_notional = _execute(
                pending, price_row, market, i, exec_times[i], cfg, symbols, shares, avg_cost, cash, realized, costs,
                orders, trades, confirmation)
            pending = []
        # A missing record is established only by the deadline. Its cash cannot fund this batch.
        confirmed_cash = prior_cash if unresolved else cash
        visible = prior_shares if unresolved else shares.copy()
        valid_close = market.markable[i]
        last_mark = np.where(valid_close, market.close[i], last_mark)
        mark_row = np.where(valid_close, i, mark_row)
        refresh(i, market.deadline[i])
        # Presume after marking, so that the estimate uses every close published by the deadline.
        for s in np.flatnonzero(candidates & ~market.published[i]):
            settle(i, s, None, ended[i, s], inferred=True)
            assumptions.add("delisting presumed: membership ended and the symbol stopped trading")
        held = shares > 0
        if (held & ~np.isfinite(last_mark)).any():
            raise AccountingError("a held position has no valuation price")
        stale = held & ~valid_close
        holdings = float(np.sum(np.where(held, shares * last_mark, 0.0)))
        claim_value = 0.
        if not cash_mode:
            for (s, first), x in sorted(rights.items()):
                claim_value += x.shares * x.estimate
                mark_rows.append((sessions[i], symbols[s], x.shares, x.basis, x.estimate, sessions[x.row],
                                  market.avail[x.row, s], "claim", sessions[x.last], episode_start(first)))
        holdings += claim_value
        value = cash + holdings
        unreal = check_identity(i, value, holdings)
        # A zero denominator can reflect ruin or a recoverable zero mark.
        daily.append({"date": sessions[i], "value": value, "cost_addback_value": value + costs, "cash": cash,
                      "holdings": holdings, "cum_costs": costs, "cum_dividends": dividends,
                      "realized_pnl": realized, "unrealized_pnl": unreal, "traded_notional": day_notional,
                      "turnover": day_notional / prev_value if prev_value > 0 else np.nan,
                      "gross_exposure": holdings / value if value > 0 else np.nan,
                      "net_exposure": holdings / value if value > 0 else np.nan,
                      "stale_positions": int(stale.sum()),
                      "delisted_claims": claim_value})
        for s in np.flatnonzero(held):
            j = mark_row[s]
            mark_rows.append((sessions[i], symbols[s], shares[s], avg_cost[s], last_mark[s], sessions[j],
                              market.avail[j, s], "stale" if stale[s] else "close", pd.NaT, episode_start(starts[i, s])))
        if stale.any():
            assumptions.add("held positions valued at their last available close on days without a valid close")
        pos_rows.append(shares.copy())
        prev_value = value
        # Strategy clock. Unresolved batches lock buys and the affected holdings until next open.
        if any(t <= t_ns for t in late_splits):
            raise UnobservableActionError("held split announced only after the open")
        exec_t = exec_times[i + 1] if i + 1 < D else pd.NaT
        dec_px = np.full(S, np.nan)
        dec_vol = np.full(S, np.nan)
        for s in range(S):
            if not settled[s]:
                dec_px[s], dec_vol[s] = market.decision_price(i, s, t_ns)
        known = (visible > 0) & np.isfinite(dec_px)
        reserved = confirmed_cash if reserve else 0.
        v_dec = confirmed_cash + float(np.sum(visible[known] * dec_px[known]))
        elig = set(quality.eligible_symbols(t_dec)) - set(np.asarray(symbols)[settled])
        positions = {symbols[s]: float(visible[s]) for s in np.flatnonzero(visible)}
        prices = {symbols[s]: float(dec_px[s]) for s in np.flatnonzero(np.isfinite(dec_px))}
        claims = tuple((symbols[s], sessions[x.last], x.shares, x.estimate)
                       for (s, _), x in sorted(prior_rights.items()))
        locked = tuple(symbols[s] for s in np.flatnonzero(blocked))
        eligible = tuple(sorted(elig))
        raw = None
        if schedule is None:
            ctx = DecisionContext(sessions[i], t_dec, eligible, positions.copy(), float(confirmed_cash),
                                  v_dec, prices.copy(), reserved, locked, claims, data.as_of(t_dec))
            out = targets(ctx)
            if out is not None:
                raw = _validate_row(pd.Series(out, dtype="float64"), col, "weights")
        else:
            raw = schedule.get(sessions[i])
        unavailable = settled | blocked
        if raw is None:
            if cfg.ineligible_action == "exit":
                pending = _forced_exits(visible, elig, symbols, unavailable, t_dec, exec_t, market, i)
        else:
            pending = _orders_for(raw, target_kind if schedule is not None else "weights", v_dec, dec_px,
                                  dec_vol, visible, elig, symbols, unavailable, cfg, t_dec, exec_t, orders)
            if reserve:
                pending = [o for o in pending if o["target"] <= visible[o["s"]]
                           or _cancel(o, orders, "cash reserved pending confirmation")]
        intent = tuple((symbols[o["s"]], o["target"], o["record"]["requested"]) for o in pending)
        submitted = () if raw is None else tuple((symbols[k], float(raw[k])) for k in np.flatnonzero(raw))
        snapshots.append(dict(rebalance=raw is not None, targets=submitted, date=sessions[i], decision_time=t_dec, cash=confirmed_cash, reserved_cash=reserved,
                              positions=tuple(positions.items()), prices=tuple(prices.items()), value=v_dec,
                              claims=claims, eligible=eligible, pending_symbols=locked, orders=intent))
        if i + 1 == D:
            for o in pending:
                _cancel(o, orders, "no execution session")
            pending = []

    if any(t <= horizon for t in late_splits):
        raise UnobservableActionError("held split announced only after the open")
    if uncertain:
        assumptions.add("unresolved execution evidence: diagnostic run only")
    # Reject contradictory evidence only within the completed accounting horizon.
    for s, last in explicit:
        same_listing = starts[last + 1:, s] <= last
        if (same_listing & (market.avail[last + 1:, s] <= horizon)).any():
            raise BacktestError("published bars after delisting require a distinct listing episode")
        # A verified row for a lot that was held must reach it. Otherwise the lot went live into a new episode.
        if (pos_rows[last][s] > 0 and (s, last) not in attributed and (s, starts[last, s]) not in rights
                and starts[-1, s] != starts[last, s]):
            raise BacktestError(f"{symbols[s]}: ambiguous re-entry with an unresolved live lot; the verified recovery of "
                                f"{sessions[last].date()} cannot be attributed. Separate the episodes in the membership "
                                "and enable membership inference")

    daily_df = pd.DataFrame(daily).set_index("date")
    prev = np.concatenate([[cfg.initial_cash], daily_df["value"].to_numpy()[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_df["net_return"] = np.where(prev > 0, daily_df["value"].to_numpy() / prev - 1, np.nan)
    marks = _frame(mark_rows, MARK_COLUMNS)

    # ---- items still open after the last session
    unsettled = [{"symbol": symbols[x["s"]], "kind": "dividend pending payment", "shares": x["shares"],
                  "marked_value": 0., "expected_cash": x["shares"] * x["per_share"],
                  "last_session": sessions[x["ex"]]} for x in receivables
                 if market.dividend_avail[x["ex"], x["s"]] <= horizon]
    for (s, first), r in sorted(rights.items()):
        # a verified row of the same episode that is known but settles only after the sample
        last, x = next(((last, x) for (k, last), x in explicit.items() if k == s and starts[last, s] == first),
                       (None, None))
        expected = np.nan
        if x and x["proceeds"] is not None:
            paid = x["proceeds"] * (rebase(s, r.at, last, horizon) if last > r.at else 1.)
            expected = r.shares * (paid - (r.estimate if cash_mode else 0.))
        unsettled.append(dict(symbol=symbols[s], kind="cash estimate" if cash_mode else "claim", shares=r.shares,
                              marked_value=0. if cash_mode else r.shares * r.estimate, expected_cash=expected,
                              last_session=sessions[r.last], episode=episode_start(first)))
    for s in np.flatnonzero(shares > 0):
        x = next((x for (k, last), x in explicit.items() if k == s and last >= starts[-1, s]
                  and x["due"] >= D), None)
        marked = shares[s] * last_mark[s]
        if x is not None:
            expected = shares[s] * x["proceeds"] if x["proceeds"] is not None else np.nan
            kind = "delisting settles after the sample"
        elif membership is not None and (not member[-1, s] or (
                membership.loc[membership["symbol"] == symbols[s], "end_date"] == sessions[-1]).any()):
            kind, expected = "membership ended: exit or delisting unresolved", np.nan
        else:
            continue
        unsettled.append({"symbol": symbols[s], "kind": kind, "shares": shares[s], "marked_value": marked,
                          "expected_cash": expected})
    if unsettled:
        assumptions.add("terminal value excludes the outcome of unsettled items (see result.unsettled)")

    if schedule is not None:
        rows = [[str(d), v.tolist()] for d, v in sorted(schedule.items())]
        _strategy_id = "frame:" + sha256_bytes(canonical_json([target_kind, symbols, rows]).encode())
    identity = {"data": quality.report.input_fingerprint,
                "calendar": canonical_json(calendar_descriptor(cal)),
                "quality": sha256_bytes(repr((quality.policy, quality.report.config)).encode()),
                "delistings": sha256_bytes(b"" if delistings is None else delistings.to_csv(index=False).encode()),
                "config": repr(replace(cfg, cost_multiplier=1.0)),
                "targets": _strategy_id}          # None: a strategy instance, whose initial state is unverified
    positions = pd.DataFrame(np.array(pos_rows), index=sessions, columns=symbols)
    return BacktestResult(daily=daily_df, positions=positions, orders=_frame(orders, ORDER_COLUMNS),
                          trades=_frame(trades, TRADE_COLUMNS), events=_frame(events, EVENT_COLUMNS),
                          assumptions=tuple(sorted(assumptions)), config=cfg, survivorship=quality.survivorship,
                          marks=marks, snapshots=pd.DataFrame(snapshots), execution_uncertain=uncertain,
                          unsettled=_frame(unsettled, UNSETTLED_COLUMNS), identity=identity)


ORDER_COLUMNS = ("decision_time", "execution_time", "symbol", "target", "requested", "filled", "status", "reason", "confirmed_at")
TRADE_COLUMNS = ("decision_time", "execution_time", "symbol", "quantity", "price", "notional", "commission",
                 "spread_cost", "slippage_cost", "total_cost", "confirmed_at")
EVENT_COLUMNS = ("time", "symbol", "kind", "value", "shares_before", "shares_after", "cash", "source",
                 "last_session", "confirmed_at", "episode")
# last_session: a dividend's ex-date, the verified last trading date, or (for a presumption) the assumed last listed
# session. episode: first session of the listing episode. Pair a claim with its payment by (symbol, episode).
MARK_COLUMNS = ("date", "symbol", "shares", "average_cost", "mark", "mark_session", "mark_available_at", "status", "last_session",
                "episode")
UNSETTLED_COLUMNS = ("symbol", "kind", "shares", "marked_value", "expected_cash", "last_session", "episode")


def _frame(rows, columns) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(columns))
    if "confirmed_at" in df:
        stamps = [r.get("confirmed_at", r.get("time", r.get("decision_time"))) for r in rows]
        df["confirmed_at"] = pd.to_datetime(stamps, utc=True).astype("datetime64[ns, UTC]")
    for c in df.columns.intersection(["decision_time", "execution_time", "time", "mark_available_at"]):
        df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[ns, UTC]")  # also when empty or all missing
    for c in df.columns.intersection(["last_session", "mark_session", "episode"]):
        df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def _validate_row(row: pd.Series, col: dict, kind: str) -> np.ndarray:
    if not row.index.is_unique:
        raise BacktestError("duplicate target symbol in rebalance")
    unknown = [s for s in row.index if s not in col]
    if unknown:
        raise BacktestError(f"targets for unknown symbols {unknown}")
    v = np.zeros(len(col))
    for s, x in row.items():
        v[col[s]] = x
    if not np.isfinite(v).all() or (v < 0).any():
        raise BacktestError("targets must be finite and non-negative (long-only; NaN is not allowed)")
    if kind == "weights" and v.sum() > 1.0 + 1e-9:
        raise BacktestError(f"target weights sum to {v.sum()!r} > 1 (no leverage)")
    return v


def _validate_targets(targets, sessions, col, kind) -> dict:
    if not isinstance(targets, pd.DataFrame):
        raise BacktestError("targets must be a DataFrame or a callable")
    out = {}
    valid = set(sessions)
    for d, row in targets.iterrows():
        d = to_session_date(d)
        if d not in valid:
            raise BacktestError(f"target date {d.date()} is not a session in the data range")
        if d in out:
            raise BacktestError(f"duplicate target date {d.date()}")
        out[d] = _validate_row(row.astype("float64"), col, kind)
    return out


def _cancel(o: dict, orders: list, reason: str) -> bool:
    orders.append({**o["record"], "filled": 0.0, "status": "unfilled", "reason": _reason(o, reason)})
    return False


def _reason(o: dict, extra: str) -> str:
    base = o["record"].get("reason", "")
    return "; ".join(x for x in (base, extra) if x)


def _forced_exits(shares, elig, symbols, settled, t_dec, t_exec, market: _Market, i: int) -> list:
    out = []
    for s, sym in enumerate(symbols):
        if shares[s] > 0 and not settled[s] and sym not in elig:
            record = {"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": 0.0,
                      "requested": -shares[s], "reason": "ineligible: exit"}
            ref_volume = market.decision_price(i, s, t_dec.value)[1]  # decision-time volume, as for any order
            out.append({"s": s, "target": 0.0, "ref_volume": ref_volume, "record": record})
    return out


def _orders_for(target_vec, kind, v_dec, dec_px, dec_vol, shares, elig, symbols, settled, cfg, t_dec, t_exec,
                orders) -> list:
    pending = []
    for s, sym in enumerate(symbols):
        if settled[s]:
            continue
        current = shares[s]
        want = target_vec[s]
        reason = ""
        if sym not in elig:
            if want > 0 and current == 0:
                orders.append({"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": want,
                               "requested": 0.0, "filled": 0.0, "status": "rejected", "reason": "ineligible"})
                continue
            if cfg.ineligible_action == "hold":
                continue
            want, reason = 0.0, "ineligible: exit"
            target_shares = 0.0
        elif kind == "shares":
            target_shares = _floor_lot(want, cfg.lot_size)
        elif want == 0:
            target_shares = 0.0
        elif not _valid(dec_px[s]):
            orders.append({"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": want,
                           "requested": 0.0, "filled": 0.0, "status": "rejected", "reason": "no decision price"})
            continue
        else:
            target_shares = _floor_lot(want * v_dec / dec_px[s], cfg.lot_size)
        qty = target_shares - current
        if qty == 0:
            continue
        record = {"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": target_shares,
                  "requested": qty, "reason": reason}
        pending.append({"s": s, "target": target_shares, "ref_volume": dec_vol[s], "record": record})
    return pending


def _execute(pending, price_row, market: _Market, i, t_exec, cfg, symbols, shares, avg_cost, cash, realized, costs,
             orders, trades, confirmation):
    notional_total = 0.0
    sells, buys = [], []
    for o in sorted(pending, key=lambda o: o["s"]):
        s = o["s"]
        qty = o["target"] - shares[s]  # re-derived after any split at this open
        o["record"]["requested"] = qty
        p = price_row[s]
        refused = market.refusal(i, s, p)
        if refused:
            _cancel(o, orders, refused)
            continue
        limit = abs(qty)
        reason = ""
        if cfg.participation_cap is not None:
            vol = o["ref_volume"]
            cap = _floor_lot(cfg.participation_cap * vol, cfg.lot_size) if np.isfinite(vol) and vol > 0 else 0.0
            if cap < limit:
                limit, reason = cap, "volume cap"
        if limit > market.volume[i, s]:
            limit = math.floor(market.volume[i, s] / cfg.lot_size) * cfg.lot_size
            reason = "session volume"
        if limit == 0:
            _cancel(o, orders, reason or "zero quantity")
            continue
        (sells if qty < 0 else buys).append([o, s, p, limit, reason])

    def fill(o, s, p, q, reason, signed):
        nonlocal cash, realized, costs, notional_total
        com, spr, slp = cfg.costs(q, p)
        total = com + spr + slp
        if signed < 0:
            realized += (p - avg_cost[s]) * q
            shares[s] -= q
            if shares[s] <= 1e-12:
                shares[s], avg_cost[s] = 0.0, 0.0
            cash += q * p - total
        else:
            avg_cost[s] = (avg_cost[s] * shares[s] + p * q) / (shares[s] + q)
            shares[s] += q
            cash -= q * p + total
        costs += total
        notional_total += q * p
        requested = abs(o["record"]["requested"])
        status = "filled" if q >= requested - 1e-12 else "partial"
        orders.append({**o["record"], "filled": signed * q, "status": status, "reason": _reason(o, reason)})
        trades.append({"decision_time": o["record"]["decision_time"], "execution_time": t_exec,
                       "symbol": symbols[s], "quantity": signed * q, "price": p, "notional": q * p,
                       "commission": com, "spread_cost": spr, "slippage_cost": slp, "total_cost": total, "confirmed_at": confirmation})

    for o, s, p, q, reason in sells:
        if sum(cfg.costs(q, p)) > q * p + cash:
            _cancel(o, orders, "costs exceed proceeds and cash")
            continue
        fill(o, s, p, q, reason, -1)

    def need(q, p):
        return q * p + sum(cfg.costs(q, p)) if q > 0 else 0.0

    if buys:
        qs = [b[3] for b in buys]
        total = sum(need(q, b[2]) for q, b in zip(qs, buys))
        if total > cash:
            k = max(cash, 0.0) / total
            qs = [_floor_lot(q * k, cfg.lot_size) for q in qs]
            while sum(need(q, b[2]) for q, b in zip(qs, buys)) > cash and any(q > 0 for q in qs):
                j = max(range(len(qs)), key=lambda n: (qs[n] * buys[n][2], -n))
                qs[j] = max(0.0, qs[j] - cfg.lot_size)
            for b, q in zip(buys, qs):
                if q < b[3]:
                    b[4] = "insufficient cash"
                b[3] = q
        for o, s, p, q, reason in buys:
            if q <= 0:
                _cancel(o, orders, reason or "insufficient cash")
                continue
            fill(o, s, p, q, reason, +1)
    return cash, realized, costs, notional_total


def same_result(a: BacktestResult, b: BacktestResult) -> bool:
    """Exact equality of every simulated table."""
    return all(getattr(a, f).equals(getattr(b, f))
               for f in ("daily", "positions", "orders", "trades", "events", "marks", "snapshots", "unsettled"))


def _strategy_digest(factory, strategy, seed):
    """Fingerprint the implementation and initial parameters of supported trusted Python callbacks."""
    def describe(value):
        if isinstance(value, np.random.Generator):
            return describe(value.bit_generator.state)
        if isinstance(value, types.FunctionType):
            return [value.__module__, value.__qualname__, sha256_bytes(marshal.dumps(value.__code__)),
                    describe(value.__defaults__), describe(value.__kwdefaults__),
                    [describe(cell.cell_contents) for cell in value.__closure__ or ()]]
        if isinstance(value, type):
            return [value.__module__, value.__qualname__, describe(value.__call__), describe(value.__init__)
                    if isinstance(value.__init__, types.FunctionType) else None]
        if isinstance(value, (list, tuple)):
            return [type(value).__name__, [describe(v) for v in value]]
        if isinstance(value, dict):
            return [[describe(k), describe(v)] for k, v in value.items()]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, pd.Timestamp):
            return ["Timestamp", value.isoformat()]
        if callable(value) and hasattr(value, "__dict__") and isinstance(type(value).__call__, types.FunctionType):
            return [describe(type(value)), describe(vars(value))]
        raise BacktestError("unsupported strategy state; use explicit serialisable parameters")

    try:
        descriptor = canonical_json(describe((factory, strategy, seed)))
    except (RecursionError, TypeError, ValueError) as exc:
        raise BacktestError("strategy state is not reproducible") from exc
    return "factory:" + sha256_bytes(descriptor.encode())


def run_cost_scenarios(data: MarketData, targets: pd.DataFrame | None = None, config: BacktestConfig | None = None,
                       multipliers=(0.0, 1.0, 2.0, 3.0), *, strategy_factory: Callable[[int], Strategy] | None = None,
                       seed: int = 0, quality: QualityDecision | None = None, **kwargs) -> dict:
    """Independent full re-simulations with transaction costs scaled by each multiplier (A6 cost sensitivity).

    Each scenario starts from the initial cash, so cash, position sizes, cash-constrained fills and compounding
    follow that scenario's own cost path. Multiplier 0 is the zero-cost (gross) portfolio.

    Give either a target frame or `strategy_factory(seed)`, which must build a new strategy in its initial state. A
    strategy instance is refused. Compare initial callbacks and replay every multiplier in reverse order.
    Callable reports require one batch. This contract assumes trusted, self-contained callbacks.
    """
    cfg = config or BacktestConfig()
    if strategy_factory is None and callable(targets):
        raise BacktestError("a strategy instance cannot be shared between cost scenarios; pass strategy_factory=, a "
                            "callable that takes the seed and returns a new strategy")
    if (targets is None) == (strategy_factory is None):
        raise BacktestError("give exactly one of targets or strategy_factory")
    multipliers = [float(m) for m in multipliers]
    if not multipliers or len(set(multipliers)) != len(multipliers):
        raise BacktestError("cost multipliers must be non-empty and unique")
    if quality is None:
        quality = assess(data.full_history(), data.all_actions(), kwargs.get("membership"),
                         calendar=data.calendar).apply(QualityPolicy(allow_static_universe=cfg.allow_static_universe))
    built: list = []
    batch = object()
    baseline = None

    def simulate(m):
        nonlocal baseline
        strategy, name = targets, None
        if strategy_factory is not None:
            strategy = strategy_factory(seed)
            if not callable(strategy):
                raise BacktestError("strategy_factory must return a callable strategy")
            stateless = isinstance(strategy, types.FunctionType) and strategy.__closure__ is None
            if not stateless and any(strategy is b for b in built):
                raise BacktestError("strategy_factory returned the same strategy instance twice; it must build a new "
                                    "one")
            built.append(strategy)
            name = _strategy_digest(strategy_factory, strategy, seed)
            if baseline is None:
                baseline = name
            elif name != baseline:
                raise BacktestError("strategy is not reproducible: different definition or initial state")
        result = run_backtest(data, strategy, replace(cfg, cost_multiplier=m), quality=quality, _strategy_id=name,
                              **kwargs)
        return replace(result, _batch=batch)

    results = {m: simulate(m) for m in multipliers}
    if strategy_factory is not None:
        for m in reversed(multipliers):
            if not same_result(simulate(m), results[m]):
                raise BacktestError("strategy is not reproducible: repeated scenario changed")
        if not any((cfg.commission_min, cfg.commission_per_share, cfg.commission_bps,
                    cfg.half_spread_bps, cfg.slippage_bps)):
            if any(not same_result(results[multipliers[0]], r) for r in results.values()):
                raise BacktestError("strategy is not reproducible: zero-cost paths differ")
    return results
