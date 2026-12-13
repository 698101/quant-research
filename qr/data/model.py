"""Point-in-time market data model: daily bars, corporate actions and as-of access (acceptance criteria A1, A3).

Invariants enforced here (violations raise; nothing is silently repaired):
- Every bar has a tz-aware UTC `available_at`, never earlier than its own session close. Otherwise a bar could be
  served before the information existed.
- A point-in-time view never returns a bar whose `available_at` is later than the view's `as_of`. A request that
  reaches past what is knowable raises `LookAheadError` instead of returning a silently truncated answer.
- A view is detached: it holds copies of the knowable rows only, and no reference to the full dataset. It cannot
  even tell that an unpublished bar exists. This prevents accidental look-ahead. It is not a sandbox against
  hostile Python code running in the same process.
- Raw prices (executable) and adjusted prices (for signals) are separate columns. Adjusted prices are computed only
  from actions already announced *and* already effective at `as_of`.

Data defects (NaN or non-positive prices, gaps, jumps, stale series) are reported by `qr.data.quality`, not here.
They are preserved as given.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import TradingCalendar, to_session_date, to_utc_instant

PRICE_FIELDS = ("open", "high", "low", "close")
BAR_COLUMNS = ("symbol", "date", *PRICE_FIELDS, "volume", "available_at")
ACTION_COLUMNS = ("symbol", "ex_date", "kind", "value", "available_at")
ACTION_KINDS = ("dividend", "split")  # application order on the same ex_date: dividend, then split
ADJUSTED_COLUMNS = tuple(f"adj_{f}" for f in PRICE_FIELDS) + ("adj_volume",)


class DataModelError(ValueError):
    """Base class for structural data errors."""


class SchemaError(DataModelError):
    pass


class TimestampError(DataModelError):
    pass


class DuplicateBarError(DataModelError):
    pass


class AdjustmentError(DataModelError):
    pass


class LookAheadError(Exception):
    """A point-in-time request asked for information not yet available at `as_of`."""


# --------------------------------------------------------------------------- schema

def _require_frame(df, columns, what) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise SchemaError(f"{what} must be a pandas DataFrame")
    missing = [c for c in columns if c not in df.columns]
    extra = [c for c in df.columns if c not in columns]
    if missing or extra:
        raise SchemaError(f"{what} columns mismatch: missing={missing} unexpected={extra}")
    return df.loc[:, list(columns)].copy()


def _symbols(s: pd.Series, what) -> pd.Series:
    vals = s.tolist()
    if any(not isinstance(v, str) or v == "" for v in vals):
        raise SchemaError(f"{what}.symbol must be non-empty strings")
    return pd.Series(vals, index=s.index, dtype=object)


def _dates(s: pd.Series, what, col) -> pd.Series:
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        raise SchemaError(f"{what}.{col} must be tz-naive session dates")
    try:
        d = pd.to_datetime(s)
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"{what}.{col} is not parseable as dates: {exc}") from None
    if isinstance(d.dtype, pd.DatetimeTZDtype):
        raise SchemaError(f"{what}.{col} must be tz-naive session dates")
    d = d.astype("datetime64[ns]")
    if d.isna().any():
        raise SchemaError(f"{what}.{col} has missing values")
    if (d != d.dt.normalize()).any():
        raise SchemaError(f"{what}.{col} must be dates at midnight (no time of day)")
    return d


def _instants(s: pd.Series, what, col, allow_missing: bool = False) -> pd.Series:
    if not isinstance(s.dtype, pd.DatetimeTZDtype):
        if len(s) == 0:
            return pd.Series([], index=s.index, dtype="datetime64[ns, UTC]")
        raise SchemaError(f"{what}.{col} must be tz-aware timestamps")
    d = s.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if d.isna().any() and not allow_missing:
        raise SchemaError(f"{what}.{col} has missing values (availability must be known)")
    return d


def _floats(s: pd.Series, what, col) -> pd.Series:
    if s.dtype == bool or not (pd.api.types.is_numeric_dtype(s.dtype) or len(s) == 0):
        raise SchemaError(f"{what}.{col} must be numeric")
    return s.astype("float64")


def validate_bars(bars: pd.DataFrame, *, allow_missing_availability: bool = False) -> pd.DataFrame:
    """Return a canonical copy of daily bars: exact columns, dtypes, sorted by (symbol, date).

    Values are not changed: NaN, non-positive prices and duplicate dates are kept for the quality report.
    `allow_missing_availability=True` is for diagnostics only (qr.data.quality reports such rows);
    MarketData always requires availability.
    """
    df = _require_frame(bars, BAR_COLUMNS, "bars")
    df["symbol"] = _symbols(df["symbol"], "bars")
    df["date"] = _dates(df["date"], "bars", "date")
    for col in (*PRICE_FIELDS, "volume"):
        df[col] = _floats(df[col], "bars", col)
    df["available_at"] = _instants(df["available_at"], "bars", "available_at", allow_missing_availability)
    return df.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)


def validate_actions(actions: pd.DataFrame | None) -> pd.DataFrame:
    """Return a canonical copy of corporate actions.

    kind="split": `value` is the share ratio new/old (2.0 for a 2-for-1 split), effective at the ex_date open.
    kind="dividend": `value` is cash per share in the share basis in force on the ex_date (i.e. after a split with
    the same ex_date).
    """
    if actions is None:
        actions = pd.DataFrame({c: [] for c in ACTION_COLUMNS})
    df = _require_frame(actions, ACTION_COLUMNS, "actions")
    df["symbol"] = _symbols(df["symbol"], "actions")
    df["ex_date"] = _dates(df["ex_date"], "actions", "ex_date")
    kinds = df["kind"].tolist()
    if any(k not in ACTION_KINDS for k in kinds):
        raise SchemaError(f"actions.kind must be one of {ACTION_KINDS}")
    df["kind"] = pd.Series(kinds, index=df.index, dtype=object)
    df["value"] = _floats(df["value"], "actions", "value")
    if not (np.isfinite(df["value"]) & (df["value"] > 0)).all():
        raise SchemaError("actions.value must be finite and positive")
    df["available_at"] = _instants(df["available_at"], "actions", "available_at")
    if df.duplicated(["symbol", "ex_date", "kind"]).any():
        raise SchemaError("duplicate corporate action (symbol, ex_date, kind); combine them explicitly")
    df["_order"] = df["kind"].map({k: i for i, k in enumerate(ACTION_KINDS)})
    df = df.sort_values(["symbol", "ex_date", "_order"], kind="mergesort").drop(columns="_order")
    return df.reset_index(drop=True)


MEMBERSHIP_COLUMNS = ("symbol", "start_date", "end_date")


def validate_membership(membership: pd.DataFrame | None) -> pd.DataFrame | None:
    """Universe membership intervals [start_date, end_date] (inclusive; NaT end = still a member).

    A symbol may have several intervals, but they must not overlap. Sorted by (symbol, start_date).
    """
    if membership is None:
        return None
    df = _require_frame(membership, MEMBERSHIP_COLUMNS, "membership")
    df["symbol"] = _symbols(df["symbol"], "membership")
    df["start_date"] = _dates(df["start_date"], "membership", "start_date")
    end = df["end_date"]
    if isinstance(end.dtype, pd.DatetimeTZDtype):
        raise SchemaError("membership.end_date must be tz-naive session dates")
    end = pd.to_datetime(end).astype("datetime64[ns]")
    if (end.notna() & (end != end.dt.normalize())).any():
        raise SchemaError("membership.end_date must be dates at midnight")
    df["end_date"] = end
    if (end.notna() & (end < df["start_date"])).any():
        raise SchemaError("membership interval ends before it starts")
    df = df.sort_values(["symbol", "start_date"], kind="mergesort").reset_index(drop=True)
    same = df["symbol"].eq(df["symbol"].shift())
    prev_end = df["end_date"].shift()
    overlap = same & (prev_end.isna() | (df["start_date"] <= prev_end))
    if overlap.any():
        raise SchemaError(f"overlapping membership intervals for {df.loc[overlap, 'symbol'].iloc[0]}")
    return df


def availability_at_close(dates, calendar: TradingCalendar, lag: pd.Timedelta = pd.Timedelta(0)) -> pd.DatetimeIndex:
    """`available_at` for bars published `lag` after their session close."""
    if pd.Timedelta(lag) < pd.Timedelta(0):
        raise ValueError("publication lag cannot be negative")
    return calendar.session_closes(dates) + pd.Timedelta(lag)


# --------------------------------------------------------------------------- adjustment

def adjustment_factors(bars: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Backward adjustment factors per bar row (same index as `bars`).

    For an action with ex_date e, every bar dated before e is multiplied by:
      split with ratio r:      price x 1/r,  volume x r
      dividend D:              price x (1 - D / P),  where P is the last raw close before e expressed in the
                               share basis in force on e: close / (product of the ratios of every split with
                               ex_date after that close's date and up to and including e, so a split on a
                               session without a bar is accounted for)
    Factors compound over all given actions. The adjusted series therefore has total-return semantics with the
    dividend reinvested at P - D. Raises AdjustmentError when a dividend factor is undefined (missing or
    non-positive prior close, or D >= P) and earlier bars would need it.
    """
    price = np.ones(len(bars))
    volume = np.ones(len(bars))
    for sym, acts in actions.groupby("symbol", sort=True):
        rows = np.flatnonzero((bars["symbol"] == sym).to_numpy())
        if len(rows) == 0:
            continue
        dates = bars["date"].to_numpy()[rows]
        closes = bars["close"].to_numpy()[rows]
        sp = acts[acts["kind"] == "split"]
        split_dates, split_values = sp["ex_date"].to_numpy(), sp["value"].to_numpy()
        for ex_date, group in acts.groupby("ex_date", sort=True):
            before = dates < np.datetime64(ex_date, "ns")
            if not before.any():
                continue  # nothing earlier to adjust
            ratio = float(group.loc[group["kind"] == "split", "value"].prod()) if (group["kind"] == "split").any() else 1.0
            m_price, m_volume = 1.0 / ratio, ratio
            div = group.loc[group["kind"] == "dividend", "value"]
            if len(div):
                last = np.argmax(dates[before])
                prev = closes[before][last]
                if not np.isfinite(prev) or prev <= 0:
                    raise AdjustmentError(f"{sym}: dividend on {ex_date.date()} needs a valid prior close, got {prev}")
                between = (split_dates > dates[before][last]) & (split_dates <= np.datetime64(ex_date, "ns"))
                prev_basis = prev / float(np.prod(split_values[between]))
                d = float(div.iloc[0])
                if d >= prev_basis:
                    raise AdjustmentError(f"{sym}: dividend {d} on {ex_date.date()} >= prior close {prev_basis}")
                m_price *= 1.0 - d / prev_basis
            price[rows[before]] *= m_price
            volume[rows[before]] *= m_volume
    return pd.DataFrame({"price_factor": price, "volume_factor": volume}, index=bars.index)


def with_adjusted(bars: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    f = adjustment_factors(bars, actions)
    out = bars.copy()
    for col in PRICE_FIELDS:
        out[f"adj_{col}"] = out[col] * f["price_factor"]
    out["adj_volume"] = out["volume"] * f["volume_factor"]
    return out


# --------------------------------------------------------------------------- market data

def _symbol_list(symbols) -> list[str] | None:
    if symbols is None:
        return None
    return [symbols] if isinstance(symbols, str) else list(symbols)


class MarketData:
    """Validated daily bars and corporate actions. Signals must read through `as_of(...)` views only."""

    def __init__(self, bars: pd.DataFrame, actions: pd.DataFrame | None = None,
                 calendar: TradingCalendar | None = None):
        self.calendar = calendar or TradingCalendar()
        bars = validate_bars(bars)
        dup = bars.duplicated(["symbol", "date"], keep=False)
        if dup.any():
            first = bars.loc[dup].iloc[0]
            raise DuplicateBarError(f"{int(dup.sum())} rows share (symbol, date), e.g. {first['symbol']} "
                                    f"{first['date'].date()}; resolve or exclude them before building MarketData")
        early = bars["available_at"].to_numpy() < self.calendar.session_closes(bars["date"]).to_numpy()
        if early.any():
            first = bars.loc[early].iloc[0]
            raise TimestampError(f"{int(early.sum())} bars are available before their session close, e.g. "
                                 f"{first['symbol']} {first['date'].date()} available_at {first['available_at']}")
        self._bars = bars
        self._actions = validate_actions(actions)
        self._action_effective = self.calendar.session_opens(self._actions["ex_date"])

    def _known_actions(self, as_of: pd.Timestamp) -> np.ndarray:
        """Actions announced and effective at `as_of`."""
        return (self._actions["available_at"] <= as_of).to_numpy() & np.asarray(self._action_effective <= as_of)

    @property
    def symbols(self) -> list[str]:
        return sorted(self._bars["symbol"].unique().tolist())

    def full_history(self) -> pd.DataFrame:
        """All bars regardless of availability. NOT point-in-time: for quality checks and fills only."""
        return self._bars.copy()

    def all_actions(self) -> pd.DataFrame:
        """All corporate actions regardless of announcement time. NOT point-in-time."""
        return self._actions.copy()

    def as_of(self, as_of) -> "PointInTimeView":
        return PointInTimeView(self, to_utc_instant(as_of))


class PointInTimeView:
    """Everything knowable at instant `as_of`, and nothing more.

    The view keeps no reference to the `MarketData` it came from. Requests that name an end date raise
    LookAheadError when that date includes a session no visible bar covers yet. That rule uses visible bars and the
    public calendar only, so it does not reveal whether a particular unpublished bar exists.
    """

    def __init__(self, data: MarketData, as_of: pd.Timestamp):
        self.as_of = as_of
        self.calendar = data.calendar
        self.as_of_date = data.calendar.local_date(as_of)
        self._bars = data._bars.loc[(data._bars["available_at"] <= as_of).to_numpy()].reset_index(drop=True)
        self._actions = data._actions.loc[data._known_actions(as_of)].reset_index(drop=True)
        self._last_session = self._bars["date"].max()  # NaT when nothing is visible

    def _check_request(self, symbols, start, end):
        start = None if start is None else to_session_date(start)
        end = None if end is None else to_session_date(end)
        if start is not None and end is not None and end < start:
            raise ValueError("end is before start")
        if end is None:
            return start, end
        if end > self.as_of_date:
            raise LookAheadError(f"requested data through {end.date()} at as_of {self.as_of} "
                                 f"(local date {self.as_of_date.date()})")
        if pd.isna(self._last_session):
            raise LookAheadError(f"no bar is available at {self.as_of}")
        if end > self._last_session:
            uncovered = self.calendar.sessions(self._last_session + pd.Timedelta(days=1), end)
            if len(uncovered):
                raise LookAheadError(f"session {uncovered[0].date()} is not available at {self.as_of}")
        return start, end

    @staticmethod
    def _select(df, symbols, start, end, col="date"):
        keep = pd.Series(True, index=df.index)
        if symbols is not None:
            keep &= df["symbol"].isin(symbols)
        if start is not None:
            keep &= df[col] >= start
        if end is not None:
            keep &= df[col] <= end
        return df.loc[keep].reset_index(drop=True)

    def bars(self, symbols=None, start=None, end=None) -> pd.DataFrame:
        """Raw bars available at `as_of` with date in [start, end]. Raises LookAheadError for unknowable ranges."""
        symbols = _symbol_list(symbols)
        start, end = self._check_request(symbols, start, end)
        return self._select(self._bars, symbols, start, end)

    def adjusted_bars(self, symbols=None, start=None, end=None) -> pd.DataFrame:
        """Raw bars plus adj_* columns, adjusted only for actions announced and effective at `as_of`."""
        symbols = _symbol_list(symbols)
        start, end = self._check_request(symbols, start, end)
        base = self._select(self._bars, symbols, None, None)  # full available history: dividend factors need it
        acts = self._select(self._actions, symbols, None, None, col="ex_date")
        return self._select(with_adjusted(base, acts), None, start, end)

    def actions(self, symbols=None) -> pd.DataFrame:
        """Corporate actions announced and effective at `as_of`."""
        return self._select(self._actions, _symbol_list(symbols), None, None, col="ex_date")
