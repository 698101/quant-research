"""Trading calendar: session dates and the exact UTC instants at which sessions open and close.

Session dates are tz-naive midnight timestamps (the exchange's local calendar date). Instants are tz-aware UTC.
Holidays are supplied explicitly; no holiday rules are built in (milestone 1 limitation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time

import pandas as pd


def to_session_date(value) -> pd.Timestamp:
    """Parse a session date. It must be tz-naive and at midnight; anything else is rejected, not rounded."""
    ts = pd.Timestamp(value)
    if ts is pd.NaT or pd.isna(ts):
        raise ValueError("session date is missing")
    if ts.tzinfo is not None:
        raise ValueError(f"session date must be tz-naive (a calendar date), got {ts}")
    if ts != ts.normalize():
        raise ValueError(f"session date must be at midnight, got {ts}")
    return ts.as_unit("ns")


def to_utc_instant(value) -> pd.Timestamp:
    """Parse an instant. Naive values are rejected because their time zone is ambiguous."""
    ts = pd.Timestamp(value)
    if ts is pd.NaT or pd.isna(ts):
        raise ValueError("instant is missing")
    if ts.tzinfo is None:
        raise ValueError(f"instant must be tz-aware, got naive {ts}")
    return ts.tz_convert("UTC").as_unit("ns")


@dataclass(frozen=True)
class TradingCalendar:
    tz: str = "America/New_York"
    open_time: time = time(9, 30)
    close_time: time = time(16, 0)
    holidays: frozenset = field(default_factory=frozenset)
    weekmask: str = "Mon Tue Wed Thu Fri"

    def __post_init__(self):
        if not self.open_time < self.close_time:
            raise ValueError("open_time must be before close_time")
        object.__setattr__(self, "holidays", frozenset(to_session_date(h) for h in self.holidays))

    def _offset(self) -> pd.offsets.CustomBusinessDay:
        return pd.offsets.CustomBusinessDay(weekmask=self.weekmask, holidays=sorted(self.holidays))

    def sessions(self, start, end) -> pd.DatetimeIndex:
        """All session dates in [start, end], inclusive."""
        start, end = to_session_date(start), to_session_date(end)
        if end < start:
            return pd.DatetimeIndex([], dtype="datetime64[ns]")
        return pd.date_range(start, end, freq=self._offset()).as_unit("ns")

    def is_session(self, date) -> bool:
        date = to_session_date(date)
        return bool(self._offset().is_on_offset(date))

    def next_session(self, date) -> pd.Timestamp:
        """First session strictly after `date`."""
        return (to_session_date(date) + self._offset()).as_unit("ns")

    def previous_session(self, date) -> pd.Timestamp:
        """Last session strictly before `date`."""
        return (to_session_date(date) - self._offset()).as_unit("ns")

    def _instants(self, dates, at: time) -> pd.DatetimeIndex:
        idx = pd.DatetimeIndex(dates)
        if idx.tz is not None:
            raise ValueError("session dates must be tz-naive")
        if len(idx) and (idx != idx.normalize()).any():
            raise ValueError("session dates must be at midnight")
        local = idx + pd.Timedelta(hours=at.hour, minutes=at.minute, seconds=at.second)
        return local.tz_localize(self.tz, ambiguous="raise", nonexistent="raise").tz_convert("UTC").as_unit("ns")

    def session_opens(self, dates) -> pd.DatetimeIndex:
        """UTC open instant of each date (vectorised; computed for any date, session or not)."""
        return self._instants(dates, self.open_time)

    def session_closes(self, dates) -> pd.DatetimeIndex:
        """UTC close instant of each date (vectorised; computed for any date, session or not)."""
        return self._instants(dates, self.close_time)

    def session_open(self, date) -> pd.Timestamp:
        return self.session_opens([to_session_date(date)])[0]

    def session_close(self, date) -> pd.Timestamp:
        return self.session_closes([to_session_date(date)])[0]

    def local_date(self, instant) -> pd.Timestamp:
        """Exchange-local calendar date of a UTC instant."""
        return to_utc_instant(instant).tz_convert(self.tz).normalize().tz_localize(None).as_unit("ns")
