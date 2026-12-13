"""Market data sources, cache, provenance and fingerprints (task 2, A7).

- `PriceSource`: provider-independent interface. Every source returns a `SourceData`: canonical bars, corporate
  actions, optional universe membership and a `Provenance` record.
- `CsvSource`: strict ingestion of user-supplied daily files. Malformed input raises; values are never coerced.
- `SyntheticSource`: seeded geometric Brownian motion with splits, dividends, listings and delistings, plus
  optional injected data defects for testing the quality and backtest engines against known outcomes.
- `DataCache`: local store (Parquet when pyarrow is importable, else CSV) verified by hashes on every load.

Reproducibility has two levels:
- `content_fingerprint`: a *logical* hash of the canonical data (exact float64 bits, nanosecond timestamps,
  UTF-8 strings). It does not depend on file formats or library versions. Equal fingerprints mean the data are
  bit-for-bit the same values.
- File `sha256`: *byte* identity of stored files. Guaranteed only within one pinned environment (Parquet files
  embed the writer version). Across environments compare `content_fingerprint`, or `compare_logical` with a
  tolerance when floating-point maths may differ in the last bits.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
from abc import ABC, abstractmethod
from functools import lru_cache
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import TradingCalendar, to_session_date
from .model import (ACTION_COLUMNS, BAR_COLUMNS, MEMBERSHIP_COLUMNS, PRICE_FIELDS, SchemaError,
                    availability_at_close, validate_actions, validate_bars, validate_membership)

FORMAT_VERSION = 2


# =========================================================================== provenance and fingerprints

def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment() -> dict:
    try:
        import pyarrow
        arrow = pyarrow.__version__
    except ImportError:
        arrow = None
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "pyarrow": arrow, "platform": f"{platform.system()}-{platform.machine()}"}


def _column_digest(s: pd.Series) -> tuple[str, bytes]:
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        vals = s.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]").to_numpy()
        return "instant_utc_ns", vals.view("int64").astype("<i8").tobytes()
    if pd.api.types.is_datetime64_dtype(s.dtype):
        return "date_ns", s.astype("datetime64[ns]").to_numpy().view("int64").astype("<i8").tobytes()
    if pd.api.types.is_float_dtype(s.dtype):
        vals = s.to_numpy(dtype="float64", copy=True) + 0.0  # -0.0 -> 0.0
        vals[np.isnan(vals)] = np.nan                     # one canonical NaN bit pattern
        return "float64", vals.astype("<f8").tobytes()
    out = bytearray()
    for v in s.tolist():
        if not isinstance(v, str):
            raise TypeError(f"cannot fingerprint value {v!r} in column {s.name}")
        b = v.encode("utf-8")
        out += len(b).to_bytes(8, "little") + b
    return "utf8", bytes(out)


def frame_fingerprint(df: pd.DataFrame | None) -> str | None:
    if df is None:
        return None
    h = hashlib.sha256()
    h.update(canonical_json({"columns": list(map(str, df.columns)), "rows": len(df)}).encode())
    for col in df.columns:
        tag, raw = _column_digest(df[col])
        h.update(tag.encode() + b"\0" + len(raw).to_bytes(8, "little") + raw)
    return h.hexdigest()


def content_fingerprint(bars, actions, membership) -> str:
    return sha256_bytes(canonical_json({"bars": frame_fingerprint(bars), "actions": frame_fingerprint(actions),
                                        "membership": frame_fingerprint(membership)}).encode())


@dataclass(frozen=True)
class Provenance:
    source: str
    descriptor: dict           # everything that determines the data: inputs (with sha256) and parameters
    content_fingerprint: str
    environment: dict          # where the data were produced; not part of the fingerprint
    format_version: int = FORMAT_VERSION

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "Provenance":
        return cls(**d)


@dataclass(frozen=True)
class SourceData:
    bars: pd.DataFrame
    actions: pd.DataFrame
    membership: pd.DataFrame | None
    provenance: Provenance
    truth: dict | None = None  # synthetic only: known scenario events and economic returns (TRUTH_COLUMNS)

    @property
    def fingerprint(self) -> str:
        return self.provenance.content_fingerprint

    @property
    def truth_fingerprint(self) -> str | None:
        """Digest of the ground truth, separate from the market-data fingerprint (truth is not an input)."""
        return None if self.truth is None else sha256_bytes(canonical_json(
            {k: frame_fingerprint(v) for k, v in self.truth.items()}).encode())


TRUTH_COLUMNS = {"events": ("kind", "symbol", "date", "detail"), "log_returns": ("symbol", "date", "log_return")}


def make_source_data(source: str, descriptor: dict, bars, actions, membership, truth=None) -> SourceData:
    bars = validate_bars(bars)
    actions = validate_actions(actions)
    membership = validate_membership(membership)
    canonical_json(descriptor)  # must be serialisable
    if truth is not None and {k: tuple(v.columns) for k, v in truth.items()} != TRUTH_COLUMNS:
        raise SchemaError(f"truth must hold exactly the tables {TRUTH_COLUMNS}")
    if truth is not None:  # fixed types, also for empty tables, so the fingerprint survives storage
        kinds = {"date": "datetime64[ns]", "log_return": "float64"}
        truth = {k: v.astype({c: kinds.get(c, str) for c in v.columns}) for k, v in truth.items()}
    prov = Provenance(source, descriptor, content_fingerprint(bars, actions, membership), environment())
    return SourceData(bars, actions, membership, prov, truth)


def compare_logical(a: SourceData, b: SourceData, rtol: float = 0.0, atol: float = 0.0) -> list[str]:
    """Differences between two datasets ([] means logically equal within the float tolerance).

    Structure, strings, dates and instants must match exactly. NaN positions must match.
    """
    diffs: list[str] = []
    for name in ("bars", "actions", "membership"):
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            if (x is None) != (y is None):
                diffs.append(f"{name}: present in only one dataset")
            continue
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            diffs.append(f"{name}: shape or columns differ")
            continue
        for col in x.columns:
            tx, rx = _column_digest(x[col])
            ty, ry = _column_digest(y[col])
            if tx != ty:
                diffs.append(f"{name}.{col}: type {tx} vs {ty}")
            elif tx != "float64":
                if rx != ry:
                    diffs.append(f"{name}.{col}: values differ")
            else:
                u, v = x[col].to_numpy(float), y[col].to_numpy(float)
                if not np.array_equal(np.isnan(u), np.isnan(v)):
                    diffs.append(f"{name}.{col}: NaN positions differ")
                elif not np.allclose(u, v, rtol=rtol, atol=atol, equal_nan=True):
                    worst = np.nanmax(np.abs(u - v) / np.maximum(np.abs(v), 1e-300))
                    diffs.append(f"{name}.{col}: max relative difference {worst:.3e}")
    return diffs


def calendar_descriptor(cal: TradingCalendar) -> dict:
    return {"tz": cal.tz, "open_time": cal.open_time.isoformat(), "close_time": cal.close_time.isoformat(),
            "holidays": sorted(h.strftime("%Y-%m-%d") for h in cal.holidays), "weekmask": cal.weekmask}


# =========================================================================== interface

class PriceSource(ABC):
    """Provider-independent source of daily market data.

    Implementations return raw validated frames. They must not repair, fill or drop observations: data defects
    are left for `qr.data.quality`. Only structural errors (unparseable or ambiguous input) raise.
    """

    name: str = "abstract"

    @abstractmethod
    def descriptor(self) -> dict:
        """JSON-serialisable identity of the data request: parameters and input hashes."""

    @abstractmethod
    def _read(self) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict | None]:
        """Return (descriptor of what was actually read, bars, actions, membership, truth)."""

    def cache_key(self) -> str:
        return cache_key(self.name, self.descriptor())

    def load(self) -> SourceData:
        desc, bars, actions, membership, truth = self._read()
        return make_source_data(self.name, desc, bars, actions, membership, truth)


def cache_key(source: str, descriptor: dict) -> str:
    return sha256_bytes(canonical_json({"source": source, "descriptor": descriptor,
                                        "format_version": FORMAT_VERSION}).encode())


# =========================================================================== strict CSV parsing

MISSING_TOKENS = frozenset({"", "NA", "NaN", "nan"})
# Used with fullmatch: `$` would accept a trailing newline, and `\d` would accept non-ASCII digits.
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INF = {"inf": np.inf, "+inf": np.inf, "-inf": -np.inf}
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_INSTANT_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?"
                         r"(?:Z|[+-][0-9]{2}:[0-9]{2})")


def _read_csv_bytes(raw: bytes, what: str, required, optional=()) -> dict[str, list[str]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SchemaError(f"{what}: not UTF-8 ({exc})") from None
    rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    if not rows:
        raise SchemaError(f"{what}: empty file")
    header = rows[0]
    if len(set(header)) != len(header):
        raise SchemaError(f"{what}: duplicate column names {header}")
    missing = [c for c in required if c not in header]
    unknown = [c for c in header if c not in required and c not in optional]
    if missing or unknown:
        raise SchemaError(f"{what}: missing columns {missing}, unexpected columns {unknown}")
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != len(header):
            raise SchemaError(f"{what} line {i}: {len(r)} fields, expected {len(header)}")
    return {c: [r[j] for r in rows[1:]] for j, c in enumerate(header)}


def _parse_floats(tokens, what, col) -> np.ndarray:
    out = np.empty(len(tokens), dtype="float64")
    for i, t in enumerate(tokens):
        if t in MISSING_TOKENS:
            out[i] = np.nan
        elif _FLOAT_RE.fullmatch(t):
            out[i] = float(t)
        elif t.lower() in _INF:
            out[i] = _INF[t.lower()]
        else:
            raise SchemaError(f"{what} line {i + 2}: {col}={t!r} is not a number")
    return out


def _parse_dates(tokens, what, col, allow_missing=False) -> pd.Series:
    vals = []
    for i, t in enumerate(tokens):
        if t == "" and allow_missing:
            vals.append(None)
        elif _DATE_RE.fullmatch(t):
            vals.append(t)
        else:
            raise SchemaError(f"{what} line {i + 2}: {col}={t!r} is not a YYYY-MM-DD date")
    try:
        return pd.Series(pd.to_datetime(vals, format="%Y-%m-%d", errors="raise")).astype("datetime64[ns]")
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"{what}: invalid {col}: {exc}") from None


def _parse_instants(tokens, what, col) -> pd.Series:
    vals = []
    for i, t in enumerate(tokens):
        if not _INSTANT_RE.fullmatch(t):
            raise SchemaError(f"{what} line {i + 2}: {col}={t!r} must be ISO 8601 with an explicit UTC offset")
        try:
            vals.append(pd.Timestamp(t).tz_convert("UTC"))
        except ValueError as exc:
            raise SchemaError(f"{what} line {i + 2}: invalid {col} {t!r}: {exc}") from None
    return pd.Series(vals, dtype="datetime64[ns, UTC]")


def _parse_symbols(tokens, what) -> list[str]:
    for i, t in enumerate(tokens):
        if t == "" or t != t.strip():
            raise SchemaError(f"{what} line {i + 2}: symbol {t!r} is empty or has surrounding whitespace")
    return list(tokens)


# =========================================================================== CSV source

class CsvSource(PriceSource):
    """User-supplied daily files (UTF-8, comma-separated, header row, ISO dates).

    bars:      symbol,date,open,high,low,close,volume[,available_at]
               Without `available_at`, `publication_lag` must be declared (bars become available at the session
               close plus that lag). Giving both is ambiguous and rejected.
    splits:    symbol,ex_date,ratio[,announced_at]          ratio = new shares per old share
    dividends: symbol,ex_date,amount[,announced_at]         cash per share in the ex-date share basis
    membership: symbol,start_date,end_date                  empty end_date = still a member

    Corporate-action announcement times come from `announced_at` (action_known_at="column"), or, by explicit
    choice, are taken as the ex-date session open (action_known_at="ex_date_open").
    Missing numeric values may be written as an empty field, NA, NaN or nan; they are kept as NaN for the
    quality report. Any other non-numeric token raises.
    """

    name = "csv"

    def __init__(self, bars, splits=None, dividends=None, membership=None, *,
                 calendar: TradingCalendar | None = None, publication_lag=None, action_known_at: str = "column"):
        if action_known_at not in ("column", "ex_date_open"):
            raise ValueError("action_known_at must be 'column' or 'ex_date_open'")
        self.paths = {"bars": Path(bars), "splits": splits and Path(splits), "dividends": dividends and Path(dividends),
                      "membership": membership and Path(membership)}
        self.calendar = calendar or TradingCalendar()
        self.publication_lag = None if publication_lag is None else pd.Timedelta(publication_lag)
        if self.publication_lag is not None and self.publication_lag < pd.Timedelta(0):
            raise ValueError("publication_lag cannot be negative")
        self.action_known_at = action_known_at

    def _params(self) -> dict:
        return {"calendar": calendar_descriptor(self.calendar), "action_known_at": self.action_known_at,
                "publication_lag": None if self.publication_lag is None else self.publication_lag.isoformat()}

    def descriptor(self) -> dict:
        files = {role: {"name": p.name, "sha256": file_sha256(p)} for role, p in self.paths.items() if p}
        return {"files": files, **self._params()}

    def _read(self):
        raw = {role: p.read_bytes() for role, p in self.paths.items() if p}  # read once: hash what is parsed
        desc = {"files": {r: {"name": self.paths[r].name, "sha256": sha256_bytes(b)} for r, b in raw.items()},
                **self._params()}
        bars = self._bars(raw["bars"])
        parts = []
        if "splits" in raw:
            parts.append(self._actions(raw["splits"], "splits", "ratio", "split"))
        if "dividends" in raw:
            parts.append(self._actions(raw["dividends"], "dividends", "amount", "dividend"))
        actions = (pd.concat(parts, ignore_index=True) if parts
                   else pd.DataFrame({c: [] for c in ACTION_COLUMNS}))
        membership = self._membership(raw["membership"]) if "membership" in raw else None
        return desc, bars, actions, membership, None

    def _bars(self, raw: bytes) -> pd.DataFrame:
        req = ("symbol", "date", *PRICE_FIELDS, "volume")
        cols = _read_csv_bytes(raw, "bars", req, optional=("available_at",))
        dates = _parse_dates(cols["date"], "bars", "date")
        if "available_at" in cols:
            if self.publication_lag is not None:
                raise SchemaError("bars has an available_at column; do not also declare publication_lag")
            avail = _parse_instants(cols["available_at"], "bars", "available_at")
        else:
            if self.publication_lag is None:
                raise SchemaError("bars has no available_at column; declare publication_lag explicitly")
            avail = pd.Series(availability_at_close(dates, self.calendar, self.publication_lag))
        df = pd.DataFrame({"symbol": pd.Series(_parse_symbols(cols["symbol"], "bars"), dtype=object), "date": dates})
        for c in (*PRICE_FIELDS, "volume"):
            df[c] = _parse_floats(cols[c], "bars", c)
        df["available_at"] = avail.reset_index(drop=True)
        return df.loc[:, list(BAR_COLUMNS)]

    def _actions(self, raw: bytes, what: str, value_col: str, kind: str) -> pd.DataFrame:
        optional = ("announced_at",)
        cols = _read_csv_bytes(raw, what, ("symbol", "ex_date", value_col), optional=optional)
        ex = _parse_dates(cols["ex_date"], what, "ex_date")
        if self.action_known_at == "column":
            if "announced_at" not in cols:
                raise SchemaError(f"{what} has no announced_at column; add it or choose action_known_at='ex_date_open'")
            known = _parse_instants(cols["announced_at"], what, "announced_at")
        else:
            if "announced_at" in cols:
                raise SchemaError(f"{what} has announced_at but action_known_at='ex_date_open'; choose one")
            known = pd.Series(self.calendar.session_opens(ex))
        return pd.DataFrame({"symbol": pd.Series(_parse_symbols(cols["symbol"], what), dtype=object),
                             "ex_date": ex, "kind": kind, "value": _parse_floats(cols[value_col], what, value_col),
                             "available_at": known.reset_index(drop=True)})

    def _membership(self, raw: bytes) -> pd.DataFrame:
        cols = _read_csv_bytes(raw, "membership", MEMBERSHIP_COLUMNS)
        return pd.DataFrame({"symbol": pd.Series(_parse_symbols(cols["symbol"], "membership"), dtype=object),
                             "start_date": _parse_dates(cols["start_date"], "membership", "start_date"),
                             "end_date": _parse_dates(cols["end_date"], "membership", "end_date", allow_missing=True)})


# =========================================================================== synthetic source

def _tuples(items, arity: int, what: str) -> tuple:
    out = []
    for it in items:
        it = tuple(it)
        if len(it) != arity:
            raise ValueError(f"{what}: each entry needs {arity} values, got {it}")
        out.append(it)
    return tuple(out)


@dataclass(frozen=True)
class SyntheticConfig:
    """Seeded scenario. Prices follow geometric Brownian motion in economic (total-return) terms.

    Per session t with log return r_t ~ N((mu - sigma^2/2)/252, sigma^2/252), split into overnight and intraday
    parts, and dividend yield q_t on ex-dates:
        economic close  E_t = E_{t-1} (exp(r_t) - q_t),   E_open_t = E_{t-1} (exp(r_overnight_t) - q_t)
        dividend        D_t = q_t E_{t-1} / C_t            (cash per share in the ex-date share basis)
        raw price       P_t = E_t / C_t,                   C_t = product of split ratios with ex_date <= t
    so (P_t + D_t) * ratio_t / P_{t-1} = exp(r_t) exactly: the holding-period return including dividends is
    known. `truth["log_returns"]` holds r_t.

    Defect scenarios (applied after the clean data, recorded in `truth["events"]`):
        missing (symbol, date)                    bar removed
        overrides (symbol, date, field, value)    one value replaced, e.g. NaN or -1.0
        duplicates (symbol, date)                 exact copy of the bar appended
        stale (symbol, first_date, n_sessions)    open/high/low/close frozen at the prior close, volume 0
        jumps (symbol, date, factor)              all prices from date on scaled with no corporate action
        availability_shifts (symbol, date, delta) available_at shifted (negative = available before close)
    """
    seed: int
    symbols: tuple = ("SYN0", "SYN1", "SYN2")
    start: str = "2020-01-02"
    end: str = "2021-12-31"
    s0: float = 100.0
    mu: float = 0.05
    sigma: float = 0.20
    overnight_var_share: float = 0.2
    range_scale: float = 0.5
    volume_median: float = 1_000_000.0
    volume_sigma: float = 0.3
    publication_lag: str = "0min"
    announce_sessions_before: int = 5
    calendar: TradingCalendar = TradingCalendar()
    splits: tuple = ()                 # (symbol, ex_date, ratio)
    dividends: tuple = ()              # (symbol, ex_date, yield)
    announcements: tuple = ()          # (symbol, ex_date, kind, announced_at ISO 8601) overrides
    listings: tuple = ()               # (symbol, first_date)
    delistings: tuple = ()             # (symbol, last_date)
    missing: tuple = ()
    overrides: tuple = ()
    duplicates: tuple = ()
    stale: tuple = ()
    jumps: tuple = ()
    availability_shifts: tuple = ()

    _ARITY = {"splits": 3, "dividends": 3, "announcements": 4, "listings": 2, "delistings": 2, "missing": 2,
              "overrides": 4, "duplicates": 2, "stale": 3, "jumps": 3, "availability_shifts": 3}

    def __post_init__(self):
        object.__setattr__(self, "symbols", tuple(self.symbols))
        for name, arity in self._ARITY.items():
            object.__setattr__(self, name, _tuples(getattr(self, name), arity, name))
        if not self.symbols or len(set(self.symbols)) != len(self.symbols) or \
                any(not isinstance(s, str) or not s or s != s.strip() for s in self.symbols):
            raise ValueError("symbols must be unique non-empty strings")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not (self.s0 > 0 and self.sigma >= 0 and 0 <= self.overnight_var_share <= 1 and self.range_scale >= 0
                and self.volume_median > 0 and self.volume_sigma >= 0 and self.announce_sessions_before >= 0):
            raise ValueError("invalid numeric parameter")
        if pd.Timedelta(self.publication_lag) < pd.Timedelta(0):
            raise ValueError("publication_lag cannot be negative")
        for name in self._ARITY:
            for item in getattr(self, name):
                if item[0] not in self.symbols:
                    raise ValueError(f"{name}: unknown symbol {item[0]!r}")
        for name in ("splits", "dividends"):
            keys = [(s, to_session_date(d)) for s, d, _ in getattr(self, name)]
            if len(set(keys)) != len(keys):
                raise ValueError(f"{name}: duplicate (symbol, ex_date)")
            if any(not (v > 0) for _, _, v in getattr(self, name)):
                raise ValueError(f"{name}: values must be positive")

    def to_dict(self) -> dict:
        d = {}
        for f in fields(self):
            v = getattr(self, f.name)
            d[f.name] = calendar_descriptor(v) if f.name == "calendar" else _jsonable(v)
        return d


def _jsonable(v):
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return repr(v)  # canonical JSON has no NaN/inf
    if isinstance(v, (str, int, float)) or v is None:
        return v
    return str(v)


def _symbol_seed(symbol: str) -> int:
    return int.from_bytes(hashlib.sha256(symbol.encode("utf-8")).digest()[:8], "little")


@lru_cache(maxsize=1)
def generator_identity() -> dict:
    """Identity of the numerical stack that generates synthetic data.

    Exact floats depend on numpy's `exp` implementation, which varies with the version, platform and CPU. The probe
    digest identifies that behaviour directly, so data generated by different stacks never share a cache key.
    """
    z = np.random.Generator(np.random.PCG64(np.random.SeedSequence(0))).standard_normal(4096)
    probe = np.concatenate([z, np.exp(z * 0.02), np.cumprod(np.exp(z * 0.02)), np.sqrt(np.abs(z))])
    return {"algorithm": 1, "numpy": np.__version__, "numeric_probe": sha256_bytes(probe.astype("<f8").tobytes())}


class SyntheticSource(PriceSource):
    """Deterministic synthetic market. Each symbol has its own random stream keyed by (seed, symbol), so adding
    or removing a symbol, or changing scenario events, does not change any other symbol's draws.

    Determinism: numpy's PCG64 bit stream is stable; `standard_normal` and `exp` are deterministic within one
    environment. Across numpy versions or platforms float results may differ in the last bits. The descriptor, and so
    the cache key, therefore includes `generator_identity()`: one key always means one exact content. Use
    `compare_logical(..., rtol=...)` across stacks, and one archived dataset for all strategy comparisons.
    """

    name = "synthetic"

    def __init__(self, config: SyntheticConfig):
        self.config = config

    def descriptor(self) -> dict:
        return {"config": self.config.to_dict(), "generator": generator_identity()}

    def _read(self):
        cfg = self.config
        cal = cfg.calendar
        sessions = cal.sessions(cfg.start, cfg.end)
        if len(sessions) < 2:
            raise ValueError("the synthetic range needs at least two sessions")
        pos = {d: i for i, d in enumerate(sessions)}

        def at(date, what) -> int:
            d = to_session_date(date)
            if d not in pos:
                raise ValueError(f"{what}: {d.date()} is not a session in the synthetic range")
            return pos[d]

        events, bars_parts, act_rows, mem_rows, ret_parts = [], [], [], [], []
        announced = {(s, to_session_date(d), k): pd.Timestamp(t).tz_convert("UTC")
                     for s, d, k, t in cfg.announcements}
        for sym in cfg.symbols:
            listed = [at(d, "listings") for s, d in cfg.listings if s == sym]
            delisted = [at(d, "delistings") for s, d in cfg.delistings if s == sym]
            first, last = max(listed, default=0), min(delisted, default=len(sessions) - 1)
            if last <= first:
                raise ValueError(f"{sym}: listing window is empty")
            n = len(sessions)
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg.seed, _symbol_seed(sym)])))
            z = rng.standard_normal((n, 5))
            var = cfg.sigma ** 2 / 252.0
            drift = (cfg.mu - 0.5 * cfg.sigma ** 2) / 252.0
            a = cfg.overnight_var_share
            r_on = drift * a + np.sqrt(var * a) * z[:, 0]
            r = r_on + drift * (1 - a) + np.sqrt(var * (1 - a)) * z[:, 1]
            q = np.zeros(n)
            ratio = np.ones(n)
            for s, d, v in cfg.dividends:
                if s == sym:
                    q[at(d, "dividends")] = v
            for s, d, v in cfg.splits:
                if s == sym:
                    ratio[at(d, "splits")] = v
            for kind, arr in (("dividend", q != 0), ("split", ratio != 1)):
                idx = np.flatnonzero(arr)
                if ((idx <= first) | (idx > last)).any():
                    raise ValueError(f"{sym}: {kind} ex_date must fall after the first listed session and by the last")
            if (np.exp(r_on) <= q).any():
                raise ValueError(f"{sym}: dividend yield exceeds the simulated overnight gross return")
            e_close = cfg.s0 * np.cumprod(np.exp(r) - q)
            e_prev = np.concatenate([[cfg.s0], e_close[:-1]])
            e_open = e_prev * (np.exp(r_on) - q)
            ext = cfg.range_scale * np.sqrt(var)
            e_high = np.maximum(e_open, e_close) * np.exp(ext * np.abs(z[:, 2]))
            e_low = np.minimum(e_open, e_close) * np.exp(-ext * np.abs(z[:, 3]))
            c = np.cumprod(ratio)
            volume = np.round(cfg.volume_median * np.exp(cfg.volume_sigma * z[:, 4]) * c)
            w = slice(first, last + 1)
            dates = sessions[w]
            df = pd.DataFrame({"symbol": pd.Series([sym] * len(dates), dtype=object), "date": dates,
                               "open": (e_open / c)[w], "high": (e_high / c)[w], "low": (e_low / c)[w],
                               "close": (e_close / c)[w], "volume": volume[w]})
            df["available_at"] = availability_at_close(dates, cal, pd.Timedelta(cfg.publication_lag))
            lr = r[w].copy()
            lr[0] = np.nan  # no prior listed close
            ret_parts.append(pd.DataFrame({"symbol": sym, "date": dates, "log_return": lr}))
            mem_rows.append((sym, sessions[first], sessions[last] if delisted else pd.NaT))
            # a requested event is recorded even when it falls on the boundary of the sample
            if listed:
                events.append(("listing", sym, sessions[first], ""))
            if delisted:
                events.append(("delisting", sym, sessions[last], ""))
            for kind, idx_arr in (("dividend", np.flatnonzero(q)), ("split", np.flatnonzero(ratio != 1))):
                for i in idx_arr:
                    ex = sessions[i]
                    value = float(q[i] * e_prev[i] / c[i]) if kind == "dividend" else float(ratio[i])
                    ann = announced.get((sym, ex, kind))
                    if ann is None:
                        d = ex
                        for _ in range(cfg.announce_sessions_before):
                            d = cal.previous_session(d)
                        ann = cal.session_close(d) if cfg.announce_sessions_before else cal.session_open(ex)
                    act_rows.append((sym, ex, kind, value, ann))
                    events.append((kind, sym, ex, repr(value)))
            bars_parts.append(self._inject(df, sym, events))
        bars = pd.concat(bars_parts, ignore_index=True)
        actions = pd.DataFrame(act_rows, columns=list(ACTION_COLUMNS)) if act_rows else \
            pd.DataFrame({c: [] for c in ACTION_COLUMNS})
        if act_rows:
            actions["available_at"] = pd.to_datetime(actions["available_at"], utc=True)
        membership = pd.DataFrame(mem_rows, columns=list(MEMBERSHIP_COLUMNS))
        truth = {"events": pd.DataFrame(events, columns=["kind", "symbol", "date", "detail"])
                 .sort_values(["symbol", "date", "kind"], kind="mergesort").reset_index(drop=True),
                 "log_returns": pd.concat(ret_parts, ignore_index=True)}
        return self.descriptor(), bars, actions, membership, truth

    def _inject(self, df: pd.DataFrame, sym: str, events: list) -> pd.DataFrame:
        cfg = self.config
        row = {d: i for i, d in enumerate(df["date"])}

        def loc(date, what) -> int:
            d = to_session_date(date)
            if d not in row:
                raise ValueError(f"{what}: {sym} has no bar on {d.date()}")
            return row[d]

        px = list(PRICE_FIELDS)
        targets = set()
        for s, first, n in cfg.stale:
            if s == sym:
                i = loc(first, "stale")
                if i == 0 or int(n) < 1 or i + int(n) > len(df):
                    raise ValueError("stale: needs a prior bar and n_sessions within the listed range")
                df.iloc[i:i + int(n), [df.columns.get_loc(c) for c in px]] = df["close"].iloc[i - 1]
                df.iloc[i:i + int(n), df.columns.get_loc("volume")] = 0.0
                events.append(("stale", sym, df["date"].iloc[i], str(int(n))))
        for s, d, factor in cfg.jumps:
            if s == sym:
                i = loc(d, "jumps")
                df.iloc[i:, [df.columns.get_loc(c) for c in px]] *= float(factor)
                events.append(("jump", sym, df["date"].iloc[i], repr(float(factor))))
        for s, d, col, value in cfg.overrides:
            if s == sym:
                if col not in (*PRICE_FIELDS, "volume"):
                    raise ValueError(f"overrides: field must be a price or volume, got {col!r}")
                i = loc(d, "overrides")
                df.iloc[i, df.columns.get_loc(col)] = float(value)
                targets.add(i)
                events.append(("override", sym, df["date"].iloc[i], f"{col}={float(value)!r}"))
        for s, d, delta in cfg.availability_shifts:
            if s == sym:
                i = loc(d, "availability_shifts")
                df.iloc[i, df.columns.get_loc("available_at")] += pd.Timedelta(delta)
                targets.add(i)
                events.append(("availability_shift", sym, df["date"].iloc[i], pd.Timedelta(delta).isoformat()))
        drop = []
        for s, d in cfg.missing:
            if s == sym:
                i = loc(d, "missing")
                drop.append(i)
                events.append(("missing", sym, df["date"].iloc[i], ""))
        dups = []
        for s, d in cfg.duplicates:
            if s == sym:
                i = loc(d, "duplicates")
                dups.append(i)
                events.append(("duplicate", sym, df["date"].iloc[i], ""))
        if set(drop) & (targets | set(dups)):
            raise ValueError(f"{sym}: a removed bar cannot also be modified or duplicated")
        out = pd.concat([df, df.iloc[dups]], ignore_index=True) if dups else df
        return out.drop(index=drop).reset_index(drop=True) if drop else out


# =========================================================================== cache

class CacheIntegrityError(Exception):
    pass


def _pyarrow():
    try:
        import pyarrow
        import pyarrow.parquet
        return pyarrow
    except ImportError:
        return None


class DataCache:
    """Local store of `SourceData`, one directory per cache key.

    Each entry holds the frames (including synthetic ground truth) and `manifest.json` (file sha256, content and
    truth fingerprints, provenance). Loading accepts only regular files inside the entry, never links. It verifies the
    hash of the same bytes it parses and recomputes the fingerprints; any mismatch raises CacheIntegrityError.
    The manifest lies beside the data, so this detects corruption and accidental modification. It does not prove
    origin: someone who can rewrite both can forge an entry. Compare with a separately kept fingerprint for that.
    Entries are written to a temporary directory and renamed into place, so a crash never leaves a partial entry.
    """

    TABLES = {"bars": BAR_COLUMNS, "actions": ACTION_COLUMNS, "membership": MEMBERSHIP_COLUMNS,
              **{f"truth_{k}": v for k, v in TRUTH_COLUMNS.items()}}

    def __init__(self, root, fmt: str = "auto"):
        if fmt not in ("auto", "parquet", "csv"):
            raise ValueError("fmt must be 'auto', 'parquet' or 'csv'")
        if fmt == "auto":
            fmt = "parquet" if _pyarrow() else "csv"
        if fmt == "parquet" and not _pyarrow():
            raise RuntimeError("pyarrow is not installed")
        self.root, self.fmt = Path(root), fmt

    def entry(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("invalid cache key")
        return self.root / key

    def contains(self, key: str) -> bool:
        return (self.entry(key) / "manifest.json").is_file()

    def save(self, data: SourceData) -> str:
        key = cache_key(data.provenance.source, data.provenance.descriptor)
        final = self.entry(key)
        if self.contains(key):
            return key
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".tmp-{key}-{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        files = {}
        for name in self.TABLES:
            df = (data.truth or {}).get(name[6:]) if name.startswith("truth_") else getattr(data, name)
            if df is None:
                continue
            fname = f"{name}.{self.fmt}"
            (_write_parquet if self.fmt == "parquet" else _write_csv)(df, tmp / fname)
            files[name] = {"file": fname, "sha256": file_sha256(tmp / fname)}
        manifest = {"format_version": FORMAT_VERSION, "cache_key": key, "format": self.fmt, "files": files,
                    "content_fingerprint": data.fingerprint, "truth_fingerprint": data.truth_fingerprint,
                    "provenance": data.provenance.to_dict()}
        (tmp / "manifest.json").write_bytes((json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode())
        try:
            os.replace(tmp, final)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            if not self.contains(key):
                raise
        return key

    def _entry_bytes(self, key: str, fname: str) -> bytes:
        """Contents of a regular file that really lies in the entry directory (no symlinks or junctions)."""
        path = self.entry(key) / fname
        if path.is_symlink() or path.resolve() != self.root.resolve() / key / fname or not path.is_file():
            raise CacheIntegrityError(f"cache entry {key[:12]}: {fname} is missing or not a regular file in the entry")
        return path.read_bytes()

    def load(self, key: str) -> SourceData:
        try:
            manifest = json.loads(self._entry_bytes(key, "manifest.json").decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise CacheIntegrityError(f"cache entry {key[:12]}: unreadable manifest ({exc})") from None
        if manifest.get("cache_key") != key or manifest.get("format_version") != FORMAT_VERSION:
            raise CacheIntegrityError(f"cache entry {key[:12]}: manifest does not match the key or format version")
        prov = Provenance.from_dict(manifest["provenance"])
        if cache_key(prov.source, prov.descriptor) != key:
            raise CacheIntegrityError(f"cache entry {key[:12]}: provenance does not match the key")
        frames = {}
        for name, cols in self.TABLES.items():
            info = manifest["files"].get(name)
            if info is None:
                frames[name] = None
                continue
            if manifest.get("format") not in ("parquet", "csv") or info.get("file") != f"{name}.{manifest['format']}":
                raise CacheIntegrityError(f"cache entry {key[:12]}: unexpected file entry for {name}")
            raw = self._entry_bytes(key, info["file"])
            if sha256_bytes(raw) != info["sha256"]:
                raise CacheIntegrityError(f"cache entry {key[:12]}: {info['file']} is missing or modified")
            frames[name] = (_read_parquet if manifest["format"] == "parquet" else _read_csv)(raw, name)
        if frames["actions"] is None:
            raise CacheIntegrityError(f"cache entry {key[:12]}: actions table missing")
        truth = {k: frames[f"truth_{k}"] for k in TRUTH_COLUMNS}
        if any(v is None for v in truth.values()):
            if any(v is not None for v in truth.values()):
                raise CacheIntegrityError(f"cache entry {key[:12]}: incomplete truth tables")
            truth = None
        out = make_source_data(prov.source, prov.descriptor, frames["bars"], frames["actions"], frames["membership"],
                               truth)
        if out.truth_fingerprint != manifest.get("truth_fingerprint"):
            raise CacheIntegrityError(f"cache entry {key[:12]}: truth fingerprint mismatch")
        if out.fingerprint != manifest["content_fingerprint"] or out.fingerprint != prov.content_fingerprint:
            raise CacheIntegrityError(f"cache entry {key[:12]}: content fingerprint mismatch")
        return SourceData(out.bars, out.actions, out.membership, prov, out.truth)

    def get_or_load(self, source: PriceSource) -> SourceData:
        """Return cached data for `source`, loading and storing it first if absent."""
        key = source.cache_key()
        if self.contains(key):
            return self.load(key)
        data = source.load()
        if cache_key(data.provenance.source, data.provenance.descriptor) != key:
            raise CacheIntegrityError("source inputs changed while loading; retry")
        self.save(data)
        return data


def _arrow_column(pa, s: pd.Series):
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        naive_utc = s.dt.tz_convert(None).astype("datetime64[ns]")  # UTC wall time; arrow tags it as UTC
        return pa.Array.from_pandas(naive_utc, type=pa.timestamp("ns")).cast(pa.timestamp("ns", tz="UTC"))
    if pd.api.types.is_datetime64_dtype(s.dtype):
        return pa.Array.from_pandas(s.astype("datetime64[ns]"), type=pa.timestamp("ns"))
    if pd.api.types.is_float_dtype(s.dtype):
        return pa.array(s.to_numpy(dtype="float64"), type=pa.float64())  # NaN stays NaN, never null
    return pa.array(s.tolist(), type=pa.string())


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    pa = _pyarrow()
    table = pa.table({c: _arrow_column(pa, df[c]) for c in df.columns})  # no pandas metadata
    pa.parquet.write_table(table, path, compression="snappy")


def _read_parquet(raw: bytes, name: str) -> pd.DataFrame:
    pa = _pyarrow()
    if pa is None:
        raise RuntimeError("pyarrow is not installed")
    df = pa.parquet.read_table(pa.BufferReader(raw)).to_pandas()
    if list(df.columns) != list(DataCache.TABLES[name]):
        raise CacheIntegrityError(f"{name}: unexpected columns")
    return df


def _fmt_cell(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, pd.Timestamp):
        return "" if pd.isna(v) else (v.isoformat() if v.tzinfo else v.strftime("%Y-%m-%d"))
    if v is None or v is pd.NaT:
        return ""
    f = float(v)
    return "" if np.isnan(f) else repr(f)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(df.columns)
    cols = [df[c].tolist() for c in df.columns]
    for row in zip(*cols):
        w.writerow([_fmt_cell(v) for v in row])
    path.write_bytes(buf.getvalue().encode("utf-8"))


def _read_csv(raw: bytes, name: str) -> pd.DataFrame:
    cols = _read_csv_bytes(raw, name, DataCache.TABLES[name])
    if name == "bars":
        out = {"symbol": _parse_symbols(cols["symbol"], name), "date": _parse_dates(cols["date"], name, "date")}
        for c in (*PRICE_FIELDS, "volume"):
            out[c] = _parse_floats(cols[c], name, c)
        out["available_at"] = _parse_instants(cols["available_at"], name, "available_at")
    elif name == "actions":
        out = {"symbol": _parse_symbols(cols["symbol"], name), "ex_date": _parse_dates(cols["ex_date"], name, "ex_date"),
               "kind": cols["kind"], "value": _parse_floats(cols["value"], name, "value"),
               "available_at": _parse_instants(cols["available_at"], name, "available_at")}
    elif name == "truth_events":
        out = {"kind": cols["kind"], "symbol": _parse_symbols(cols["symbol"], name),
               "date": _parse_dates(cols["date"], name, "date"), "detail": cols["detail"]}
    elif name == "truth_log_returns":
        out = {"symbol": _parse_symbols(cols["symbol"], name), "date": _parse_dates(cols["date"], name, "date"),
               "log_return": _parse_floats(cols["log_return"], name, "log_return")}
    else:
        out = {"symbol": _parse_symbols(cols["symbol"], name),
               "start_date": _parse_dates(cols["start_date"], name, "start_date"),
               "end_date": _parse_dates(cols["end_date"], name, "end_date", allow_missing=True)}
    return pd.DataFrame(out)
