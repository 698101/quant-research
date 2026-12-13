"""Performance metrics (milestone 1A, task 5).

Conventions (also in docs/DESIGN_1A.md, "Performance metrics"):

* Input is a per-period series of SIMPLE returns r_t = V_t / V_{t-1} - 1, t = 1..n, or a value series
  V_0..V_n whose first element V_0 is the initial capital. n is the number of return periods.
* Each period is 1 / periods_per_year years ("periods" time basis). The "calendar" basis instead uses the
  elapsed calendar time between V_0 and V_n, which is needed when observations are irregular.
* Geometric (compounded) quantities: total return, CAGR, drawdowns. Arithmetic quantities: mean return and
  the numerators of Sharpe and Sortino. Annualised arithmetic mean = mean x periods_per_year; annualised
  standard deviation = std x sqrt(periods_per_year) (i.i.d. scaling).
* Annual rates (risk-free, minimum acceptable return) are annual EFFECTIVE rates converted to a per-period
  rate geometrically: (1 + R) ** (1 / periods_per_year) - 1. A pd.Series of per-period rates aligned to
  the returns is used as is.
* A metric that is mathematically undefined (too few observations, zero dispersion, no drawdown, no
  non-zero returns, ...) is NaN, never 0 or +-inf; reports state the reason.
* Drawdowns are measured on the whole value path, starting at the initial capital, so a loss in the first
  period is a drawdown from the initial capital. Max drawdown is a positive fraction of the peak. When the peak
  value is observed several times, the drawdown starts at the LAST observation at the peak.
* Inputs are never repaired: missing or non-finite observations raise MetricsInputError, and so do paths whose
  period returns or compounded equity leave the floating-point range. A derived metric outside that range is NaN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qr.data.calendar import TradingCalendar

__all__ = [
    "MetricsInputError", "MetricsConfig", "MetricsReport",
    "periodic_rate", "annualise_rate", "returns_from_values",
    "total_return", "cagr", "annualised_mean_return", "annualised_volatility", "sharpe_ratio",
    "downside_deviation", "sortino_ratio", "drawdown_series", "max_drawdown", "max_drawdown_duration",
    "drawdown_episodes", "calmar_ratio", "hit_rate", "annualised_turnover",
    "compute_metrics", "backtest_metrics", "cost_sensitivity", "gross_net_report",
]


class MetricsInputError(ValueError):
    """Invalid input: missing or non-finite observations, impossible returns, misaligned rates."""


# =========================================================================== configuration

@dataclass(frozen=True)
class MetricsConfig:
    periods_per_year: float = 252.0      # return periods per year (252 trading sessions for daily bars)
    risk_free: float = 0.0               # annual effective risk-free rate (Sharpe)
    mar: float = 0.0                     # annual effective minimum acceptable return (Sortino)
    ddof: int = 1                        # standard deviation: sample (1) or population (0)
    time_basis: str = "periods"          # "periods": years = n / periods_per_year; "calendar": elapsed days
    days_per_year: float = 365.25        # calendar basis only
    zero_tolerance: float = 1e-12        # per-period dispersion (std, downside deviation) at or below: zero
    recovery_tolerance: float = 1e-12    # equity within this relative distance of its peak is at the peak
    frequency_check: float = 0.25        # note if the observed frequency differs from periods_per_year by more

    def __post_init__(self):
        if not (math.isfinite(self.periods_per_year) and self.periods_per_year > 0):
            raise MetricsInputError("periods_per_year must be finite and positive")
        for name in ("risk_free", "mar"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > -1):
                raise MetricsInputError(f"{name} must be a finite annual rate above -100%")
        if self.ddof not in (0, 1):
            raise MetricsInputError("ddof must be 0 or 1")
        if self.time_basis not in ("periods", "calendar"):
            raise MetricsInputError("time_basis must be 'periods' or 'calendar'")
        for name in ("days_per_year",):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise MetricsInputError(f"{name} must be finite and positive")
        for name in ("zero_tolerance", "recovery_tolerance", "frequency_check"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise MetricsInputError(f"{name} must be finite and non-negative")


# =========================================================================== rate conversion

def periodic_rate(annual_rate: float, periods_per_year: float = 252.0) -> float:
    """Per-period rate equivalent to an annual effective rate: (1 + R) ** (1 / P) - 1."""
    if not (math.isfinite(annual_rate) and annual_rate > -1):
        raise MetricsInputError("annual rate must be finite and above -100%")
    if not (math.isfinite(periods_per_year) and periods_per_year > 0):
        raise MetricsInputError("periods_per_year must be finite and positive")
    return math.expm1(math.log1p(annual_rate) / periods_per_year)


def annualise_rate(rate: float, periods_per_year: float = 252.0) -> float:
    """Annual effective rate equivalent to a per-period rate: (1 + r) ** P - 1."""
    if not (math.isfinite(rate) and rate > -1):
        raise MetricsInputError("rate must be finite and above -100%")
    return math.expm1(math.log1p(rate) * periods_per_year)


# =========================================================================== input handling

def _returns(returns) -> np.ndarray:
    """Validate a simple-return series: finite, >= -1, and nothing after a complete loss."""
    r = np.asarray(returns.to_numpy() if isinstance(returns, (pd.Series, pd.Index)) else returns, dtype="float64")
    if r.ndim != 1:
        raise MetricsInputError("returns must be one-dimensional")
    bad = ~np.isfinite(r)
    if bad.any():
        raise MetricsInputError(f"missing or non-finite returns at positions {np.flatnonzero(bad)[:5].tolist()}; "
                                "metrics never fill or drop observations")
    if (r < -1).any():
        raise MetricsInputError("a simple return below -100% is impossible for an unlevered portfolio")
    ruin = np.flatnonzero(r == -1)
    if ruin.size and ruin[0] < r.size - 1:
        raise MetricsInputError("returns after a complete capital loss are undefined; end the series at the loss")
    return r


def _scale(periods_per_year: float, ddof: int = 1) -> float:
    if not (math.isfinite(periods_per_year) and periods_per_year > 0):
        raise MetricsInputError("periods_per_year must be finite and positive")
    if ddof not in (0, 1):
        raise MetricsInputError("ddof must be 0 or 1")
    return periods_per_year


def _rate(rate, r: np.ndarray, returns, periods_per_year: float, name: str) -> np.ndarray:
    """Per-period rate vector: an annual effective scalar, or a per-period Series aligned to the returns."""
    if isinstance(rate, pd.Series):
        if not isinstance(returns, pd.Series) or not rate.index.equals(returns.index):
            raise MetricsInputError(f"per-period {name} series must have exactly the returns' index")
        v = rate.to_numpy(dtype="float64")
        if not np.isfinite(v).all() or (v <= -1).any():
            raise MetricsInputError(f"per-period {name} must be finite and above -100%")
        return v
    return np.full(r.size, periodic_rate(float(rate), periods_per_year))


def returns_from_values(values: pd.Series, *, allow_recovery=False) -> tuple[pd.Series, int | None]:
    """Simple returns from a value series whose first element is the initial capital.

    Returns (returns, ruin_position). After a complete loss (value 0) the returns are undefined, so the series
    ends at the period of the loss; ruin_position is that period (1-based) or None.
    """
    v = values.to_numpy(dtype="float64") if isinstance(values, pd.Series) else np.asarray(values, dtype="float64")
    if v.ndim != 1 or v.size == 0:
        raise MetricsInputError("values must be a non-empty one-dimensional series")
    if not np.isfinite(v).all():
        raise MetricsInputError(f"missing or non-finite values at positions "
                                f"{np.flatnonzero(~np.isfinite(v))[:5].tolist()}; metrics never fill gaps")
    if (v < 0).any():
        raise MetricsInputError("negative portfolio value: not an unlevered long-only portfolio")
    if v[0] <= 0:
        raise MetricsInputError("initial capital (first value) must be positive")
    idx = values.index if isinstance(values, pd.Series) else pd.RangeIndex(v.size)
    if not (idx.is_unique and idx.is_monotonic_increasing):
        raise MetricsInputError("the value index must be strictly increasing")
    zero = np.flatnonzero(v == 0)
    ruin = None
    if zero.size:
        ruin = int(zero[0])
        if not allow_recovery and (v[ruin:] != 0).any():
            raise MetricsInputError("value recovers from zero: inconsistent portfolio accounting")
    end = v.size if ruin is None else ruin + 1
    with np.errstate(over="ignore"):
        r = v[1:end] / v[:end - 1] - 1.0
    if not np.isfinite(r).all():
        raise MetricsInputError("a period return is outside the floating-point range")
    return pd.Series(r, index=idx[1:end], name="return"), ruin


# =========================================================================== return metrics

def _finite(x: float) -> float:
    """A derived value outside the floating-point range is undefined, never infinite."""
    return float(x) if math.isfinite(x) else math.nan


def total_return(returns) -> float:
    """Compounded total return prod(1 + r_t) - 1. NaN without observations."""
    r = _returns(returns)
    with np.errstate(over="ignore"):
        return _finite(np.prod(1.0 + r) - 1.0) if r.size else math.nan


def _log_growth(r: np.ndarray) -> float:
    """Log of the compounded growth factor; -inf after a complete loss, NaN without observations."""
    if not r.size:
        return math.nan
    return -math.inf if (r == -1).any() else float(np.log1p(r).sum())


def _cagr(log_growth: float, years: float) -> tuple[float, str | None]:
    if math.isnan(log_growth):
        return math.nan, "no return observations"
    if not (years > 0):
        return math.nan, "non-positive elapsed time"
    try:
        return math.expm1(log_growth / years), None
    except OverflowError:
        return math.nan, "annualised growth is too large to represent (sample far too short to annualise)"


def cagr(returns, periods_per_year: float = 252.0, years: float | None = None) -> float:
    """Geometric annual growth rate (1 + total) ** (1 / years) - 1, years = n / periods_per_year by default.

    -1 after a complete loss. NaN without observations.
    """
    r = _returns(returns)
    y = r.size / _scale(periods_per_year) if years is None else years
    return _cagr(_log_growth(r), y)[0]


def annualised_mean_return(returns, periods_per_year: float = 252.0) -> float:
    """ARITHMETIC mean per-period return x periods_per_year. Not a compounded growth rate (see cagr)."""
    r = _returns(returns)
    return _finite(_moments(r)[0] * _scale(periods_per_year)) if r.size else math.nan


def _moments(x: np.ndarray, ddof: int = 0) -> tuple[float, float]:
    """Mean and standard deviation, rescaled when squares could overflow."""
    s = float(np.max(np.abs(x)))
    s = s if s > 1e100 else 1.0
    return float(np.mean(x / s) * s), float(np.std(x / s, ddof=ddof) * s)


def _vol(r: np.ndarray, ppy: float, ddof: int) -> tuple[float, str | None]:
    if r.size <= ddof or r.size < 2:
        return math.nan, f"needs at least 2 observations, has {r.size}"
    return _finite(_moments(r, ddof)[1] * math.sqrt(ppy)), None


def annualised_volatility(returns, periods_per_year: float = 252.0, ddof: int = 1) -> float:
    """std(r_t, ddof) x sqrt(periods_per_year). NaN with fewer than 2 observations. Zero is a valid value."""
    return _vol(_returns(returns), _scale(periods_per_year, ddof), ddof)[0]


def _sharpe(r, rf, ppy, ddof, tol) -> tuple[float, str | None]:
    if r.size < 2:
        return math.nan, f"needs at least 2 observations, has {r.size}"
    mean, sd = _moments(r - rf, ddof)
    if sd <= tol:
        return math.nan, "zero volatility of excess returns"
    return _finite(mean / sd * math.sqrt(ppy)), None


def sharpe_ratio(returns, risk_free=0.0, periods_per_year: float = 252.0, ddof: int = 1,
                 zero_tolerance: float = 1e-12) -> float:
    """Annualised Sharpe ratio: mean(r_t - rf_t) / std(r_t - rf_t, ddof) x sqrt(periods_per_year).

    risk_free: annual effective rate (converted geometrically per period) or an aligned per-period Series.
    NaN with fewer than 2 observations or zero excess-return volatility.
    """
    r = _returns(returns)
    rf = _rate(risk_free, r, returns, _scale(periods_per_year, ddof), "risk_free")
    return _sharpe(r, rf, periods_per_year, ddof, zero_tolerance)[0]


def _downside(r, mar) -> float:
    shortfall = np.minimum(r - mar, 0.0)
    if not r.size:
        return math.nan
    scale = float(np.max(np.abs(shortfall)))
    if not scale:
        return 0.
    return scale * math.sqrt(float(np.mean((shortfall / scale) ** 2)))


def downside_deviation(returns, mar=0.0, periods_per_year: float = 252.0) -> float:
    """Annualised target downside deviation sqrt(mean(min(r_t - mar_t, 0)^2)) x sqrt(periods_per_year).

    The mean is over ALL n observations (returns above the target contribute zero), not only the shortfalls.
    """
    r = _returns(returns)
    m = _rate(mar, r, returns, _scale(periods_per_year), "mar")
    return _downside(r, m) * math.sqrt(periods_per_year) if r.size else math.nan


def _sortino(r, mar, ppy, tol) -> tuple[float, str | None]:
    if r.size < 2:
        return math.nan, f"needs at least 2 observations, has {r.size}"
    dd = _downside(r, mar)
    if dd <= tol:
        return math.nan, "zero downside deviation (no return below the minimum acceptable return)"
    return _finite(_moments(r - mar)[0] / dd * math.sqrt(ppy)), None


def sortino_ratio(returns, mar=0.0, periods_per_year: float = 252.0, zero_tolerance: float = 1e-12) -> float:
    """Annualised Sortino ratio: mean(r_t - mar_t) / downside_deviation x sqrt(periods_per_year).

    The same per-period target (minimum acceptable return) is used in numerator and denominator.
    NaN with fewer than 2 observations or zero downside deviation.
    """
    r = _returns(returns)
    m = _rate(mar, r, returns, _scale(periods_per_year), "mar")
    return _sortino(r, m, periods_per_year, zero_tolerance)[0]


# =========================================================================== drawdowns

def _equity(r: np.ndarray) -> np.ndarray:
    """E_0 = 1 (initial capital), E_t = prod_{s<=t} (1 + r_s)."""
    with np.errstate(over="ignore", under="ignore"):
        e = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    if not np.isfinite(e).all() or (e[1:][np.cumsum(r == -1) == 0] == 0).any():
        raise MetricsInputError("compounded equity leaves the floating-point range")
    return e


def drawdown_series(returns) -> pd.Series:
    """dd_t = E_t / max(E_0..E_t) - 1 <= 0 for t = 1..n, with the peak including the initial capital E_0."""
    r = _returns(returns)
    e = _equity(r)
    dd = e / np.maximum.accumulate(e) - 1.0
    idx = returns.index if isinstance(returns, pd.Series) else pd.RangeIndex(1, r.size + 1)
    return pd.Series(dd[1:], index=idx, name="drawdown")


def _max_dd(e: np.ndarray) -> float:
    return float(np.max(1.0 - e / np.maximum.accumulate(e))) if e.size > 1 else math.nan


def max_drawdown(returns) -> float:
    """Largest peak-to-trough decline as a POSITIVE fraction of the peak (0.25 = -25%). Peaks include the initial
    capital. 1.0 for a complete loss. NaN without observations."""
    return _max_dd(_equity(_returns(returns)))


EPISODE_COLUMNS = ("peak", "trough", "recovery", "depth", "recovered", "peak_period", "trough_period",
                   "recovery_period", "duration_periods", "periods_to_trough", "periods_to_recovery",
                   "duration_days")


def _episodes(e: np.ndarray, labels: list, tol: float) -> pd.DataFrame:
    """Drawdown episodes of the equity curve e (position 0 = initial capital).

    An episode starts when equity falls below its running peak by more than `tol` (relative) and ends at the
    first later period with equity >= peak x (1 - tol) (recovery). An episode still open at the end is
    unrecovered: its duration runs to the last observation and its recovery fields are missing. The peak is the
    last observation at the peak value (within `tol`), so time spent at the peak is never counted as drawdown.
    """
    rows = []
    peak_v, peak_p, ep = e[0], 0, None
    n = e.size - 1
    for t in range(1, n + 1):
        if e[t] >= peak_v * (1.0 - tol):
            if ep is not None:
                ep["recovery_period"] = t
                rows.append(ep)
                ep = None
            peak_v, peak_p = max(peak_v, e[t]), t
        else:
            depth = 1.0 - e[t] / peak_v
            if ep is None:
                ep = {"peak_period": peak_p, "trough_period": t, "depth": depth, "recovery_period": None}
            elif depth > ep["depth"]:
                ep["trough_period"], ep["depth"] = t, depth
    if ep is not None:
        rows.append(ep)
    out = []
    for ep in rows:
        rec = ep["recovery_period"]
        end = rec if rec is not None else n
        p_lab, end_lab = labels[ep["peak_period"]], labels[end]
        days = ((end_lab - p_lab).days if isinstance(p_lab, pd.Timestamp) and isinstance(end_lab, pd.Timestamp)
                else math.nan)
        out.append({"peak": p_lab, "trough": labels[ep["trough_period"]],
                    "recovery": labels[rec] if rec is not None else None, "depth": ep["depth"],
                    "recovered": rec is not None, "peak_period": ep["peak_period"],
                    "trough_period": ep["trough_period"], "recovery_period": rec,
                    "duration_periods": end - ep["peak_period"],
                    "periods_to_trough": ep["trough_period"] - ep["peak_period"],
                    "periods_to_recovery": (rec - ep["trough_period"]) if rec is not None else None,
                    "duration_days": days})
    return pd.DataFrame(out, columns=list(EPISODE_COLUMNS))


def _labels(returns, n: int, start) -> list:
    if isinstance(returns, pd.Series):
        return [start] + list(returns.index)
    return [start if start is not None else 0] + list(range(1, n + 1))


def drawdown_episodes(returns, start=None, recovery_tolerance: float = 1e-12) -> pd.DataFrame:
    """All drawdown episodes. Periods are positions on the equity curve: 0 = initial capital, t = after r_t.

    start: label of the initial-capital observation (e.g. the date before the first return); None if unknown.
    duration_periods = recovery_period (or n if unrecovered) - peak_period.
    """
    r = _returns(returns)
    return _episodes(_equity(r), _labels(returns, r.size, start), recovery_tolerance)


def max_drawdown_duration(returns, recovery_tolerance: float = 1e-12) -> float:
    """Duration in periods of the deepest drawdown, from its peak to recovery, or to the last observation if it is
    unrecovered. 0 when there is no drawdown; NaN without observations."""
    r = _returns(returns)
    if r.size == 0:
        return math.nan
    ep = _episodes(_equity(r), _labels(returns, r.size, None), recovery_tolerance)
    return 0.0 if ep.empty else float(ep.loc[ep["depth"].idxmax(), "duration_periods"])


def calmar_ratio(returns, periods_per_year: float = 252.0, zero_tolerance: float = 1e-12) -> float:
    """CAGR / max drawdown over the whole sample (not the conventional trailing 36 months). NaN if there is no
    drawdown."""
    r = _returns(returns)
    mdd = _max_dd(_equity(r))
    if not (mdd > zero_tolerance):
        return math.nan
    return cagr(r, periods_per_year) / mdd


# =========================================================================== hit rate and turnover

def _hit(r: np.ndarray, denominator: str) -> tuple[float, str | None]:
    if denominator == "nonzero":
        d = int(np.count_nonzero(r != 0))
        return (np.count_nonzero(r > 0) / d, None) if d else (math.nan, "no non-zero returns")
    if denominator == "all":
        return (np.count_nonzero(r > 0) / r.size, None) if r.size else (math.nan, "no return observations")
    raise MetricsInputError("denominator must be 'nonzero' or 'all'")


def hit_rate(returns, denominator: str = "nonzero") -> float:
    """Fraction of periods with a positive return.

    denominator="nonzero": periods with r_t != 0 (flat periods, e.g. fully in cash, are excluded);
    denominator="all": all n periods. NaN when the denominator is zero.
    """
    return _hit(_returns(returns), denominator)[0]


def annualised_turnover(traded_notional, prior_value, periods_per_year: float = 252.0) -> float:
    """Two-way turnover per year: sum_t(traded notional_t / V_{t-1}) / (n / periods_per_year).

    traded notional = buys + sells at fill prices in period t; V_{t-1} = portfolio value at the previous close
    (the capital before the period's trades). One-way turnover is half of this.
    """
    q = np.asarray(traded_notional, dtype="float64")
    v = np.asarray(prior_value, dtype="float64")
    if q.shape != v.shape or q.ndim != 1:
        raise MetricsInputError("traded_notional and prior_value must be aligned one-dimensional series")
    if not (np.isfinite(q).all() and np.isfinite(v).all()) or (q < 0).any():
        raise MetricsInputError("turnover inputs must be finite and non-negative")
    if (v <= 0).any():
        raise MetricsInputError("turnover is undefined for a period with no prior capital")
    return float(np.sum(q / v) / (q.size / _scale(periods_per_year))) if q.size else math.nan


# =========================================================================== reports

@dataclass(frozen=True)
class MetricsReport:
    metrics: dict                      # name -> value (NaN when undefined)
    undefined: dict                    # name -> reason, for every NaN metric
    notes: tuple                       # assumptions and warnings that qualify the numbers
    drawdowns: pd.DataFrame = field(repr=False)
    config: MetricsConfig = field(repr=False)

    def __getitem__(self, name):
        return self.metrics[name]

    def to_series(self) -> pd.Series:
        return pd.Series(self.metrics, dtype="object")


def _years(n: int, idx: pd.Index, cfg: MetricsConfig) -> tuple[float, str | None]:
    if cfg.time_basis == "periods":
        return n / cfg.periods_per_year, None
    if not isinstance(idx, pd.DatetimeIndex):
        return math.nan, "calendar time basis needs a DatetimeIndex"
    return (idx[-1] - idx[0]) / pd.Timedelta(days=1) / cfg.days_per_year, None


def compute_metrics(values: pd.Series, config: MetricsConfig | None = None, *, risk_free=None, mar=None,
                    calendar: TradingCalendar | None = None, allow_recovery=False) -> MetricsReport:
    """All return and risk metrics of a value series whose first element is the initial capital V_0.

    risk_free / mar: optional per-period Series aligned to the returns (values.index[1:]), overriding the
    annual rates in the config.
    calendar: if given, the index must be exactly the calendar's consecutive sessions. Otherwise a dropped session
    would silently turn a two-session return into a one-session return.
    """
    cfg = config or MetricsConfig()
    if not isinstance(values, pd.Series):
        values = pd.Series(np.asarray(values, dtype="float64"))
    rets, ruin = returns_from_values(values, allow_recovery=allow_recovery)
    if calendar is not None:
        if not isinstance(values.index, pd.DatetimeIndex):
            raise MetricsInputError("a session calendar needs a DatetimeIndex")
        expected = calendar.sessions(values.index[0], values.index[-1])
        wrong = expected.symmetric_difference(values.index)
        if len(wrong):
            raise MetricsInputError(f"{len(wrong)} missing or extra sessions, first {wrong[0].date()}")
    r = rets.to_numpy()
    ppy = cfg.periods_per_year
    n_total = len(values) - 1
    notes, undefined, m = [], {}, {}

    def put(name, value, reason=None):
        if isinstance(value, float) and not math.isfinite(value):
            value, reason = math.nan, reason or "outside the floating-point range"
            undefined[name] = reason
        m[name] = value

    years, why = _years(n_total, values.index, cfg)
    if ruin is not None:
        label = "recoverable zero valuation" if values.iloc[ruin:].max() > 0 else "complete capital loss"
        notes.append(f"{label} at {values.index[ruin]!r}; return statistics use the {r.size} "
                     "periods up to and including the loss; drawdowns run to the last valuation")
    if isinstance(values.index, pd.DatetimeIndex) and n_total > 0:
        span = (values.index[-1] - values.index[0]) / pd.Timedelta(days=1)
        if span >= 90:
            observed = n_total / (span / cfg.days_per_year)
            m["observed_periods_per_year"] = observed
            if abs(observed / ppy - 1) > cfg.frequency_check:
                notes.append(f"observed frequency {observed:.1f} per year differs from periods_per_year={ppy}: "
                             "irregular or missing observations; consider time_basis='calendar'")
    if ruin is not None:  # rates cover values.index[1:]; keep the periods up to the loss
        risk_free, mar = (x.iloc[:r.size] if isinstance(x, pd.Series) and x.index.equals(values.index[1:]) else x
                          for x in (risk_free, mar))
    rf = (_rate(risk_free, r, rets, ppy, "risk_free") if risk_free is not None
          else np.full(r.size, periodic_rate(cfg.risk_free, ppy)))
    mr = _rate(mar, r, rets, ppy, "mar") if mar is not None else np.full(r.size, periodic_rate(cfg.mar, ppy))

    put("observations", r.size)
    put("years", years, why)
    # the value path, not the compounded returns, defines total return, CAGR and drawdowns: it has no rounding history
    v = values.to_numpy(dtype="float64")
    with np.errstate(over="ignore"):
        ratio = float(v[-1] / v[0])
    put("total_return", ratio - 1.0 if n_total else math.nan, None if n_total else "no return observations")
    if not n_total:
        growth = math.nan
    elif v[-1] == 0:
        growth = -math.inf
    elif 1e-300 < ratio < 1e300:
        growth = math.log(ratio)
    else:
        growth = math.log(v[-1]) - math.log(v[0])
    c, why = _cagr(growth, years) if not math.isnan(years) else (math.nan, why)
    put("cagr", c, why)
    put("annualised_mean_return", _moments(r)[0] * ppy if r.size else math.nan,
        None if r.size else "no return observations")
    put("annualised_volatility", *_vol(r, ppy, cfg.ddof))
    put("sharpe", *_sharpe(r, rf, ppy, cfg.ddof, cfg.zero_tolerance))
    put("downside_deviation", _downside(r, mr) * math.sqrt(ppy) if r.size else math.nan,
        None if r.size else "no return observations")
    put("sortino", *_sortino(r, mr, ppy, cfg.zero_tolerance))
    mdd = _max_dd(v)
    put("max_drawdown", mdd, "no return observations")
    ep = _episodes(v, list(values.index), cfg.recovery_tolerance)
    if r.size and ep.empty:
        for k in ("max_drawdown_duration", "longest_drawdown_periods"):
            put(k, 0)
        put("max_drawdown_recovered", True)
    elif r.size:
        worst = ep.loc[ep["depth"].idxmax()]
        put("max_drawdown_peak", worst["peak"])
        put("max_drawdown_trough", worst["trough"])
        put("max_drawdown_recovery", worst["recovery"])
        put("max_drawdown_recovered", bool(worst["recovered"]))
        put("max_drawdown_duration", int(worst["duration_periods"]))
        put("max_drawdown_periods_to_recovery",
            float(worst["periods_to_recovery"]) if worst["recovered"] else math.nan, "drawdown not recovered")
        put("longest_drawdown_periods", int(ep["duration_periods"].max()))
    put("in_drawdown_at_end", bool(r.size and not ep.empty and not ep["recovered"].iloc[-1]))
    put("current_drawdown", float(1.0 - v[-1] / v.max()) if r.size else math.nan, "no return observations")
    put("calmar", c / mdd if (mdd > cfg.zero_tolerance and not math.isnan(c)) else math.nan,
        "no return observations" if not r.size else "no drawdown" if not (mdd > cfg.zero_tolerance)
        else "CAGR undefined")
    put("hit_rate", *_hit(r, "nonzero"))
    put("hit_rate_all_periods", *_hit(r, "all"))
    return MetricsReport(m, undefined, tuple(notes), ep, cfg)


def backtest_metrics(result, config: MetricsConfig | None = None) -> MetricsReport:
    """Metrics of a BacktestResult, from its daily net portfolio value (net of all transaction costs).

    The first session's close value is the initial capital (no trade can execute before the first decision), so
    the n return periods are sessions 2..D. Adds:
      turnover: two-way traded notional / previous close value per session; annual = sum / years; one-way = half.
      exposure: mean over sessions 2..D of holdings_t / V_t (end of session); time in market = share of those
                sessions with holdings > 0.
      cost attribution (accounting, NOT a cost-free simulation): cumulative costs, costs / initial capital, and
                the cost-add-back total return (V_N + C_N) / V_0 - 1.
    """
    cfg = config or MetricsConfig()
    d = result.daily
    v0 = result.config.initial_cash
    if not math.isclose(float(d["value"].iloc[0]), v0, rel_tol=1e-12):
        raise MetricsInputError("first session value differs from the initial cash: not an engine result")
    rep = compute_metrics(d["value"], cfg, allow_recovery=True)
    m, undefined, notes = dict(rep.metrics), dict(rep.undefined), list(rep.notes)
    k = rep.metrics["observations"]                      # periods up to a complete loss, if any
    vals = d["value"].to_numpy()
    if k:
        tau = d["traded_notional"].to_numpy()[1:k + 1] / vals[:k]
        hold = d["holdings"].to_numpy()[1:k + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            expo = np.where(vals[1:k + 1] > 0, hold / vals[1:k + 1], np.nan)  # undefined at a complete loss
        y = rep.metrics["years"] * k / (len(vals) - 1)
        m["annual_turnover_two_way"] = float(tau.sum() / y) if y > 0 else math.nan
        m["annual_turnover_one_way"] = m["annual_turnover_two_way"] / 2
        m["mean_period_turnover"] = float(tau.mean())
        finite = expo[np.isfinite(expo)]
        m["mean_gross_exposure"] = float(finite.mean()) if finite.size else math.nan
        m["mean_net_exposure"] = m["mean_gross_exposure"]          # long-only engine
        if not finite.size:
            undefined["mean_gross_exposure"] = undefined["mean_net_exposure"] = "no period ends with capital"
        m["time_in_market"] = float(np.mean(hold > 0))
    else:
        for name in ("annual_turnover_two_way", "annual_turnover_one_way", "mean_period_turnover",
                     "mean_gross_exposure", "mean_net_exposure", "time_in_market"):
            m[name] = math.nan
            undefined[name] = "no return observations"
    costs = float(d["cum_costs"].iloc[-1])
    m["total_costs"] = costs
    m["costs_over_initial_capital"] = costs / v0
    m["cost_addback_total_return"] = (float(d["value"].iloc[-1]) + costs) / v0 - 1
    m["total_dividends"] = float(d["cum_dividends"].iloc[-1])
    m["cost_multiplier"] = result.config.cost_multiplier
    m["survivorship"] = result.survivorship
    notes.append("net of all transaction costs; cost_addback_total_return is an accounting attribution, not a "
                 "cost-free portfolio (use the 0x cost scenario)")
    notes.extend(f"engine assumption: {a}" for a in result.assumptions)
    return MetricsReport(m, undefined, tuple(notes), rep.drawdowns, cfg)


SENSITIVITY_COLUMNS = ("total_return", "cagr", "annualised_volatility", "sharpe", "sortino", "max_drawdown",
                       "calmar", "hit_rate", "annual_turnover_two_way", "mean_gross_exposure", "total_costs")


def cost_sensitivity(results: dict, config: MetricsConfig | None = None) -> pd.DataFrame:
    """Metrics per cost multiplier from independently simulated scenarios (run_cost_scenarios).

    If the 0x (zero-cost) scenario is present, cost_drag_* = zero-cost metric - scenario metric. The `undefined`
    column names every NaN metric of the row with its reason.
    """
    _check_scenarios(results)
    rows = {}
    for mult in sorted(results):
        rep = backtest_metrics(results[mult], config)
        rows[float(mult)] = {**{c: rep.metrics.get(c, math.nan) for c in SENSITIVITY_COLUMNS},
                             "undefined": "; ".join(f"{c}: {rep.undefined[c]}" for c in SENSITIVITY_COLUMNS
                                                    if c in rep.undefined)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "cost_multiplier"
    if 0.0 in table.index:
        for c in ("total_return", "cagr"):
            table[f"cost_drag_{c}"] = table.loc[0.0, c] - table[c]
    return table


def gross_net_report(results: dict, config: MetricsConfig | None = None) -> dict:
    """Net, simulated-gross and accounting views of one strategy. `results` from run_cost_scenarios, which must
    include multipliers 0 and 1.

    net:            the 1x scenario (realised portfolio, net of costs)
    gross:          the 0x scenario, an independent zero-cost simulation (path-dependent sizing and compounding)
    attribution:    accounting cost attribution of the 1x scenario
    sensitivity:    cost_sensitivity table across all scenarios
    """
    _check_scenarios(results)
    if 0.0 not in results or 1.0 not in results:
        raise MetricsInputError("gross/net reporting needs the 0x (zero-cost) and 1x scenarios")
    net = backtest_metrics(results[1.0], config)
    gross = backtest_metrics(results[0.0], config)
    attribution = {
        "total_costs": net["total_costs"],
        "costs_over_initial_capital": net["costs_over_initial_capital"],
        "cost_addback_total_return": net["cost_addback_total_return"],
        "simulated_gross_total_return": gross["total_return"],
        "net_total_return": net["total_return"],
        "cost_drag_total_return": gross["total_return"] - net["total_return"],
        "path_dependence": gross["total_return"] - net["cost_addback_total_return"],
    }
    return {"net": net, "gross": gross, "attribution": attribution,
            "sensitivity": cost_sensitivity(results, config)}


def _check_scenarios(results: dict) -> None:
    if not results:
        raise MetricsInputError("no scenarios")
    first = next(iter(results.values()))
    for mult, res in results.items():
        if res.config.cost_multiplier != float(mult):
            raise MetricsInputError(f"scenario key {mult} does not match its cost_multiplier "
                                    f"{res.config.cost_multiplier}")
        if (res.config.initial_cash != first.config.initial_cash
                or not res.daily.index.equals(first.daily.index)):
            raise MetricsInputError("scenarios must share initial capital and sessions")
        if res.identity["targets"] is None:
            raise MetricsInputError("a scenario was run with a bare strategy instance, whose initial state is unverified; "
                                    "use run_cost_scenarios with strategy_factory")
        differs = [k for k in first.identity if res.identity[k] != first.identity[k]]
        if res.execution_uncertain:
            raise MetricsInputError("unresolved execution evidence: comparison refused")
        if res.identity["targets"].startswith("factory:") and (res._batch is None or res._batch is not first._batch):
            differs.append("experiment")
        if differs:
            raise MetricsInputError(f"scenarios are not comparable: they differ in {differs}, not only in costs")
