"""Implementation tests for qr.metrics (task 5). Expected values are computed by hand in the comments."""
import math

import numpy as np
import pandas as pd
import pytest

from qr.backtest.engine import BacktestConfig, DelistingPolicy, run_backtest, run_cost_scenarios
from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData
from qr.data.sources import SyntheticConfig, SyntheticSource
from qr.metrics import (MetricsConfig, MetricsInputError, annualise_rate, annualised_mean_return,
                        annualised_turnover, annualised_volatility, backtest_metrics, cagr, calmar_ratio,
                        compute_metrics, cost_sensitivity, downside_deviation, drawdown_episodes, drawdown_series,
                        gross_net_report, hit_rate, max_drawdown, max_drawdown_duration, periodic_rate,
                        returns_from_values, sharpe_ratio, sortino_ratio, total_return)
from tests.unit.test_backtest import market, members, momentum_signal, run, weights

Q = MetricsConfig(periods_per_year=4)  # quarterly: four periods = one year keeps the hand calculations short


def vals(*v, start="2020-01-01", freq="QS"):
    return pd.Series(v, index=pd.date_range(start, periods=len(v), freq=freq), dtype="float64")


# ----------------------------------------------------------------------------------------------- rates

def test_rate_conversion_is_geometric():
    # (1.005)^4 - 1 = 0.020150500625 exactly; the inverse returns 0.005
    assert annualise_rate(0.005, 4) == pytest.approx(0.020150500625, rel=1e-14)
    assert periodic_rate(0.020150500625, 4) == pytest.approx(0.005, rel=1e-12)
    assert periodic_rate(0.0, 252) == 0.0
    assert periodic_rate(0.10, 252) == pytest.approx(1.10 ** (1 / 252) - 1, rel=1e-13)
    assert periodic_rate(0.10, 252) < 0.10 / 252  # geometric de-annualisation is below simple division


# ----------------------------------------------------------------------------------------------- constant returns

def test_constant_positive_returns():
    # +1% per quarter for 4 quarters: total = 1.01^4 - 1 = 0.04060401, one year, so CAGR = total
    m = compute_metrics(vals(100, 101, 102.01, 103.0301, 104.060401), Q)
    assert m["total_return"] == pytest.approx(0.04060401, rel=1e-12)
    assert m["cagr"] == pytest.approx(0.04060401, rel=1e-12) and m["years"] == 1.0
    assert m["annualised_mean_return"] == pytest.approx(0.04, rel=1e-12)  # arithmetic 4 x 1% < geometric
    assert m["annualised_volatility"] == pytest.approx(0.0, abs=1e-13)
    assert math.isnan(m["sharpe"]) and m.undefined["sharpe"] == "zero volatility of excess returns"
    assert math.isnan(m["sortino"]) and "zero downside deviation" in m.undefined["sortino"]
    assert m["max_drawdown"] == 0.0 and m["max_drawdown_duration"] == 0 and m["max_drawdown_recovered"]
    assert math.isnan(m["calmar"]) and m.undefined["calmar"] == "no drawdown"
    assert m["hit_rate"] == 1.0 and m["observations"] == 4


def test_constant_negative_returns():
    # -1% per quarter: total = 0.99^4 - 1 = -0.03940399; drawdown from the initial capital, never recovered.
    # Sortino: mean -0.01, downside deviation sqrt(mean(0.01^2)) = 0.01, so -1 x sqrt(4) = -2.
    m = compute_metrics(vals(100, 99, 98.01, 97.0299, 96.059601), Q)
    assert m["total_return"] == pytest.approx(-0.03940399, rel=1e-12) and m["cagr"] == pytest.approx(-0.03940399)
    assert m["max_drawdown"] == pytest.approx(0.03940399, rel=1e-12)
    assert m["calmar"] == pytest.approx(-1.0, rel=1e-12)
    assert m["sortino"] == pytest.approx(-2.0, rel=1e-9) and math.isnan(m["sharpe"])
    assert not m["max_drawdown_recovered"] and m["in_drawdown_at_end"]
    assert m["max_drawdown_peak"] == pd.Timestamp("2020-01-01")  # the initial capital is the peak
    assert m["max_drawdown_duration"] == 4 and math.isnan(m["max_drawdown_periods_to_recovery"])
    assert m.undefined["max_drawdown_periods_to_recovery"] == "drawdown not recovered"
    assert m["hit_rate"] == 0.0


def test_flat_portfolio_and_zero_volatility():
    m = compute_metrics(vals(100, 100, 100, 100), Q)
    assert m["total_return"] == 0.0 and m["cagr"] == 0.0 and m["annualised_volatility"] == 0.0
    assert m["max_drawdown"] == 0.0 and m["current_drawdown"] == 0.0
    for k in ("sharpe", "sortino", "calmar", "hit_rate"):
        assert math.isnan(m[k]) and k in m.undefined  # undefined, never a misleading 0 or infinity
    assert m.undefined["hit_rate"] == "no non-zero returns" and m["hit_rate_all_periods"] == 0.0


# ----------------------------------------------------------------------------------------------- small samples

def test_single_period_and_no_observations():
    m = compute_metrics(vals(100, 110), MetricsConfig())
    assert m["total_return"] == pytest.approx(0.1) and m["observations"] == 1
    assert m["cagr"] == pytest.approx(1.1 ** 252 - 1, rel=1e-9)   # defined, if extreme, for one daily period
    for k in ("annualised_volatility", "sharpe", "sortino"):
        assert math.isnan(m[k]) and m.undefined[k] == "needs at least 2 observations, has 1"
    m = compute_metrics(vals(100), MetricsConfig())
    assert m["observations"] == 0
    for k in ("total_return", "cagr", "annualised_volatility", "sharpe", "sortino", "max_drawdown", "calmar",
              "hit_rate", "hit_rate_all_periods"):
        assert math.isnan(m[k]) and k in m.undefined
    assert math.isnan(total_return([])) and math.isnan(cagr([])) and math.isnan(max_drawdown([]))
    assert math.isnan(annualised_volatility([0.01])) and math.isnan(sharpe_ratio([0.01]))


# ----------------------------------------------------------------------------------------------- Sharpe and Sortino

R = pd.Series([0.02, -0.01, 0.03, 0.00], index=pd.date_range("2020-03-31", periods=4, freq="QE"))


def test_sharpe_and_sortino_by_hand():
    # mean 0.01; deviations .01 -.02 .02 -.01, squares sum 0.001; sample var 0.001/3
    sd = math.sqrt(0.001 / 3)
    assert sharpe_ratio(R, periods_per_year=4) == pytest.approx(0.01 / sd * 2, rel=1e-12)  # 1.0954451
    assert annualised_volatility(R, 4) == pytest.approx(sd * 2, rel=1e-12)
    assert annualised_volatility(R, 4, ddof=0) == pytest.approx(math.sqrt(0.001 / 4) * 2, rel=1e-12)
    # shortfalls below 0: [0, -0.01, 0, 0]; downside deviation sqrt(0.0001 / 4) = 0.005 (mean over all 4)
    assert downside_deviation(R, 0.0, 4) == pytest.approx(0.005 * 2, rel=1e-12)
    assert sortino_ratio(R, 0.0, 4) == pytest.approx(0.01 / 0.005 * 2, rel=1e-12)  # 4.0
    # negative Sharpe: mirrored returns
    assert sharpe_ratio(-R, periods_per_year=4) == pytest.approx(-0.01 / sd * 2, rel=1e-12)
    # mirrored shortfalls -.02, -.03: DD = sqrt(0.0013 / 4)
    assert sortino_ratio(-R, 0.0, 4) == pytest.approx(-0.01 / math.sqrt(0.0013 / 4) * 2, rel=1e-12)


def test_risk_free_and_mar_are_converted_to_the_period():
    rf_annual = 1.005 ** 4 - 1  # 0.5% per quarter
    sd = math.sqrt(0.001 / 3)
    assert sharpe_ratio(R, rf_annual, 4) == pytest.approx((0.01 - 0.005) / sd * 2, rel=1e-10)
    per = pd.Series(0.005, index=R.index)  # an aligned per-period series is used as is
    assert sharpe_ratio(R, per, 4) == pytest.approx((0.01 - 0.005) / sd * 2, rel=1e-12)
    # MAR 0.5% per quarter: shortfalls [0, -.015, 0, -.005]; DD = sqrt((.000225 + .000025) / 4)
    assert sortino_ratio(R, rf_annual, 4) == pytest.approx(0.005 / math.sqrt(0.00025 / 4) * 2, rel=1e-10)
    m = compute_metrics(vals(100, 102, 100.98, 104.0094, 104.0094), MetricsConfig(periods_per_year=4,
                                                                                 risk_free=rf_annual))
    assert m["sharpe"] == pytest.approx((0.01 - 0.005) / sd * 2, rel=1e-9)
    with pytest.raises(MetricsInputError, match="index"):
        sharpe_ratio(R, pd.Series(0.005, index=R.index[:3]), 4)


def test_zero_downside_deviation_is_undefined():
    r = [0.01, 0.02, 0.0, 0.03]
    assert math.isnan(sortino_ratio(r, 0.0, 4)) and sharpe_ratio(r, 0.0, 4) > 0
    assert downside_deviation(r, 0.0, 4) == 0.0


# ----------------------------------------------------------------------------------------------- drawdowns

def test_severe_drawdown_and_recovery():
    # 100 -> 120 (peak) -> 60 (trough, -50%) -> 90 -> 120 (recovered) -> 130
    v = vals(100, 120, 60, 90, 120, 130)
    m = compute_metrics(v, Q)
    assert m["max_drawdown"] == pytest.approx(0.5, rel=1e-12)
    assert (m["max_drawdown_peak"], m["max_drawdown_trough"], m["max_drawdown_recovery"]) == tuple(v.index[[1, 2, 4]])
    assert m["max_drawdown_recovered"] and not m["in_drawdown_at_end"]
    assert m["max_drawdown_duration"] == 3 and m["max_drawdown_periods_to_recovery"] == 2
    # 5 quarters: CAGR = 1.3^(4/5) - 1; Calmar = CAGR / 0.5
    assert m["cagr"] == pytest.approx(1.3 ** 0.8 - 1, rel=1e-12)
    assert m["calmar"] == pytest.approx((1.3 ** 0.8 - 1) / 0.5, rel=1e-12)
    ep = drawdown_episodes(returns_from_values(v)[0], start=v.index[0])
    assert len(ep) == 1 and ep["duration_days"].iloc[0] == (v.index[4] - v.index[1]).days
    dd = drawdown_series(returns_from_values(v)[0])
    np.testing.assert_allclose(dd.to_numpy(), [0, -0.5, -0.25, 0, 0], atol=1e-12)


def test_drawdown_from_initial_capital_and_multiple_episodes():
    # first-period loss is a drawdown from the initial capital (100 -> 80), recovered at 100; second episode
    # 110 -> 99 (-10%) still open at the end
    r = returns_from_values(vals(100, 80, 90, 100, 110, 99))[0]
    assert max_drawdown(r) == pytest.approx(0.2, rel=1e-12)
    ep = drawdown_episodes(r)
    assert list(ep["peak_period"]) == [0, 4] and list(ep["recovered"]) == [True, False]
    assert ep["depth"].tolist() == pytest.approx([0.2, 0.1], rel=1e-12)
    assert list(ep["duration_periods"]) == [3, 1] and pd.isna(ep["peak"].iloc[0])  # start label unknown
    assert max_drawdown_duration(r) == 3
    m = compute_metrics(vals(100, 80, 90, 100, 110, 99), Q)
    assert m["longest_drawdown_periods"] == 3 and m["in_drawdown_at_end"]
    assert m["current_drawdown"] == pytest.approx(0.1, rel=1e-12)


def test_unrecovered_drawdown():
    m = compute_metrics(vals(100, 120, 90, 100), Q)
    assert m["max_drawdown"] == pytest.approx(0.25) and not m["max_drawdown_recovered"]
    assert m["max_drawdown_recovery"] is None or pd.isna(m["max_drawdown_recovery"])
    assert m["max_drawdown_duration"] == 2 and m["current_drawdown"] == pytest.approx(1 / 6)


def test_complete_capital_loss():
    m = compute_metrics(vals(100, 50, 0, 0, 0), Q)
    assert m["total_return"] == -1.0 and m["cagr"] == -1.0 and m["max_drawdown"] == 1.0
    assert m["observations"] == 2 and any("complete capital loss" in n for n in m.notes)
    assert m["calmar"] == -1.0 and not m["max_drawdown_recovered"]
    # returns -0.5, -1.0: mean -0.75, sample sd sqrt(2 x 0.25^2) = 0.35355
    assert m["sharpe"] == pytest.approx(-0.75 / math.sqrt(0.125) * 2, rel=1e-12)
    assert total_return([-0.5, -1.0]) == -1.0 and cagr([-0.5, -1.0], 4) == -1.0
    with pytest.raises(MetricsInputError, match="after a complete capital loss"):
        total_return([-1.0, 0.1])
    with pytest.raises(MetricsInputError, match="recovers from zero"):
        compute_metrics(vals(100, 0, 10), Q)


# ----------------------------------------------------------------------------------------------- hit rate, compounding

def test_hit_rate_denominators():
    r = [0.01, -0.02, 0.0, 0.03, 0.0]
    assert hit_rate(r) == pytest.approx(2 / 3)            # positives / non-zero periods
    assert hit_rate(r, "all") == pytest.approx(2 / 5)     # positives / all periods
    with pytest.raises(MetricsInputError):
        hit_rate(r, "trades")


def test_compounding_versus_arithmetic():
    # +50% then -50%: arithmetic mean 0 per period, but the portfolio lost 25%
    r = [0.5, -0.5]
    assert annualised_mean_return(r, 2) == 0.0
    assert total_return(r) == pytest.approx(-0.25) and cagr(r, 2) == pytest.approx(-0.25)
    assert max_drawdown(r) == pytest.approx(0.5)
    assert calmar_ratio(r, 2) == pytest.approx(-0.5)


# ----------------------------------------------------------------------------------------------- irregular and invalid

def test_irregular_observations_and_calendar_time_basis():
    v = pd.Series([100.0, 110.0, 121.0], index=pd.to_datetime(["2021-01-01", "2021-02-01", "2023-01-01"]))
    cal = compute_metrics(v, MetricsConfig(periods_per_year=12, time_basis="calendar", days_per_year=365))
    assert cal["years"] == pytest.approx(2.0) and cal["cagr"] == pytest.approx(0.1, rel=1e-12)
    per = compute_metrics(v, MetricsConfig(periods_per_year=12))
    assert per["cagr"] == pytest.approx(1.21 ** 6 - 1, rel=1e-12)  # 2 periods counted as 2 months
    assert any("irregular or missing observations" in n for n in per.notes)
    with pytest.raises(MetricsInputError, match="missing or non-finite"):
        compute_metrics(vals(100, np.nan, 102), Q)  # a gap is never filled
    with pytest.raises(MetricsInputError, match="strictly increasing"):
        compute_metrics(pd.Series([100.0, 101.0], index=pd.to_datetime(["2021-02-01", "2021-01-01"])), Q)


def test_dropped_session_is_detected_with_a_calendar():
    cal = TradingCalendar()
    days = cal.sessions("2024-01-02", "2024-01-12")
    v = pd.Series(np.linspace(100, 108, len(days)), index=days)
    assert compute_metrics(v, calendar=cal)["observations"] == len(days) - 1
    with pytest.raises(MetricsInputError, match="1 missing or extra sessions, first 2024-01-05"):
        compute_metrics(v.drop(pd.Timestamp("2024-01-05")), calendar=cal)


def test_annualisation_overflow_is_undefined():
    m = compute_metrics(vals(1, 100), MetricsConfig())  # 100^252 exceeds the largest float
    assert m["total_return"] == 99.0 and math.isnan(m["cagr"]) and "too short" in m.undefined["cagr"]


def test_per_period_rates_with_complete_loss():
    v = vals(100, 50, 0, 0)
    m = compute_metrics(v, Q, risk_free=pd.Series(0.01, index=v.index[1:]))
    # excess -0.51, -1.01: mean -0.76, sample sd sqrt(0.125)
    assert m["sharpe"] == pytest.approx(-0.76 / math.sqrt(0.125) * 2, rel=1e-12)


def test_invalid_inputs_raise():
    for f in (cagr, annualised_volatility, annualised_mean_return):
        with pytest.raises(MetricsInputError):
            f([0.01, 0.02], 0)
    with pytest.raises(MetricsInputError):
        sharpe_ratio([0.01, 0.02], ddof=3)
    for bad in ([0.01, np.nan], [0.01, np.inf], [-1.5]):
        with pytest.raises(MetricsInputError):
            total_return(bad)
    for v in ((100, -1, 50), (0, 1, 2)):
        with pytest.raises(MetricsInputError):
            compute_metrics(vals(*v), Q)
    for kw in ({"periods_per_year": 0}, {"periods_per_year": np.inf}, {"risk_free": -1.0}, {"mar": np.nan},
               {"ddof": 2}, {"time_basis": "weeks"}, {"zero_tolerance": -1.0}):
        with pytest.raises(MetricsInputError):
            MetricsConfig(**kw)
    with pytest.raises(MetricsInputError):
        periodic_rate(-1.0, 252)
    with pytest.raises(MetricsInputError):
        annualised_turnover([1.0], [0.0])
    with pytest.raises(MetricsInputError):
        annualised_turnover([1.0, np.nan], [1.0, 1.0])
    assert annualised_turnover([2_000.0, 0.0], [10_000.0, 10_500.0], 2) == pytest.approx(0.2)  # 0.2 over 1 year
    m =compute_metrics(pd.Series([100.0, 101.0]), MetricsConfig(time_basis="calendar"))
    assert math.isnan(m["cagr"]) and "DatetimeIndex" in m.undefined["years"]


# ----------------------------------------------------------------------------------------------- engine integration

def test_cost_scenarios_are_path_dependent_simulations():
    # Weight 1.0 in A at 100 with 10,000 cash; A closes at 110 on D2.
    #   0x: 100 shares, no cost; final 11,000; total +10%.
    #   1x (10 bps): 100 shares would cost 10,010 > cash, so floor(100 x 10,000/10,010) = 99 shares,
    #       cost 9.90, cash 90.10; final 99 x 110 + 90.10 = 10,980.10.
    #   2x: 99 shares, cost 19.80; final 10,970.20.  3x: 99 shares, cost 29.70; final 10,960.30.
    md = market({"A": [(100, 100), (100, 100), (100, 110)]})
    res = run_cost_scenarios(md, weights({0: {"A": 1.0}}), BacktestConfig(initial_cash=10_000.0, commission_bps=10),
                             membership=members("A"))
    finals = {m: r.daily["value"].iloc[-1] for m, r in res.items()}
    assert finals == pytest.approx({0.0: 11_000.0, 1.0: 10_980.10, 2.0: 10_970.20, 3.0: 10_960.30})
    rep = gross_net_report(res)
    att = rep["attribution"]
    assert rep["net"]["total_return"] == pytest.approx(0.09801) and rep["gross"]["total_return"] == pytest.approx(0.1)
    assert att["cost_addback_total_return"] == pytest.approx(0.099)   # 10,980.10 + 9.90: same trades, no cost
    assert att["path_dependence"] == pytest.approx(0.001)            # the share the costs prevented buying
    assert att["cost_drag_total_return"] == pytest.approx(0.00199)
    tab = rep["sensitivity"]
    assert list(tab.index) == [0.0, 1.0, 2.0, 3.0]
    assert tab["cost_drag_total_return"].tolist() == pytest.approx([0.0, 0.00199, 0.00298, 0.00397])
    assert tab["total_costs"].tolist() == pytest.approx([0.0, 9.9, 19.8, 29.7])


def test_cost_drag_compounds_over_rebalances():
    # Daily rebalance to 100%: opens at 100, closes alternate 100 / 100.1 (so the series is not stale),
    # 50 bps commission, 10,000 cash, lot size 0.0001 so that rounding does not interfere.
    md = market({"A": [(100, 100), (100, 100.1), (100, 100), (100, 100.1), (100, 100), (100, 100.1)]})
    tg = weights({i: {"A": 1.0} for i in range(5)})
    res = run_cost_scenarios(md, tg, BacktestConfig(initial_cash=10_000.0, commission_bps=50, lot_size=1e-4),
                             membership=members("A"))
    table = cost_sensitivity(res)
    # 0x: 100 shares bought at 100 and held (each rebalance at the open of 100 needs no trade); final 10,010
    assert res[0.0].daily["value"].iloc[-1] == pytest.approx(10_010.0) and table.loc[0.0, "total_costs"] == 0.0
    # 1x: the first buy q x 100 x 1.005 = 10,000 leaves 10,000 / 1.005 at the open; marked at 100.1 at the close
    assert res[1.0].daily["value"].iloc[1] == pytest.approx(10_000 / 1.005 * 1.001, rel=1e-5)
    # Later rebalances need no trade (decision value / decision close = shares held). The cost paid at the start
    # compounds with the subsequent 0.1% gain: drag = 1.001 x (1 - 1 / (1 + m x 0.005)), not m x 0.5%.
    drag = table["cost_drag_total_return"]
    expected = [1.001 * (1 - 1 / (1 + m * 0.005)) for m in (0, 1, 2, 3)]
    assert drag.tolist() == pytest.approx(expected, rel=1e-5, abs=1e-12)
    assert (table["total_costs"].diff().iloc[1:] > 0).all() and len(res[1.0].trades) == 1


def test_engine_accounting_matches_metrics():
    d = SyntheticSource(SyntheticConfig(seed=21, end="2021-06-30", splits=[("SYN0", "2020-04-01", 2.0)],
                                        dividends=[("SYN1", "2020-03-02", 0.02)],
                                        delistings=[("SYN2", "2021-02-26")])).load()
    md = MarketData(d.bars, d.actions)
    r = run_backtest(md, momentum_signal, BacktestConfig(initial_cash=1e6, commission_bps=1, half_spread_bps=2,
                                                         slippage_bps=1), membership=d.membership)
    m = backtest_metrics(r)
    x = r.daily
    n = len(x) - 1
    assert m["observations"] == n and m["years"] == n / 252
    assert m["total_return"] == pytest.approx(x["value"].iloc[-1] / 1e6 - 1, rel=1e-12)
    assert m["total_return"] == pytest.approx(np.prod(1 + x["net_return"].iloc[1:]) - 1, rel=1e-10)
    assert m["total_costs"] == pytest.approx(r.trades["total_cost"].sum(), rel=1e-12)
    assert m["cost_addback_total_return"] == pytest.approx((x["value"].iloc[-1] + x["cum_costs"].iloc[-1]) / 1e6 - 1)
    assert m["annual_turnover_two_way"] == pytest.approx(x["turnover"].iloc[1:].sum() / (n / 252), rel=1e-12)
    assert m["mean_gross_exposure"] == pytest.approx(x["gross_exposure"].iloc[1:].mean(), rel=1e-12)
    assert m["max_drawdown"] == pytest.approx((1 - x["value"] / x["value"].cummax()).max(), rel=1e-12)
    assert m["survivorship"] == "point-in-time universe" and m["sharpe"] == m["sharpe"]  # defined
    # direct functions agree with the report
    rets = x["net_return"].iloc[1:]
    assert sharpe_ratio(rets) == pytest.approx(m["sharpe"], rel=1e-12)
    assert sortino_ratio(rets) == pytest.approx(m["sortino"], rel=1e-12)
    assert hit_rate(rets) == pytest.approx(m["hit_rate"])


def test_backtest_capital_loss_reports_undefined_ratios():
    # 100 A bought with all cash, then delisted with zero recovery: value 0 from D3
    md = market({"A": [(100, 100), (100, 90), (85, 80)], "B": [(10, 10)] * 5})
    r = run(md, weights({0: {"A": 1.0}}), members("A", "B", ends={"A": md.full_history()["date"].iloc[2]}),
            delisting=DelistingPolicy("recovery", 0.0))
    assert r.daily["value"].iloc[3] == 0.0
    assert np.isnan(r.daily["turnover"].iloc[4]) and np.isnan(r.daily["gross_exposure"].iloc[3])
    m = backtest_metrics(r, MetricsConfig())
    assert m["total_return"] == -1.0 and m["max_drawdown"] == 1.0 and m["cagr"] == -1.0
    assert m["observations"] == 3 and any("complete capital loss" in n for n in m.notes)
    assert {k for k, v in m.metrics.items() if isinstance(v, float) and math.isnan(v)} == set(m.undefined)
    assert "engine assumption: delisting proceeds assumed: 0 x last close" in m.notes


def test_buy_and_hold_matches_synthetic_ground_truth():
    # One stock, no costs: bought with all cash at the D1 close, so the value follows the generator's true returns
    # from D2 onwards. Metrics must equal those computed directly from the true log returns l_t.
    d = SyntheticSource(SyntheticConfig(seed=5, symbols=("X",), end="2022-12-30", sigma=0.2,
                                        splits=[("X", "2021-06-01", 2.0)],)).load()
    md = MarketData(d.bars, d.actions)
    first = md.full_history()["date"].iloc[0]
    res = run_cost_scenarios(md, pd.DataFrame({"X": [1.0]}, index=[first]),
                             BacktestConfig(execution="next_close", lot_size=1e-9, commission_bps=10),
                             membership=d.membership)
    logs = d.truth["log_returns"]
    logs = logs[logs["symbol"] == "X"].sort_values("date")["log_return"].to_numpy()[2:]
    m = backtest_metrics(res[0.0])
    true = np.concatenate([[0.0], np.expm1(logs)])  # D1: bought at the close, no return yet
    n = len(true)
    assert m["observations"] == n
    assert m["total_return"] == pytest.approx(math.expm1(logs.sum()), rel=1e-6)
    assert m["cagr"] == pytest.approx(math.expm1(logs.sum() * 252 / n), rel=1e-6)
    assert m["sharpe"] == pytest.approx(true.mean() / true.std(ddof=1) * math.sqrt(252), rel=1e-6)
    assert m["annualised_volatility"] == pytest.approx(0.2, rel=0.08)  # sampling error ~ 1/sqrt(2n) = 2.6%
    # costs: 1x invests 1/(1 + 0.001) of the capital, then earns the same returns
    net = backtest_metrics(res[1.0])
    assert 1 + net["total_return"] == pytest.approx((1 + m["total_return"]) / 1.001, rel=1e-6)
