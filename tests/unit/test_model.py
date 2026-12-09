"""Implementation tests for qr.data.calendar and qr.data.model (A1, A3). Expected values are computed by hand."""
import numpy as np
import pandas as pd
import pytest

from qr.data.calendar import TradingCalendar
from qr.data.model import (BAR_COLUMNS, DuplicateBarError, LookAheadError, MarketData, SchemaError,
                           TimestampError, AdjustmentError, availability_at_close, validate_actions, validate_bars)

CAL = TradingCalendar()


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def make_bars(symbol, dates, closes, *, lag="0min", volume=1000.0):
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "symbol": symbol, "date": dates, "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": volume, "available_at": availability_at_close(dates, CAL, pd.Timedelta(lag)),
    })


def action(symbol, ex_date, kind, value, available_at):
    return {"symbol": symbol, "ex_date": pd.Timestamp(ex_date), "kind": kind, "value": value,
            "available_at": utc(available_at)}


# ----------------------------------------------------------------------------------------------- calendar

def test_sessions_skip_weekends_and_explicit_holidays():
    cal = TradingCalendar(holidays={"2024-07-04"})
    got = cal.sessions("2024-07-01", "2024-07-08")
    assert [d.day for d in got] == [1, 2, 3, 5, 8]
    assert cal.next_session("2024-07-03") == pd.Timestamp("2024-07-05")
    assert cal.previous_session("2024-07-08") == pd.Timestamp("2024-07-05")
    assert not cal.is_session("2024-07-04") and not cal.is_session("2024-07-06") and cal.is_session("2024-07-05")


def test_session_close_tracks_daylight_saving_time():
    # US DST began 2024-03-10: 16:00 New York is 21:00 UTC before, 20:00 UTC after.
    assert CAL.session_close("2024-03-08") == utc("2024-03-08 21:00")
    assert CAL.session_close("2024-03-11") == utc("2024-03-11 20:00")
    assert CAL.session_open("2024-03-11") == utc("2024-03-11 13:30")


def test_calendar_rejects_ambiguous_inputs():
    with pytest.raises(ValueError):
        CAL.session_close("2024-03-08 10:00")  # not a date
    with pytest.raises(ValueError):
        CAL.local_date(pd.Timestamp("2024-03-08 10:00"))  # naive instant


# ----------------------------------------------------------------------------------------------- schema

def test_validate_bars_is_canonical_and_never_changes_values():
    raw = pd.concat([make_bars("B", ["2024-01-03", "2024-01-02"], [np.nan, -1.0]),
                     make_bars("A", ["2024-01-02"], [10.0])], ignore_index=True)
    raw.loc[0, "volume"] = 0.0
    out = validate_bars(raw)
    assert list(out.columns) == list(BAR_COLUMNS)
    assert out[["symbol", "date"]].astype(str).values.tolist() == [
        ["A", "2024-01-02"], ["B", "2024-01-02"], ["B", "2024-01-03"]]
    assert out.loc[1, "close"] == -1.0 and np.isnan(out.loc[2, "close"])  # defects preserved for quality
    assert str(out["available_at"].dtype) == "datetime64[ns, UTC]" and str(out["date"].dtype) == "datetime64[ns]"
    assert raw.loc[0, "symbol"] == "B"  # input not mutated


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d.drop(columns="volume"), "missing"),
    (lambda d: d.assign(adj_close=1.0), "unexpected"),
    (lambda d: d.assign(available_at=d["available_at"].dt.tz_localize(None)), "tz-aware"),
    (lambda d: d.assign(available_at=pd.Series([pd.NaT] * len(d), dtype="datetime64[ns, UTC]")), "missing"),
    (lambda d: d.assign(date=d["date"] + pd.Timedelta(hours=16)), "midnight"),
    (lambda d: d.assign(date=d["date"].dt.tz_localize("UTC")), "tz-naive"),
    (lambda d: d.assign(close="x"), "numeric"),
    (lambda d: d.assign(symbol=None), "symbol"),
])
def test_validate_bars_rejects_structural_errors(mutate, match):
    with pytest.raises(SchemaError, match=match):
        validate_bars(mutate(make_bars("A", ["2024-01-02", "2024-01-03"], [1.0, 2.0])))


def test_validate_actions_rules():
    ok = validate_actions(pd.DataFrame([action("A", "2024-01-05", "split", 2.0, "2024-01-01"),
                                        action("A", "2024-01-05", "dividend", 0.5, "2024-01-01")]))
    assert ok["kind"].tolist() == ["dividend", "split"]  # deterministic application order
    for bad in ([action("A", "2024-01-05", "merger", 1.0, "2024-01-01")],
                [action("A", "2024-01-05", "split", 0.0, "2024-01-01")],
                [action("A", "2024-01-05", "dividend", float("nan"), "2024-01-01")],
                [action("A", "2024-01-05", "dividend", 1.0, "2024-01-01")] * 2):
        with pytest.raises(SchemaError):
            validate_actions(pd.DataFrame(bad))


def test_market_data_rejects_duplicates_and_early_availability():
    with pytest.raises(DuplicateBarError):
        MarketData(make_bars("A", ["2024-01-02", "2024-01-02"], [1.0, 1.0]))
    early = make_bars("A", ["2024-01-02"], [1.0])
    early["available_at"] -= pd.Timedelta("1min")
    with pytest.raises(TimestampError, match="before their session close"):
        MarketData(early)


# ----------------------------------------------------------------------------------------------- point in time

DATES = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]


def test_as_of_never_returns_unavailable_rows_randomised():
    bars = pd.concat([make_bars("A", DATES, [1, 2, 3, 4, 5], lag="0min"),
                      make_bars("B", DATES, [1, 2, 3, 4, 5], lag="90min")], ignore_index=True)
    md = MarketData(bars)
    rng = np.random.default_rng(7)
    lo, hi = utc("2024-01-01").value, utc("2024-01-10").value
    for t in rng.integers(lo, hi, size=300):
        t = pd.Timestamp(int(t), tz="UTC")
        got = md.as_of(t).bars()
        assert (got["available_at"] <= t).all()
        assert len(got) == int((bars["available_at"] <= t).sum())  # and nothing available is missing


def test_availability_boundary_is_inclusive():
    md = MarketData(make_bars("A", DATES[:2], [1.0, 2.0]))
    close = CAL.session_close("2024-01-03")
    assert md.as_of(close).bars()["date"].max() == pd.Timestamp("2024-01-03")
    assert md.as_of(close - pd.Timedelta("1ns")).bars()["date"].max() == pd.Timestamp("2024-01-02")


def test_future_requests_raise():
    md = MarketData(make_bars("A", DATES, [1, 2, 3, 4, 5]))
    v = md.as_of(utc("2024-01-04 15:00"))  # 10:00 New York on Jan 4: Jan 4 bar not yet closed
    assert v.bars(end="2024-01-03")["date"].max() == pd.Timestamp("2024-01-03")
    with pytest.raises(LookAheadError):
        v.bars(end="2024-01-04")  # today's bar exists but is not available
    with pytest.raises(LookAheadError):
        v.bars(end="2024-01-05")  # a future date
    with pytest.raises(LookAheadError):
        v.adjusted_bars(end="2024-01-08")
    assert v.bars()["date"].max() == pd.Timestamp("2024-01-03")  # open-ended request is clipped to the knowable


def test_publication_lag_delays_availability():
    md = MarketData(make_bars("A", DATES[:1], [1.0], lag="2h"))
    close = CAL.session_close("2024-01-02")
    assert md.as_of(close + pd.Timedelta("1h")).bars().empty
    with pytest.raises(LookAheadError):
        md.as_of(close + pd.Timedelta("1h")).bars(end="2024-01-02")
    assert len(md.as_of(close + pd.Timedelta("2h")).bars()) == 1


def test_naive_as_of_rejected():
    md = MarketData(make_bars("A", DATES[:1], [1.0]))
    with pytest.raises(ValueError, match="tz-aware"):
        md.as_of(pd.Timestamp("2024-01-05"))


def test_views_return_copies():
    md = MarketData(make_bars("A", DATES[:2], [1.0, 2.0]))
    v = md.as_of(utc("2024-02-01"))
    v.bars().loc[0, "close"] = 999.0
    md.full_history().loc[0, "close"] = 999.0
    assert md.as_of(utc("2024-02-01")).bars().loc[0, "close"] == 1.0


# ----------------------------------------------------------------------------------------------- adjustment (A3)

# Closes: 100 (Jan 2), 99 (Jan 3, ex-dividend 2.00), 50 (Jan 4, ex 2-for-1 split), 51 (Jan 5).
SPLIT_DIV = make_bars("A", DATES[:4], [100.0, 99.0, 50.0, 51.0], volume=1000.0)
ACTIONS = pd.DataFrame([action("A", "2024-01-03", "dividend", 2.0, "2023-12-20"),
                        action("A", "2024-01-04", "split", 2.0, "2023-12-20")])


def test_split_and_dividend_adjustment_matches_hand_computation():
    md = MarketData(SPLIT_DIV, ACTIONS)
    adj = md.as_of(utc("2024-02-01")).adjusted_bars()
    # Jan 2: 100 x (1 - 2/100) x 1/2 = 49; Jan 3: 99 x 1/2 = 49.5; Jan 4, Jan 5 unadjusted.
    np.testing.assert_allclose(adj["adj_close"], [49.0, 49.5, 50.0, 51.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(adj["close"], [100.0, 99.0, 50.0, 51.0])  # raw untouched
    np.testing.assert_allclose(adj["adj_volume"], [2000.0, 2000.0, 1000.0, 1000.0])
    # Total return: 99/(100-2) x 50/(99/2) x 51/50 = 51/49.
    total = adj["adj_close"].iloc[-1] / adj["adj_close"].iloc[0] - 1
    hand = (99 / 98) * (50 / 49.5) * (51 / 50) - 1
    assert total == pytest.approx(hand, abs=1e-12) and total == pytest.approx(51 / 49 - 1, abs=1e-12)


def test_same_day_split_and_dividend_uses_post_split_basis():
    bars = make_bars("A", DATES[:2], [100.0, 49.0])
    acts = pd.DataFrame([action("A", "2024-01-03", "split", 2.0, "2023-12-01"),
                         action("A", "2024-01-03", "dividend", 1.0, "2023-12-01")])
    adj = MarketData(bars, acts).as_of(utc("2024-02-01")).adjusted_bars()
    # Prior close in new basis: 50. Factor: 1/2 x (1 - 1/50) = 0.49.
    assert adj["adj_close"].iloc[0] == pytest.approx(49.0, abs=1e-12)


def test_adjustment_is_point_in_time():
    late = pd.DataFrame([action("A", "2024-01-04", "split", 2.0, "2024-01-05 15:00")])  # announced after ex-date
    md = MarketData(SPLIT_DIV, late)
    before_open = md.as_of(CAL.session_open("2024-01-04") - pd.Timedelta("1ns"))
    assert (before_open.adjusted_bars()["adj_close"] == before_open.adjusted_bars()["close"]).all()
    not_announced = md.as_of(utc("2024-01-05 14:59"))
    assert not_announced.actions().empty
    np.testing.assert_allclose(not_announced.adjusted_bars()["adj_close"], [100.0, 99.0, 50.0])
    known = md.as_of(utc("2024-01-05 15:00"))
    np.testing.assert_allclose(known.adjusted_bars()["adj_close"], [50.0, 49.5, 50.0])


def test_announced_split_not_applied_before_effective_open():
    md = MarketData(SPLIT_DIV, ACTIONS)  # both announced in December
    v = md.as_of(CAL.session_close("2024-01-03"))  # before the split's ex-date open
    np.testing.assert_allclose(v.adjusted_bars()["adj_close"], [98.0, 99.0])  # only the dividend applies


def test_undefined_dividend_factor_raises():
    acts = pd.DataFrame([action("A", "2024-01-03", "dividend", 100.0, "2023-12-01")])
    with pytest.raises(AdjustmentError):
        MarketData(SPLIT_DIV, acts).as_of(utc("2024-02-01")).adjusted_bars()
    nan_prior = SPLIT_DIV.copy()
    nan_prior.loc[0, "close"] = np.nan
    with pytest.raises(AdjustmentError):
        MarketData(nan_prior, ACTIONS).as_of(utc("2024-02-01")).adjusted_bars()


def test_adjusted_window_uses_full_history_for_factors():
    md = MarketData(SPLIT_DIV, ACTIONS)
    v = md.as_of(utc("2024-02-01"))
    window = v.adjusted_bars(start="2024-01-02", end="2024-01-02")
    assert window["adj_close"].tolist() == [pytest.approx(49.0)]
