"""Implementation tests for qr.data.quality (task 3, A4 and A5), driven by synthetic ground truth."""
import numpy as np
import pandas as pd
import pytest

from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData, TimestampError
from qr.data.quality import (CHECKS, QualityConfig, QualityPolicy, QualityStop, UniverseUnknownError, assess)
from qr.data.sources import SyntheticConfig, SyntheticSource

CAL = TradingCalendar()
BASE = dict(seed=5, end="2020-12-31", splits=[("SYN0", "2020-06-01", 2.0)], dividends=[("SYN1", "2020-03-02", 0.03)],
            listings=[("SYN2", "2020-02-03")], delistings=[("SYN2", "2020-10-30")])


def synth(**kw):
    return SyntheticSource(SyntheticConfig(**{**BASE, **kw})).load()


def run(d, **kw):
    return assess(d.bars, d.actions, d.membership, **kw)


def keys(report, min_severity="warning"):
    order = ["info", "warning", "error", "critical"]
    f = report.findings[report.findings["severity"].map(order.index) >= order.index(min_severity)]
    return {(r.check, r.symbol, None if pd.isna(r.date) else r.date.strftime("%Y-%m-%d")) for r in f.itertuples()}


def utc(s):
    return pd.Timestamp(s, tz="UTC")


# ----------------------------------------------------------------------------------------------- clean data

def test_clean_synthetic_data_has_no_warnings_and_stays_usable():
    d = synth()
    r = run(d)
    assert keys(r) == set()
    assert set(r.findings["check"]) == {"explained_by_corporate_action"}  # the 2:1 split, recorded as info
    dec = r.apply()
    dec.raise_on_stop()
    assert dec.exclusions.empty
    assert dec.eligible_symbols(CAL.session_close("2020-07-01")) == ["SYN0", "SYN1", "SYN2"]
    MarketData(d.bars, d.actions)


def test_assessment_is_deterministic_and_never_modifies_input():
    d = synth(missing=[("SYN0", "2020-05-05")], overrides=[("SYN1", "2020-05-06", "close", np.nan)])
    before = d.bars.copy()
    r1, r2 = run(d), run(d)
    pd.testing.assert_frame_equal(r1.findings, r2.findings)
    pd.testing.assert_frame_equal(d.bars, before)
    pd.testing.assert_frame_equal(r1.bars, before)
    assert r1.input_fingerprint == d.fingerprint


# ----------------------------------------------------------------------------------------------- detection

def test_every_injected_defect_is_detected_without_false_positives():
    clean = synth()
    c = clean.bars.set_index(["symbol", "date"])
    spike = float(c.loc[("SYN1", pd.Timestamp("2020-09-10")), "close"]) * 2.0
    d = synth(
        missing=[("SYN0", "2020-04-07")],
        duplicates=[("SYN1", "2020-04-08")],
        overrides=[("SYN2", "2020-04-09", "close", np.nan), ("SYN0", "2020-04-14", "low", -1.0),
                   ("SYN1", "2020-04-15", "high", 1.0), ("SYN2", "2020-04-16", "volume", -5.0),
                   ("SYN0", "2020-04-17", "open", np.inf), ("SYN1", "2020-04-21", "volume", 0.0),
                   *[("SYN1", "2020-09-10", fld, spike) for fld in ("open", "high", "low", "close")]],
        stale=[("SYN2", "2020-07-06", 4)],
        jumps=[("SYN0", "2020-08-03", 0.5)],
        availability_shifts=[("SYN0", "2020-05-04", "-2h"), ("SYN2", "2020-05-05", "5D")])
    r = run(d)
    expected = {
        ("missing_bar", "SYN0", "2020-04-07"),
        ("duplicate_bar", "SYN1", "2020-04-08"),
        ("missing_price", "SYN2", "2020-04-09"),
        ("nonpositive_price", "SYN0", "2020-04-14"),
        ("invalid_ohlc", "SYN1", "2020-04-15"),
        ("invalid_volume", "SYN2", "2020-04-16"),
        ("nonfinite_price", "SYN0", "2020-04-17"),
        ("zero_volume_with_price_change", "SYN1", "2020-04-21"),
        ("unexplained_jump", "SYN1", "2020-09-10"), ("spike_reversal", "SYN1", "2020-09-10"),
        ("unexplained_jump", "SYN1", "2020-09-11"),  # the reversal itself is also a suspicious move
        ("no_trading_run", "SYN2", "2020-07-06"),
        ("unexplained_jump", "SYN0", "2020-08-03"),
        ("available_before_close", "SYN0", "2020-05-04"),
        ("late_availability", "SYN2", "2020-05-05"), ("availability_out_of_order", "SYN2", "2020-05-05"),
        ("missing_bar", "SYN2", "2020-05-05"),  # missing until its late publication, then resolved
    }
    assert keys(r) == expected
    late = r.findings[(r.findings.check == "missing_bar") & (r.findings.symbol == "SYN2")].iloc[0]
    assert late["resolved_at"] == CAL.session_close("2020-05-05") + pd.Timedelta("5D")
    assert late["known_at"] == CAL.session_close("2020-05-06")  # first later-session data
    # every injected event appears in the truth log, and every one was detected
    truth = d.truth["events"]
    injected = truth[~truth["kind"].isin(["listing", "delisting", "split", "dividend"])]
    found = {(s, dt) for _, s, dt in keys(r)}
    assert all((e.symbol, e.date.strftime("%Y-%m-%d")) in found for e in injected.itertuples())


def test_frozen_prices_with_volume_are_stale_not_illiquid():
    d = synth(stale=[("SYN0", "2020-07-06", 3)])
    b = d.bars.copy()
    rows = (b.symbol == "SYN0") & b.date.between("2020-07-06", "2020-07-08")
    b.loc[rows, "volume"] = 100.0
    r = assess(b, d.actions, d.membership)
    assert ("stale_prices", "SYN0", "2020-07-06") in keys(r)
    stale = r.findings[r.findings.check == "stale_prices"].iloc[0]
    assert stale["known_at"] == CAL.session_close("2020-07-08")  # detectable only on the third frozen bar
    assert stale["severity"] == "error"


def test_corporate_actions_explain_large_moves():
    d = synth(splits=[("SYN0", "2020-06-01", 4.0), ("SYN1", "2020-08-03", 0.25)],  # forward and reverse split
              dividends=[("SYN2", "2020-03-02", 0.20)])                            # 20% special dividend
    r = run(d)
    assert keys(r) == set()
    explained = r.findings[r.findings.check == "explained_by_corporate_action"]
    assert set(zip(explained.symbol, explained.date.dt.strftime("%Y-%m-%d"))) == {
        ("SYN0", "2020-06-01"), ("SYN1", "2020-08-03"), ("SYN2", "2020-03-02")}


def test_unrecorded_split_and_phantom_split_are_suspicious():
    d = synth()
    no_action = d.actions[d.actions.kind != "split"]
    r = assess(d.bars, no_action, d.membership)
    assert ("unexplained_jump", "SYN0", "2020-06-01") in keys(r)
    phantom = pd.concat([d.actions, pd.DataFrame([{"symbol": "SYN1", "ex_date": pd.Timestamp("2020-06-01"),
                                                   "kind": "split", "value": 2.0,
                                                   "available_at": utc("2020-05-20")}])], ignore_index=True)
    r2 = assess(d.bars, phantom, d.membership)
    assert ("corporate_action_mismatch", "SYN1", "2020-06-01") in keys(r2)


def test_late_announced_split_is_suspicious_until_announced():
    ann = "2020-06-03T15:00:00Z"
    d = synth(announcements=[("SYN0", "2020-06-01", "split", ann)])
    r = run(d)
    # Before the announcement the move can only be called unexplained. (Audit F03: labelling it "explained late" from
    # the bar's own close used the future announcement.)
    jump = r.findings[r.findings.check == "unexplained_jump"].iloc[0]
    assert jump["known_at"] == CAL.session_close("2020-06-01") and jump["resolved_at"] == utc(ann)
    late = r.findings[r.findings.check == "jump_explained_late"].iloc[0]
    assert late["known_at"] == utc(ann)
    dec = r.apply(QualityPolicy(overrides={"unexplained_jump": "exclude"}))
    assert "SYN0" not in dec.eligible_symbols(utc("2020-06-02 21:00"))
    assert "SYN0" in dec.eligible_symbols(utc(ann))
    assert ("action_announced_late", "SYN0", "2020-06-01") in keys(r, "info")


def test_genuine_crash_is_flagged_not_discarded():
    d = synth(jumps=[("SYN1", "2020-03-16", 0.6)])  # -40% in a day, persistent
    r = run(d)
    assert ("unexplained_jump", "SYN1", "2020-03-16") in keys(r)
    assert ("spike_reversal", "SYN1", "2020-03-16") not in keys(r)
    dec = r.apply()
    assert dec.exclusions.empty and "SYN1" in dec.eligible_symbols(CAL.session_close("2020-03-17"))
    assert len(r.bars) == len(d.bars)


# ----------------------------------------------------------------------------------------------- calendar and listing

def test_holidays_and_prelisting_are_not_missing_bars():
    cal = TradingCalendar(holidays={"2020-01-20", "2020-02-17", "2020-07-03"})
    d = synth(calendar=cal)
    r = run(d, calendar=cal)
    assert keys(r) == set()
    assert not ((r.findings.check == "missing_bar")).any()
    # the same data assessed with a calendar that lacks the holidays: one dataset-level finding per day
    r2 = run(d)
    assert keys(r2) == {("calendar_session_no_data", "*", x) for x in ("2020-01-20", "2020-02-17", "2020-07-03")}


def test_delisted_asset_stays_in_history_and_membership_is_point_in_time():
    d = synth()
    dec = run(d).apply()
    assert "SYN2" in dec.eligible_symbols(CAL.session_close("2020-10-30"))   # last listed day
    assert "SYN2" not in dec.eligible_symbols(CAL.session_close("2020-11-02"))
    assert "SYN2" not in dec.eligible_symbols(CAL.session_close("2020-01-31"))  # before listing
    assert (dec.report.bars.symbol == "SYN2").sum() > 0


def test_missing_versus_empty_universe():
    d = synth()
    with pytest.raises(UniverseUnknownError):
        assess(d.bars, d.actions).apply().eligibility(utc("2020-06-01 21:00"))
    static = assess(d.bars, d.actions).apply(QualityPolicy(allow_static_universe=True))
    assert static.survivorship == "static universe: BIASED"
    assert static.eligible_symbols(CAL.session_close("2020-01-02")) == ["SYN0", "SYN1"]
    empty = pd.DataFrame({"symbol": ["SYN0"], "start_date": [pd.Timestamp("2021-01-04")],
                          "end_date": [pd.NaT]})
    dec = assess(d.bars, d.actions, empty).apply()
    assert dec.survivorship == "point-in-time universe"
    assert dec.eligible_symbols(utc("2020-06-01 21:00")) == []  # genuinely empty on that date


def test_membership_inconsistencies():
    d = synth()
    m = pd.DataFrame({"symbol": ["SYN0", "SYN1", "GHOST"],
                      "start_date": pd.to_datetime(["2020-01-02", "2020-03-07", "2020-01-02"]),
                      "end_date": pd.to_datetime([None, None, None])})
    r = assess(d.bars, d.actions, m)
    k = keys(r, "info")
    assert ("member_without_data", "GHOST", None) in k
    assert ("membership_non_session", "SYN1", "2020-03-07") in k  # a Saturday
    assert ("bar_outside_membership", "SYN1", "2020-01-02") in k
    assert ("bar_outside_membership", "SYN2", "2020-02-03") in k  # never a member


# ----------------------------------------------------------------------------------------------- corporate actions

def test_inconsistent_corporate_actions():
    d = synth()
    extra = pd.DataFrame([
        {"symbol": "SYN1", "ex_date": pd.Timestamp("2020-05-09"), "kind": "split", "value": 2.0,
         "available_at": utc("2020-05-01")},                                    # Saturday
        {"symbol": "SYN0", "ex_date": pd.Timestamp("2020-05-11"), "kind": "dividend", "value": 1e6,
         "available_at": utc("2020-05-01")},                                    # larger than the price
        {"symbol": "NOBARS", "ex_date": pd.Timestamp("2020-05-11"), "kind": "dividend", "value": 1.0,
         "available_at": utc("2020-05-01")},
    ])
    r = assess(d.bars, pd.concat([d.actions, extra], ignore_index=True), d.membership)
    k = keys(r)
    assert {("action_non_session", "SYN1", "2020-05-09"), ("dividend_exceeds_price", "SYN0", "2020-05-11"),
            ("action_without_bars", "NOBARS", "2020-05-11")} <= k


# ----------------------------------------------------------------------------------------------- policies

def test_default_policy_stops_on_critical_and_excludes_errors():
    d = synth(duplicates=[("SYN0", "2020-04-08")], overrides=[("SYN1", "2020-04-09", "close", np.nan)])
    dec = run(d).apply()
    with pytest.raises(QualityStop, match="duplicate_bar"):
        dec.raise_on_stop()
    ex = dec.exclusions
    assert ex[["symbol", "check"]].values.tolist() == [["SYN1", "missing_price"]]
    assert ex["start"].iloc[0] == CAL.session_close("2020-04-09") and pd.isna(ex["end"].iloc[0])
    assert "SYN1" in dec.eligible_symbols(CAL.session_close("2020-04-08"))   # not retroactive
    assert "SYN1" not in dec.eligible_symbols(CAL.session_close("2020-04-09"))
    assert dec.eligibility(CAL.session_close("2020-04-09")).set_index("symbol").at["SYN1", "reasons"] == "missing_price"
    relaxed = run(d).apply(QualityPolicy(overrides={"duplicate_bar": "flag", "missing_price": "flag"}))
    relaxed.raise_on_stop()
    assert relaxed.exclusions.empty


def test_exclusion_window_and_policy_validation():
    d = synth(overrides=[("SYN1", "2020-04-09", "close", np.nan)])
    dec = run(d).apply(QualityPolicy(exclude_for_sessions=2))
    assert dec.exclusions["end"].iloc[0] == CAL.session_close("2020-04-13")  # Apr 9 + 2 sessions (Good Friday is a weekday here)
    assert "SYN1" not in dec.eligible_symbols(CAL.session_close("2020-04-10"))
    assert "SYN1" in dec.eligible_symbols(CAL.session_close("2020-04-13"))
    with pytest.raises(ValueError, match="retrospective"):
        QualityPolicy(overrides={"member_without_data": "exclude"})
    with pytest.raises(ValueError, match="unknown check"):
        QualityPolicy(overrides={"nope": "flag"})
    with pytest.raises(ValueError, match="unknown action"):
        QualityPolicy(overrides={"missing_bar": "repair"})


def test_structural_problems_are_diagnosed_before_model_rejects_them():
    d = synth(duplicates=[("SYN0", "2020-04-08")], availability_shifts=[("SYN1", "2020-04-09", "-1h")])
    b = d.bars.copy()
    b.loc[5, "available_at"] = pd.NaT
    r = assess(b, d.actions, d.membership)
    k = keys(r)
    assert ("duplicate_bar", "SYN0", "2020-04-08") in k and ("available_before_close", "SYN1", "2020-04-09") in k
    assert ("missing_availability", b.loc[5, "symbol"], b.loc[5, "date"].strftime("%Y-%m-%d")) in k
    with pytest.raises(TimestampError):
        MarketData(d.bars.drop_duplicates(["symbol", "date"]), d.actions)


def test_every_check_has_a_valid_definition():
    for name, c in CHECKS.items():
        assert c.severity in ("info", "warning", "error", "critical") and c.description
        action = QualityPolicy().action_for(name)
        assert action != "exclude" or c.pit


# ----------------------------------------------------------------------------------------------- point in time

STRICT = QualityPolicy(overrides={k: "exclude" for k, c in CHECKS.items() if c.pit})


def truncated(d, t):
    b = d.bars[d.bars["available_at"] <= t]
    a = d.actions[d.actions["available_at"] <= t]
    return assess(b, a, d.membership).apply(STRICT)


def test_future_information_never_changes_an_earlier_eligibility_decision():
    clean = synth()
    spike = float(clean.bars.set_index(["symbol", "date"]).loc[("SYN1", pd.Timestamp("2020-09-10")), "close"]) * 3
    d = synth(
        missing=[("SYN0", "2020-04-07")], duplicates=[("SYN1", "2020-04-08")],
        overrides=[("SYN2", "2020-04-09", "close", np.nan), ("SYN0", "2020-04-21", "volume", 0.0),
                   *[("SYN1", "2020-09-10", fld, spike) for fld in ("open", "high", "low", "close")]],
        stale=[("SYN2", "2020-07-06", 4)], jumps=[("SYN0", "2020-08-03", 0.5)],
        availability_shifts=[("SYN0", "2020-05-04", "-2h"), ("SYN2", "2020-05-05", "26h")],
        announcements=[("SYN0", "2020-06-01", "split", "2020-06-03T15:00:00Z")])
    full = run(d).apply(STRICT)
    assert len(full.exclusions) >= 10
    rng = np.random.default_rng(3)
    probes = [CAL.session_close(x) for x in ("2020-04-08", "2020-04-09", "2020-05-05", "2020-06-02", "2020-07-08",
                                             "2020-08-03", "2020-09-10", "2020-09-11", "2020-10-30", "2020-11-02")]
    probes += [utc("2020-05-06 21:30"), utc("2020-06-03 15:00")]
    probes += [pd.Timestamp(int(x), tz="UTC") for x in rng.integers(utc("2020-01-02").value, utc("2021-01-01").value, 25)]
    for t in probes:
        a = full.eligibility(t).set_index("symbol")
        b = truncated(d, t).eligibility(t).set_index("symbol").reindex(a.index)
        assert a["eligible"].tolist() == b["eligible"].tolist(), t


def test_future_defect_does_not_exclude_earlier():
    d = synth(overrides=[("SYN0", "2020-11-02", "close", -3.0)], delistings=[("SYN2", "2020-10-30")])
    dec = run(d).apply()
    assert dec.eligible_symbols(CAL.session_close("2020-10-30")) == ["SYN0", "SYN1", "SYN2"]
    assert dec.eligible_symbols(CAL.session_close("2020-11-02")) == ["SYN1"]


def test_remaining_checks_non_session_bar_and_action_context():
    d = synth()
    b = d.bars.copy()
    weekend = b.iloc[[0]].assign(symbol="SYN0", date=pd.Timestamp("2020-05-09"),
                                 available_at=CAL.session_close("2020-05-09"))
    b = pd.concat([b, weekend], ignore_index=True)
    extra = pd.DataFrame([
        {"symbol": "SYN2", "ex_date": pd.Timestamp("2020-12-01"), "kind": "split", "value": 2.0,
         "available_at": utc("2020-11-20")},                                    # after SYN2's delisting
        {"symbol": "SYN1", "ex_date": pd.Timestamp("2020-01-02"), "kind": "dividend", "value": 0.1,
         "available_at": utc("2019-12-20")},                                    # no earlier close exists
    ])
    r = assess(b, pd.concat([d.actions, extra], ignore_index=True), d.membership)
    k = keys(r)
    assert ("non_session_bar", "SYN0", "2020-05-09") in k
    assert ("action_outside_membership", "SYN2", "2020-12-01") in k
    assert ("action_without_prior_close", "SYN1", "2020-01-02") in k
    tested = {c for c, _, _ in k} | {c for c, _, _ in keys(r, "info")}
    assert {"non_session_bar", "action_outside_membership", "action_without_prior_close"} <= tested


# ----------------------------------------------------------------------------------------------- audit 131ed61 regressions

def messy_market(seed, n=45, symbols=("A", "B", "C")):
    """Random market with gaps, frozen runs, jumps, reversals, splits, dividends, defects and late publication."""
    rng = np.random.default_rng(seed)
    days = CAL.sessions("2024-01-02", "2024-06-28")[:n]
    bars, acts = [], []
    for sym in symbols:
        px = 100.0
        for i, d in enumerate(days):
            u = rng.random()
            if u < 0.04 and i > 1:
                r = float(rng.choice([2.0, 0.5, 3.0]))
                px /= r
                acts.append((sym, d, "split", r, i))
            elif u < 0.08 and i > 1:
                acts.append((sym, d, "dividend", float(rng.choice([0.02, 0.2, 1.1])) * px, i))
            move = rng.choice([0.0, 0.01, -0.01, 0.3, -0.3], p=[0.45, 0.2, 0.2, 0.075, 0.075])
            last, px = px, px * np.exp(move)
            if rng.random() < 0.1:
                continue                                                   # missing bar
            o = last if move == 0.0 else px
            row = [sym, d, o, max(o, px), min(o, px), px, float(rng.choice([0.0, 100.0], p=[0.4, 0.6]))]
            if rng.random() < 0.03:
                row[int(rng.integers(2, 6))] = float(rng.choice([np.nan, -1.0, np.inf]))
            delay = pd.Timedelta(hours=float(rng.choice([0, 0, 0, 0, 1, 30, 100, 400])))
            bars.append((*row, CAL.session_close(d) + delay))
    b = pd.DataFrame(bars, columns=["symbol", "date", "open", "high", "low", "close", "volume", "available_at"])
    rows = [(s, d, k, v, CAL.session_open(d) + pd.Timedelta(hours=float(rng.choice([-72, -72, 0, 5, 50, 300]))))
            for s, d, k, v, _ in acts]
    a = pd.DataFrame(rows, columns=["symbol", "ex_date", "kind", "value", "available_at"]) if rows else None
    m = pd.DataFrame({"symbol": list(symbols), "start_date": [days[0], days[0], days[5]],
                      "end_date": [pd.NaT, days[n // 2], pd.NaT]})
    return b, a, m


def active_findings(report, t):
    f = report.findings
    on = f[f["pit"] & (f["known_at"] <= t) & (f["resolved_at"].isna() | (t < f["resolved_at"]))]
    return sorted((r.check, r.symbol, str(r.date), r.detail) for r in on.itertuples())


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_findings_at_t_depend_only_on_records_published_by_t(seed, static):
    """Prefix invariance of every point-in-time finding, not only of the resulting eligibility (F02, F03)."""
    b, a, m = messy_market(seed)
    m = None if static else m
    full = assess(b, a, m)
    instants = pd.DatetimeIndex(sorted(set(b["available_at"]) | set(a["available_at"])))
    for t in instants[:: max(1, len(instants) // 40)]:
        known = assess(b[b["available_at"] <= t], a[a["available_at"] <= t], m)
        got, want = active_findings(full, t), active_findings(known, t)
        strip = lambda fs: [x if x[0] != "missing_bar" else x[:3] for x in fs]  # its audit detail names the resolution
        assert strip(got) == strip(want), t


def test_later_volume_does_not_backdate_a_stale_label():
    # Frozen on D1..D4: zero volume until D4, when 500 shares trade. Until then it is a non-trading run (F02).
    days = CAL.sessions("2024-01-08", "2024-01-16")
    vol = [1000, 0, 0, 0, 500, 1000, 1000]
    b = pd.DataFrame({"symbol": "A", "date": days, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                      "volume": np.array(vol, dtype=float), "available_at": CAL.session_closes(days)})
    f = assess(b, membership=pd.DataFrame({"symbol": ["A"], "start_date": [days[0]], "end_date": [pd.NaT]})).findings
    halt, stale = f[f.check == "no_trading_run"].iloc[0], f[f.check == "stale_prices"].iloc[0]
    assert (halt["known_at"], halt["resolved_at"]) == (CAL.session_close(days[3]), CAL.session_close(days[4]))
    assert stale["known_at"] == CAL.session_close(days[4])


def test_plausible_prices_are_flagged_not_excluded_by_default():
    # 100 -> 80 -> 100 fits real volatility: suspicious, reported, but never a default exclusion (F16).
    days = CAL.sessions("2024-01-08", "2024-01-11")
    px = np.array([100.0, 80.0, 100.0, 60.0])
    b = pd.DataFrame({"symbol": "A", "date": days, "open": px, "high": px, "low": px, "close": px, "volume": 1000.0,
                      "available_at": CAL.session_closes(days)})
    r = assess(b, membership=pd.DataFrame({"symbol": ["A"], "start_date": [days[0]], "end_date": [pd.NaT]}))
    spike = r.findings[r.findings.check == "spike_reversal"].iloc[0]
    assert spike["known_at"] == CAL.session_close(days[2])  # not before the reversal exists
    assert r.apply().exclusions.empty
    strict = r.apply(QualityPolicy(overrides={"spike_reversal": "exclude"}))
    # between the spike and its reversal the symbol is still eligible (the audit's surviving mutation)
    assert strict.eligible_symbols(CAL.session_close(days[1])) == ["A"]
    assert strict.eligible_symbols(CAL.session_close(days[2])) == []
    for name, c in CHECKS.items():
        assert c.structural or QualityPolicy().action_for(name) != "exclude"


def test_actions_on_sessions_without_a_bar_are_replayed_into_the_next_return():
    # Close 100; 2:1 split on a session with no bar; then a 5.00 dividend and a close of 45: 2 x (45 + 5) / 100 = 1.
    days = CAL.sessions("2024-01-08", "2024-01-10")
    b = pd.DataFrame({"symbol": "A", "date": days[[0, 2]], "open": [100.0, 45.0], "high": [100.0, 45.0],
                      "low": [100.0, 45.0], "close": [100.0, 45.0], "volume": 1000.0,
                      "available_at": CAL.session_closes(days[[0, 2]])})
    a = pd.DataFrame({"symbol": "A", "ex_date": days[[1, 2]], "kind": ["split", "dividend"], "value": [2.0, 5.0],
                      "available_at": CAL.session_opens(days[[1, 2]])})
    f = assess(b, a, pd.DataFrame({"symbol": ["A"], "start_date": [days[0]], "end_date": [pd.NaT]})).findings
    assert "corporate_action_mismatch" not in set(f.check) and "explained_by_corporate_action" in set(f.check)
