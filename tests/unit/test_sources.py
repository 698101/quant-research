"""Implementation tests for qr.data.sources (task 2, A7)."""
import json

import numpy as np
import pandas as pd
import pytest

from qr.data.calendar import TradingCalendar
from qr.data.model import MarketData, SchemaError, TimestampError
from qr.data.sources import (CacheIntegrityError, CsvSource, DataCache, SyntheticConfig, SyntheticSource,
                             compare_logical, content_fingerprint, file_sha256, frame_fingerprint)

CAL = TradingCalendar()
SCENARIO = dict(seed=11, end="2020-06-30",
                splits=[("SYN0", "2020-03-02", 2.0)], dividends=[("SYN1", "2020-02-10", 0.02)],
                delistings=[("SYN2", "2020-04-15")], listings=[("SYN2", "2020-01-10")])


def synth(**kw):
    return SyntheticSource(SyntheticConfig(**{**SCENARIO, **kw})).load()


def has_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------------------------------------- synthetic

def test_synthetic_is_deterministic_and_seed_sensitive():
    a, b = synth(), synth()
    assert a.fingerprint == b.fingerprint and compare_logical(a, b) == []
    pd.testing.assert_frame_equal(a.bars, b.bars)
    assert synth(seed=12).fingerprint != a.fingerprint


def test_symbol_streams_are_independent():
    base = synth()
    more = synth(symbols=("SYN0", "SYN1", "SYN2", "EXTRA"))
    for sym in ("SYN0", "SYN1", "SYN2"):
        x = base.bars[base.bars.symbol == sym].reset_index(drop=True)
        y = more.bars[more.bars.symbol == sym].reset_index(drop=True)
        pd.testing.assert_frame_equal(x, y)


def test_clean_bars_are_internally_consistent():
    d = synth()
    b = d.bars
    assert (b[["open", "high", "low", "close", "volume"]] > 0).all().all()
    assert (b["high"] >= b[["open", "close"]].max(axis=1)).all()
    assert (b["low"] <= b[["open", "close"]].min(axis=1)).all()
    assert (b["available_at"] == CAL.session_closes(b["date"])).all()
    MarketData(b, d.actions)  # passes structural validation


def test_economic_holding_return_is_known_exactly():
    """(P_t + D_t) * split_ratio_t / P_{t-1} = exp(r_t): raw prices plus cash dividends reproduce the truth."""
    d = synth()
    lr = d.truth["log_returns"]
    for sym in ("SYN0", "SYN1", "SYN2"):
        b = d.bars[d.bars.symbol == sym].reset_index(drop=True)
        acts = d.actions[d.actions.symbol == sym].set_index(["ex_date", "kind"])["value"]
        div = np.array([acts.get((t, "dividend"), 0.0) for t in b["date"]])
        ratio = np.array([acts.get((t, "split"), 1.0) for t in b["date"]])
        gross = (b["close"].to_numpy()[1:] + div[1:]) * ratio[1:] / b["close"].to_numpy()[:-1]
        truth = np.exp(lr[lr.symbol == sym]["log_return"].to_numpy()[1:])
        np.testing.assert_allclose(gross, truth, rtol=1e-12)


def test_adjusted_close_return_differs_from_economic_return_on_dividend_day():
    """Vendor-style adjusted close: P_t / (P_{t-1} - D). Economic holding return: (P_t + D) / P_{t-1}."""
    d = synth()
    md = MarketData(d.bars, d.actions)
    adj = md.as_of(pd.Timestamp("2020-07-01", tz="UTC")).adjusted_bars("SYN1")
    i = int(np.flatnonzero(adj["date"] == pd.Timestamp("2020-02-10"))[0])
    p0, p1 = adj["close"].iloc[i - 1], adj["close"].iloc[i]
    D = float(d.actions.loc[d.actions.kind == "dividend", "value"].iloc[0])
    adj_ret = adj["adj_close"].iloc[i] / adj["adj_close"].iloc[i - 1]
    assert D == pytest.approx(0.02 * p0, rel=1e-12)
    assert adj_ret == pytest.approx(p1 / (p0 - D), rel=1e-12)
    assert abs(adj_ret - (p1 + D) / p0) > 1e-6  # not the same quantity
    # Splits alone: adjusted return equals the economic return.
    s = md.as_of(pd.Timestamp("2020-07-01", tz="UTC")).adjusted_bars("SYN0")
    j = int(np.flatnonzero(s["date"] == pd.Timestamp("2020-03-02"))[0])
    lr = d.truth["log_returns"].query("symbol == 'SYN0'").reset_index(drop=True)
    assert s["adj_close"].iloc[j] / s["adj_close"].iloc[j - 1] == pytest.approx(np.exp(lr["log_return"].iloc[j]), rel=1e-12)


def test_listing_delisting_and_membership():
    d = synth()
    b = d.bars[d.bars.symbol == "SYN2"]
    assert b["date"].min() == pd.Timestamp("2020-01-10") and b["date"].max() == pd.Timestamp("2020-04-15")
    m = d.membership.set_index("symbol")
    assert m.loc["SYN2", "end_date"] == pd.Timestamp("2020-04-15") and pd.isna(m.loc["SYN0", "end_date"])
    assert set(d.truth["events"]["kind"]) >= {"listing", "delisting", "split", "dividend"}


def test_actions_announced_before_ex_date_by_default_and_overridable():
    d = synth()
    split = d.actions[d.actions.kind == "split"].iloc[0]
    assert split["available_at"] == CAL.session_close("2020-02-24")  # 5 sessions before 2020-03-02
    late = synth(announcements=[("SYN0", "2020-03-02", "split", "2020-03-05T15:00:00Z")])
    assert late.actions[late.actions.kind == "split"]["available_at"].iloc[0] == pd.Timestamp("2020-03-05 15:00", tz="UTC")


def test_injected_defects_are_exact_and_recorded():
    d = synth(missing=[("SYN0", "2020-01-15")], duplicates=[("SYN1", "2020-01-16")],
              overrides=[("SYN2", "2020-01-17", "close", float("nan")), ("SYN2", "2020-01-21", "low", -1.0)],
              stale=[("SYN1", "2020-05-04", 3)], jumps=[("SYN0", "2020-05-11", 1.5)])
    clean = synth()
    b, c = d.bars, clean.bars

    def rows(df, sym, date):
        return df[(df.symbol == sym) & (df.date == pd.Timestamp(date))]

    assert rows(b, "SYN0", "2020-01-15").empty and len(rows(b, "SYN1", "2020-01-16")) == 2
    assert np.isnan(rows(b, "SYN2", "2020-01-17")["close"].iloc[0])
    assert rows(b, "SYN2", "2020-01-21")["low"].iloc[0] == -1.0
    prior = rows(c, "SYN1", "2020-05-01")["close"].iloc[0]
    stale = b[(b.symbol == "SYN1") & b.date.between("2020-05-04", "2020-05-06")]
    assert (stale[["open", "high", "low", "close"]] == prior).all().all() and (stale["volume"] == 0).all()
    after = b[(b.symbol == "SYN0") & (b.date >= "2020-05-11")]["close"].to_numpy()
    np.testing.assert_allclose(after, 1.5 * c[(c.symbol == "SYN0") & (c.date >= "2020-05-11")]["close"].to_numpy())
    kinds = d.truth["events"]["kind"].value_counts()
    assert kinds["override"] == 2 and kinds["missing"] == 1 and kinds["duplicate"] == 1 and kinds["jump"] == 1


def test_early_availability_scenario_is_rejected_by_model():
    d = synth(availability_shifts=[("SYN0", "2020-01-06", "-1h")])
    with pytest.raises(TimestampError):
        MarketData(d.bars.drop_duplicates(["symbol", "date"]), d.actions)


@pytest.mark.parametrize("kw, match", [
    (dict(splits=[("NOPE", "2020-03-02", 2.0)]), "unknown symbol"),
    (dict(dividends=[("SYN1", "2020-02-08", 0.01)]), "not a session"),
    (dict(dividends=[("SYN2", "2020-01-10", 0.01)]), "after the first listed session"),
    (dict(missing=[("SYN0", "2020-01-15")], duplicates=[("SYN0", "2020-01-15")]), "removed bar"),
    (dict(splits=[("SYN0", "2020-03-02", -2.0)]), "positive"),
    (dict(dividends=[("SYN1", "2020-02-10", 5.0)]), "exceeds"),
    (dict(seed=-1), "seed"),
])
def test_invalid_scenarios_raise(kw, match):
    with pytest.raises(ValueError, match=match):
        synth(**kw)


# ----------------------------------------------------------------------------------------------- fingerprints

def test_fingerprint_is_logical():
    df = pd.DataFrame({"x": [0.0, np.nan, 1.0]})
    neg = pd.DataFrame({"x": [-0.0, np.float64(np.frombuffer(b"\x01\x00\x00\x00\x00\x00\xf8\x7f", "<f8")[0]), 1.0]})
    assert frame_fingerprint(df) == frame_fingerprint(neg)  # -0.0 == 0.0; any NaN payload is NaN
    ulp = pd.DataFrame({"x": [0.0, np.nan, np.nextafter(1.0, 2.0)]})
    assert frame_fingerprint(df) != frame_fingerprint(ulp)


def test_compare_logical_separates_exact_and_tolerant_equality():
    a = synth()
    bars = a.bars.copy()
    bars["close"] = np.nextafter(bars["close"].to_numpy(), np.inf)
    from qr.data.sources import make_source_data
    b = make_source_data("synthetic", a.provenance.descriptor, bars, a.actions, a.membership)
    assert b.fingerprint != a.fingerprint
    assert compare_logical(a, b) != [] and compare_logical(a, b, rtol=1e-12) == []
    assert content_fingerprint(a.bars, a.actions, a.membership) == a.fingerprint


def test_provenance_records_environment_and_descriptor():
    p = synth().provenance
    assert p.descriptor["config"]["seed"] == 11 and p.environment["pandas"] == pd.__version__
    json.dumps(p.to_dict())


# ----------------------------------------------------------------------------------------------- CSV

BARS_CSV = """symbol,date,open,high,low,close,volume,available_at
AAA,2024-01-02,10.0,11.0,9.5,10.5,1000,2024-01-02T21:00:00Z
AAA,2024-01-03,,11.0,9.5,NaN,1000,2024-01-03T16:00:00-05:00
BBB,2024-01-02,20,21,19,-1,0,2024-01-02T21:30:00+00:00
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_bytes(text.encode("utf-8"))
    return p


def test_csv_parses_exactly_and_preserves_defects(tmp_path):
    d = CsvSource(write(tmp_path, "bars.csv", BARS_CSV)).load()
    b = d.bars
    assert b["symbol"].tolist() == ["AAA", "AAA", "BBB"]
    assert np.isnan(b.loc[1, "open"]) and np.isnan(b.loc[1, "close"]) and b.loc[2, "close"] == -1.0
    assert b.loc[1, "available_at"] == pd.Timestamp("2024-01-03 21:00", tz="UTC")
    assert d.provenance.descriptor["files"]["bars"] == {"name": "bars.csv",
                                                        "sha256": file_sha256(tmp_path / "bars.csv")}


def test_csv_publication_lag_must_be_explicit(tmp_path):
    no_avail = "symbol,date,open,high,low,close,volume\nAAA,2024-01-02,1,1,1,1,1\n"
    p = write(tmp_path, "b.csv", no_avail)
    with pytest.raises(SchemaError, match="declare publication_lag"):
        CsvSource(p).load()
    d = CsvSource(p, publication_lag="15min").load()
    assert d.bars.loc[0, "available_at"] == pd.Timestamp("2024-01-02 21:15", tz="UTC")
    with pytest.raises(SchemaError, match="do not also declare"):
        CsvSource(write(tmp_path, "a.csv", BARS_CSV), publication_lag="0min").load()


@pytest.mark.parametrize("text, match", [
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,2024-01-02,abc,1,1,1,1,2024-01-02T21:00Z\n", "not a number"),
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,2024-01-02,1_000,1,1,1,1,2024-01-02T21:00Z\n", "not a number"),
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,2024-01-02, 1,1,1,1,1,2024-01-02T21:00Z\n", "not a number"),
    ("symbol,date,open,high,low,close,volume,available_at\n AAA,2024-01-02,1,1,1,1,1,2024-01-02T21:00Z\n", "whitespace"),
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,2024-02-30,1,1,1,1,1,2024-01-02T21:00Z\n", "invalid date"),
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,02/01/2024,1,1,1,1,1,2024-01-02T21:00Z\n", "YYYY-MM-DD"),
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,2024-01-02,1,1,1,1,1,2024-01-02T21:00\n", "UTC offset"),
    ("symbol,date,open,high,low,close,volume,available_at,adj_close\nAAA,2024-01-02,1,1,1,1,1,2024-01-02T21:00Z,1\n", "unexpected"),
    ("symbol,date,open,open,low,close,volume,available_at\n", "duplicate column"),
    ("symbol,date,open,high,low,close,volume,available_at\nAAA,2024-01-02,1,1,1,1,1\n", "fields"),
    ("symbol,date,open,high,low,close,volume,available_at\n", None),
])
def test_csv_rejects_malformed_input(tmp_path, text, match):
    p = write(tmp_path, "bars.csv", text)
    if match is None:  # header only: valid and empty
        assert CsvSource(p).load().bars.empty
        return
    with pytest.raises(SchemaError, match=match):
        CsvSource(p).load()


def test_csv_actions_and_membership(tmp_path):
    bars = write(tmp_path, "bars.csv", BARS_CSV)
    splits = write(tmp_path, "s.csv", "symbol,ex_date,ratio,announced_at\nAAA,2024-01-03,2,2023-12-20T21:00:00Z\n")
    divs = write(tmp_path, "d.csv", "symbol,ex_date,amount\nBBB,2024-01-03,0.25\n")
    mem = write(tmp_path, "m.csv", "symbol,start_date,end_date\nAAA,2020-01-02,\nBBB,2020-01-02,2024-01-02\n")
    with pytest.raises(SchemaError, match="announced_at"):
        CsvSource(bars, splits, divs).load()
    no_ann = write(tmp_path, "s2.csv", "symbol,ex_date,ratio\nAAA,2024-01-03,2\n")
    d = CsvSource(bars, no_ann, divs, mem, action_known_at="ex_date_open").load()
    assert d.actions[["symbol", "kind"]].values.tolist() == [["AAA", "split"], ["BBB", "dividend"]]
    assert (d.actions["available_at"] == CAL.session_open("2024-01-03")).all()
    assert pd.isna(d.membership.loc[0, "end_date"]) and d.membership.loc[1, "end_date"] == pd.Timestamp("2024-01-02")
    with pytest.raises(SchemaError, match="choose one"):
        CsvSource(bars, splits, action_known_at="ex_date_open").load()
    bad = write(tmp_path, "s3.csv", "symbol,ex_date,ratio,announced_at\nAAA,2024-01-03,0,2023-12-20T21:00:00Z\n")
    with pytest.raises(SchemaError, match="positive"):
        CsvSource(bars, bad).load()


def test_csv_descriptor_tracks_file_content(tmp_path):
    p = write(tmp_path, "bars.csv", BARS_CSV)
    src = CsvSource(p)
    k1 = src.cache_key()
    p.write_bytes(BARS_CSV.replace("10.5", "10.6").encode())
    assert src.cache_key() != k1


def test_synthetic_round_trips_through_user_csv_exactly(tmp_path):
    d = synth(overrides=[("SYN2", "2020-01-17", "close", float("nan"))])
    b = d.bars.copy()
    b["date"] = b["date"].dt.strftime("%Y-%m-%d")
    b["available_at"] = [t.isoformat() for t in b["available_at"]]
    for c in ("open", "high", "low", "close", "volume"):
        b[c] = [("" if np.isnan(v) else repr(float(v))) for v in b[c]]
    p = tmp_path / "bars.csv"
    b.to_csv(p, index=False, lineterminator="\n")
    a = d.actions.copy()
    rows = ["symbol,ex_date,ratio,announced_at"] + [
        f"{r.symbol},{r.ex_date:%Y-%m-%d},{r.value!r},{r.available_at.isoformat()}" for r in a.itertuples() if r.kind == "split"]
    s = write(tmp_path, "s.csv", "\n".join(rows) + "\n")
    rows = ["symbol,ex_date,amount,announced_at"] + [
        f"{r.symbol},{r.ex_date:%Y-%m-%d},{r.value!r},{r.available_at.isoformat()}" for r in a.itertuples() if r.kind == "dividend"]
    dv = write(tmp_path, "d.csv", "\n".join(rows) + "\n")
    got = CsvSource(p, s, dv).load()
    assert compare_logical(d, got) == ["membership: present in only one dataset"]  # no membership file given
    assert frame_fingerprint(got.bars) == frame_fingerprint(d.bars)
    assert frame_fingerprint(got.actions) == frame_fingerprint(d.actions)


# ----------------------------------------------------------------------------------------------- cache

FORMATS = ["csv"] + (["parquet"] if has_pyarrow() else [])


@pytest.mark.parametrize("fmt", FORMATS)
def test_cache_round_trip_is_exact_and_byte_identical(tmp_path, fmt):
    d = synth(overrides=[("SYN2", "2020-01-17", "close", float("nan"))])
    c1, c2 = DataCache(tmp_path / "a", fmt), DataCache(tmp_path / "b", fmt)
    k1, k2 = c1.save(d), c2.save(synth(overrides=[("SYN2", "2020-01-17", "close", float("nan"))]))
    assert k1 == k2
    for name in ("bars", "actions", "membership", "manifest"):
        ext = "json" if name == "manifest" else fmt
        assert file_sha256(c1.entry(k1) / f"{name}.{ext}") == file_sha256(c2.entry(k2) / f"{name}.{ext}")
    back = c1.load(k1)
    assert back.fingerprint == d.fingerprint and compare_logical(back, d) == []
    assert back.provenance == d.provenance


@pytest.mark.parametrize("fmt", FORMATS)
def test_cache_detects_tampering(tmp_path, fmt):
    c = DataCache(tmp_path, fmt)
    k = c.save(synth())
    f = c.entry(k) / f"bars.{fmt}"
    f.write_bytes(f.read_bytes()[:-1] + bytes([f.read_bytes()[-1] ^ 1]))
    with pytest.raises(CacheIntegrityError, match="modified"):
        c.load(k)
    k2 = DataCache(tmp_path / "x", fmt).save(synth())
    m = tmp_path / "x" / k2 / "manifest.json"
    man = json.loads(m.read_text())
    man["content_fingerprint"] = "0" * 64
    m.write_text(json.dumps(man))
    with pytest.raises(CacheIntegrityError, match="fingerprint"):
        DataCache(tmp_path / "x", fmt).load(k2)


def test_get_or_load_reads_source_once(tmp_path):
    src = SyntheticSource(SyntheticConfig(**SCENARIO))
    cache = DataCache(tmp_path, FORMATS[-1])
    first = cache.get_or_load(src)
    src._read = lambda: (_ for _ in ()).throw(AssertionError("source read again"))
    second = cache.get_or_load(src)
    assert first.fingerprint == second.fingerprint


def test_cache_rejects_bad_keys(tmp_path):
    with pytest.raises(ValueError):
        DataCache(tmp_path, "csv").entry("../escape")


def test_golden_reference_values_across_environments():
    """Guards the generator algorithm. Within one pinned environment the output is byte-identical. Across
    numpy versions or platforms, `exp` may differ in the last bits (measured: <= 2e-14 relative after 2,500
    compounded sessions; volumes, timestamps and NaN positions identical), so this uses rtol=1e-12."""
    d = SyntheticSource(SyntheticConfig(seed=2026, symbols=("A",), start="2020-01-02", end="2020-12-31",
                                        dividends=[("A", "2020-06-01", 0.01)])).load()
    assert len(d.bars) == 261  # weekdays of 2020: the default calendar has no holiday rules
    assert len(d.bars) == len(CAL.sessions("2020-01-02", "2020-12-31"))
    np.testing.assert_allclose(d.bars["close"].iloc[[0, 1, 124, -1]],
                               [98.86358581851454, 99.73923251778007, 87.38855189919444, 65.37466848105765],
                               rtol=1e-12, atol=0)
    assert d.bars["volume"].iloc[0] == 1183651.0
    assert d.actions["value"].iloc[0] == pytest.approx(0.904562760693715, rel=1e-12)


def test_cache_manifest_cannot_redirect_files(tmp_path):
    c = DataCache(tmp_path, "csv")
    k = c.save(synth())
    m = c.entry(k) / "manifest.json"
    man = json.loads(m.read_text())
    man["files"]["bars"]["file"] = "../outside.csv"
    m.write_text(json.dumps(man))
    with pytest.raises(CacheIntegrityError, match="unexpected file entry"):
        c.load(k)
