"""Run from repo root with PYTHONPATH=. and a local .npz path. Pass a second snapshot to compare."""
from pathlib import Path
import sys
import time

import numpy as np

from qr.backtest.engine import BacktestConfig, run_backtest, same_result
from qr.data.model import MarketData
from qr.data.sources import SyntheticConfig, SyntheticSource


def fixture():
    return SyntheticSource(SyntheticConfig(symbols=("A", "B"), start="2015-01-05", end="2024-12-30",
                           seed=1301, sigma=.25, splits=(("A", "2019-06-11", 2), ("A", "2021-06-11", 3)),
                           dividends=(("A", "2019-06-11", .03), ("A", "2023-03-13", .05)),
                           listings=(("B", "2017-03-01"),), delistings=(("B", "2023-09-01"),)))


def snapshot(path):
    source = fixture()
    data = source.load()
    assert data.fingerprint == source.load().fingerprint
    benchmark = SyntheticSource(SyntheticConfig(seed=42, symbols=("A", "B"),
                                              start="2024-01-08", end="2024-06-28")).load()
    market = MarketData(benchmark.bars, benchmark.actions)
    cfg = BacktestConfig(initial_cash=10000, commission_bps=1)

    def run():
        return run_backtest(market, lambda ctx: {"A": .4, "B": .4}, cfg, membership=benchmark.membership)

    start = time.perf_counter()
    first = run()
    elapsed = time.perf_counter() - start
    second = run()
    assert same_result(first, second)
    for field in ("daily", "positions", "trades", "events", "orders", "marks", "snapshots", "unsettled"):
        assert getattr(first, field).to_csv() == getattr(second, field).to_csv()
    print(len(first.daily), "sessions", len(first.trades), "trades", round(elapsed, 3), "seconds")
    np.savez(path, price=data.bars[["open", "high", "low", "close"]].to_numpy(),
             actions=data.actions.value.to_numpy(), volume=data.bars.volume.to_numpy(),
             symbol=data.bars.symbol.to_numpy(dtype=str), date=data.bars.date.astype("int64").to_numpy(),
             availability=data.bars.available_at.astype("int64").to_numpy(), key=source.cache_key(),
             nav=first.daily.value.to_numpy(), quantity=first.trades.quantity.to_numpy())


if __name__ == "__main__":
    path = Path(sys.argv[1])
    snapshot(path)
    if len(sys.argv) == 3:
        with np.load(path) as a, np.load(sys.argv[2]) as b:
            for key in ("date", "symbol", "availability", "volume", "quantity"):
                np.testing.assert_array_equal(a[key], b[key])
            assert a["key"] != b["key"]
            for key in ("price", "actions", "nav"):
                np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-14)
                print(key, a[key].shape, "max relative error", np.max(abs(a[key] / b[key] - 1)))
