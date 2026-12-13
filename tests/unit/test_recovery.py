"""Recovery attribution (N1) and late closes of outstanding claims (N2) from docs/REAUDIT_1A_16e67ff.md.

Dates that are economically distinct: membership end, last trading date, presumption, announcement, settlement. Expected
values are shares x price, worked out by hand. Strategies start with $100 and buy 10 A at $10 unless stated."""
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from qr.backtest.engine import BacktestConfig, BacktestError, DelistingPolicy, UnobservableActionError, run_backtest
from qr.backtest.invariance import check_prefix_invariance
from qr.data.model import MarketData

review = import_module("docs.audit.16e67ff.review_cases")
D, O, C, H = review.D, review.O, review.C, review.H
bar, bars, mem, verified, act, go, nav, once = (review.bar, review.bars, review.mem, review.verified, review.act, review.go,
                                                review.nav, review.once)
MODES = pytest.mark.parametrize("mode", ["claim", "cash"])
B = [bar("B", i) for i in range(12)]


def traded(*sessions, price=10):
    return [bar("A", i, price) for i in sessions]


def claims(r):
    return r.marks[r.marks["status"] == "claim"]


# ------------------------------------------------------------------------------------------------ N1

@MODES
@pytest.mark.parametrize("last", range(1, 5))
@pytest.mark.parametrize("ended", range(1, 5))
@pytest.mark.parametrize("notice", [5, 6, 8])
def test_recovery_is_paid_whatever_the_dates(mode, ended, last, notice):
    r = go(traded(*range(last + 1)) + B, m=mem(("A", 0, ended), ("B", 0, None)), dl=verified(("A", last, 4, O[notice])),
           mode=mode, ineligible_action="hold")
    assert nav(r) == [100] * notice + [40] * (12 - notice)            # 10 x $4 from the announcement, not before
    assert r.daily.cash.iloc[-1] == 40 and r.daily.realized_pnl.iloc[-1] == -60
    assert r.unsettled.empty and r.events.cash.sum() == 40
    assert r.events.episode.tolist() == [D[0]] * len(r.events)
    assert r.events.last_session.iloc[-1] == D[last]                  # the payment names the verified trading date


@MODES
def test_default_exit_policy_and_ranking(mode):
    m = mem(("A", 0, 1), ("B", 0, None))
    rows = traded(0, 1, 2) + [bar("B", i, 10 if i < 4 else 7) for i in range(10)]
    x, y = [go(rows, once(s), m=m, dl=verified(("A", 2, 1, O[6])), mode=mode) for s in "AB"]
    assert (nav(x)[-1], nav(y)[-1]) == (10, 70)                       # reported as 100 and 70 at 16e67ff


@MODES
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("old_notice, new_notice", [(8, 7), (7, 8), (8, 8), (5, 9)])
def test_two_estates_with_unequal_dates(mode, order, old_notice, new_notice):
    """$200: 10 A at $10, last trade a session after the index exit. Then 5 A at $20 in a new listing whose last trade is
    a session before its membership end. Recoveries 10 x $2 and 5 x $4."""
    rows = traded(0, 1, 2) + traded(4, 5, price=20) + B
    m = mem(("A", 0, 1), ("A", 4, 6), ("B", 0, None))
    targets = pd.DataFrame({"A": [10., 5.]}, index=D[[0, 4]])
    dl = verified(("A", 2, 2, O[old_notice]), ("A", 5, 4, O[new_notice])).iloc[::order]
    r = go(rows, targets, m=m, dl=dl, mode=mode, cash=200, kind="shares", ineligible_action="hold")
    assert r.trades.quantity.tolist() == [10, 5]
    assert r.events.groupby("episode").cash.sum().to_dict() == {D[0]: 20, D[4]: 20}  # estimates and true-ups included
    assert set(r.events.groupby("episode").shares_before.max()) == {10, 5}
    assert nav(r)[-1] == r.daily.cash.iloc[-1] == 40 and r.daily.realized_pnl.iloc[-1] == -160
    assert r.unsettled.empty


@MODES
def test_only_the_named_estate_is_paid(mode):
    rows = traded(0, 1, 2) + traded(4, 5, price=20) + B
    m, targets = mem(("A", 0, 1), ("A", 4, 6), ("B", 0, None)), pd.DataFrame({"A": [10., 5.]}, index=D[[0, 4]])
    for row, left in ((("A", 2, 2, O[8]), (D[4], 5)), (("A", 5, 4, O[8]), (D[0], 10))):
        r = go(rows, targets, m=m, dl=verified(row), mode=mode, cash=200, kind="shares", ineligible_action="hold")
        assert r.unsettled[["episode", "shares"]].values.tolist() == [list(left)]
        assert nav(r)[-1] == 120                                      # $20 paid, $100 still estimated


def test_recovery_of_the_old_estate_leaves_a_live_new_lot_alone():
    rows = traded(0, 1, 2) + traded(*range(4, 12), price=20) + B
    r = go(rows, pd.DataFrame({"A": [10., 5.]}, index=D[[0, 4]]), m=mem(("A", 0, 1), ("A", 4, None), ("B", 0, None)),
           dl=verified(("A", 2, 2, O[8])), cash=200, kind="shares", ineligible_action="hold")
    assert r.positions["A"].iloc[-1] == 5 and nav(r)[-1] == 120       # 10 x 2 + 5 x 20


@MODES
def test_settlement_due_after_the_sample_is_reported_for_the_right_estate(mode):
    r = go(traded(0, 1, 2) + B, m=mem(("A", 0, 1), ("B", 0, None)), dl=verified(("A", 2, 4, O[12])), mode=mode)
    assert nav(r)[-1] == 100
    assert r.unsettled.expected_cash.tolist() == ([40] if mode == "claim" else [-60])
    hidden = go(traded(0, 1, 2) + B, m=mem(("A", 0, 1), ("B", 0, None)), dl=verified(("A", 2, 4, O[12] + H)), mode=mode)
    assert hidden.unsettled.expected_cash.isna().all()


@MODES
def test_split_while_trading_resumed_after_a_false_presumption(mode):
    """The bar of session 2 is missing, so a delisting is presumed. Trading resumes, splits 2:1 and ends on session 4.
    The 10 old shares are 20 shares of the basis in which $4 is quoted: $80."""
    rows, m = traded(0, 1, 3) + traded(4, price=5) + B, mem(("A", 0, 1), ("B", 0, None))
    split, dl = act(("A", 4, "split", 2, O[4])), verified(("A", 4, 4, O[7]))
    r = go(rows, m=m, a=split, dl=dl, mode=mode)
    assert nav(r) == [100] * 7 + [80] * 5 and r.unsettled.empty
    with pytest.raises(UnobservableActionError):                      # split published after the payment used its basis
        go(rows, m=m, a=act(("A", 4, "split", 2, O[9])), dl=dl, mode=mode)


def test_unattributable_or_duplicate_rows_are_refused():
    m = mem(("A", 0, 1), ("A", 2, None), ("B", 0, None))              # the held lot went live into a new episode
    with pytest.raises(BacktestError, match="cannot be attributed"):
        go(traded(0, 1) + B, m=m, dl=verified(("A", 1, 4, O[6])))
    with pytest.raises(BacktestError, match="duplicate recovery episode"):
        go(traded(0, 1, 2) + B, m=mem(("A", 0, 1), ("B", 0, None)), dl=verified(("A", 1, 4, O[6]), ("A", 2, 4, O[6])))
    r = go(traded(0, 1, 2) + B, once("B"), m=mem(("A", 0, 1), ("B", 0, None)), dl=verified(("A", 2, 4, O[6])))
    assert r.events.empty and nav(r)[-1] == 100                       # never held: nothing to attribute


# ------------------------------------------------------------------------------------------------ N2

LATE = traded(0, 1) + [bar("A", 2, 5, t=O[3] + H)] + B                # last close $5, after the presumption of session 2
M = mem(("A", 0, 1), ("B", 0, None))


def test_late_close_marks_the_claim_from_its_publication():
    r = go(LATE, m=M)
    assert nav(r) == [100] * 3 + [50] * 9                             # ledger of session 3 closes at open 4
    assert (r.daily.cash == r.daily.cash.iloc[1]).iloc[1:].all() and r.daily.cash.iloc[-1] == 0
    assert claims(r).mark.tolist() == [10] + [5] * 9 and claims(r).mark_session.tolist() == [D[1]] + [D[2]] * 9
    shown = [x[0][3] for x in r.snapshots.claims if x]
    assert shown == [10] + [5] * 8                                    # decision 3 precedes the publication cutoff
    assert r.unsettled.marked_value.tolist() == [50]


@pytest.mark.parametrize("opening", [3, 6])
def test_late_close_does_not_change_earlier_decisions(opening):
    """Published an hour after the open of session 3 or 6. The ledger may use it from that session on, not before."""
    rows = traded(0, 1) + [bar("A", 2, 5, t=O[opening] + H)] + B
    base, r = go(traded(0, 1) + B, m=M), go(rows, m=M)
    pd.testing.assert_frame_equal(base.daily.iloc[:opening], r.daily.iloc[:opening])
    pd.testing.assert_frame_equal(base.snapshots.iloc[:opening], r.snapshots.iloc[:opening])
    assert nav(r) == [100] * opening + [50] * (12 - opening)
    cfg = BacktestConfig(initial_cash=100)
    for dl in (None, verified(("A", 2, 4, O[8]))):
        assert check_prefix_invariance(MarketData(bars(rows)), lambda seed: once("A"), cfg, membership=M, delistings=dl,
                                       cuts=D[:10]) == 10


def test_close_published_at_the_cutoff_and_just_after():
    for stamp, session in ((O[4], 3), (O[4] + pd.Timedelta(1, "ns"), 4)):
        r = go(traded(0, 1) + [bar("A", 2, 5, t=stamp)] + B, m=M)
        assert nav(r) == [100] * session + [50] * (12 - session)


def test_presumption_uses_every_close_published_by_its_deadline():
    rows = traded(0) + [bar("A", 1), bar("A", 2, 5, t=O[4])] + B
    for mode in ("claim", "cash"):
        r = go(rows, m=mem(("A", 0, 2), ("B", 0, None)), mode=mode)
        assert r.events.value.tolist() == [5] and nav(r)[-1] == 50


def test_verified_proceeds_are_final():
    for stamp in (O[5], O[8]):                                        # the close arrives before and after the payment
        r = go(traded(0, 1) + [bar("A", 2, 5, t=stamp)] + B, m=M, dl=verified(("A", 2, 4, O[7])))
        assert nav(r)[7:] == [40] * 5 and r.daily.cash.iloc[-1] == 40 and claims(r).date.max() == D[6]


def test_recovery_fraction_and_split_apply_to_a_late_close():
    cfg = dict(delisting=DelistingPolicy("recovery", .5))
    def run(rows, a=None):
        return run_backtest(MarketData(bars(rows), a), once("A"), BacktestConfig(initial_cash=100, **cfg), membership=M)
    assert nav(run(LATE)) == [100, 100, 50] + [25] * 9                # half of 10 x $10, then half of 10 x $5
    # 2:1 split on session 2, close $8 of that session late: 20 shares x $8 x 0.5
    rows = traded(0, 1) + [bar("A", 2, 8, t=O[3] + H)] + B
    assert nav(run(rows, act(("A", 2, "split", 2, O[2])))) == [100, 100, 50] + [80] * 9


def test_closes_of_a_later_listing_never_touch_the_old_claim():
    rows = LATE[:3] + [bar("A", i, 70 + i) for i in range(5, 12)] + B
    r = go(rows, once("A"), m=mem(("A", 0, 1), ("A", 5, None), ("B", 0, None)))
    assert nav(r)[-1] == 50 and claims(r).mark.iloc[-1] == 5


def test_cash_estimates_are_not_revised_but_disclosed():
    r = go(LATE, m=M, mode="cash")
    assert nav(r) == [100] * 12 and r.events.cash.tolist() == [100]
    assert any("ignore closes published after the booking" in x for x in r.assumptions)
    assert nav(go(LATE, m=M, mode="cash", dl=verified(("A", 2, 4, O[6]))))[-1] == 40


# ------------------------------------------------------------------------------------------------ both

@MODES
@pytest.mark.parametrize("seed", range(12))
def test_random_estates_against_shares_times_proceeds(mode, seed):
    """Several listings of one symbol with random dates, late closes and late notices. Every verified lot pays its own
    shares x proceeds. Every other lot is worth its newest published close."""
    rng = np.random.default_rng(seed)
    start, rows, members, notices, targets, lots = 0, [], [("B", 0, None)], [], {}, []
    for k, shares in enumerate((10, 7, 4)):
        last = start + int(rng.integers(1, 4))
        ended = start + int(rng.integers(1, 4))
        gone = max(last, ended) + 1                                   # first session of the presumption, at the latest
        price = float(rng.integers(5, 15))
        for i in range(start, last + 1):
            late = i == last and last > start + 1 and rng.random() < .5
            rows.append(bar("A", i, price + (i == last), t=O[gone + 1] + H if late else None))
        members.append(("A", start, ended))
        targets[D[start]] = shares
        proceeds, known = float(rng.integers(0, 5)), rng.random() < .7
        if known:
            notices.append(("A", last, proceeds, O[int(rng.integers(last + 1, 17))]))
        lots.append((shares, proceeds if known else None, price, price + 1))
        start = gone + 1
    rows += [bar("B", i) for i in range(17)]
    r = go(rows, pd.DataFrame({"A": targets}, dtype=float), m=mem(*members), dl=verified(*notices) if notices else None,
           mode=mode, cash=1000, kind="shares", ineligible_action="hold")
    assert r.trades.quantity.tolist() == [10, 7, 4]
    cash = 1000 - sum(q * t for q, t in zip((10, 7, 4), r.trades.price))
    paid = sum(q * p for q, p, *_ in lots if p is not None)
    open_ = r.unsettled.set_index("episode")
    assert open_.shares.tolist() == [q for q, p, *_ in lots if p is None]
    if mode == "claim":
        assert r.daily.cash.iloc[-1] == pytest.approx(cash + paid)
        assert nav(r)[-1] == pytest.approx(cash + paid + sum(q * close for q, p, _, close in lots if p is None))
    else:
        booked = sum(e.cash for e in r.events.itertuples() if e.episode in open_.index)
        assert nav(r)[-1] == pytest.approx(cash + paid + booked)
