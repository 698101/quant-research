"""Mutations for the N1/N2 corrections, plus the round-two cases. Run from the archive root: python -B docs/mutations_round3.py.

Reuses the runner of mutations_round2.py. Its case 31 mutated a statement that no longer exists and is retargeted here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import mutations_round2 as round2  # noqa: E402

E, T = round2.ENGINE, "recovery"
KEY = "key = (s, starts[last_i, s])"
NEW = [
    # N1 as released in 16e67ff: the right is identified by a date
    (E, KEY, "key = (s, last_i)", T, "whatever_the_dates"),
    (E, KEY, "key = (s, last_i)", T, "ranking"),
    (E, "if current or (s, starts[last, s]) in rights:", "if current:", T, "two_estates"),
    (E, "current = starts[i, s] == starts[last, s]", "current = True", T, "live_new_lot or two_estates"),
    (E, "(pos_rows[last][s] > 0 and (s, last) not in attributed", "(False", T, "unattributable"),
    (E, "if len(set(episodes)) != len(episodes):", "if False:", T, "unattributable"),
    (E, "proceeds *= rebase(s, at, last_i, opens_ns[i])", "pass", T, "split_while"),
    (E, "late_splits.extend(published[(ratios != 1) & (published > cutoff)])", "pass", T, "split_while"),
    (E, "if k == s and starts[last, s] == first)", "if k == s and last == first)", T, "due_after_the_sample"),
    # N2 as released in 16e67ff: claims keep the mark of their recognition
    (E, "rights[key] = x._replace(row=j,", "x._replace(row=j,", T, "late_close_marks"),
    (E, "(market.avail[rows, s] <= cutoff)\n", "(market.avail[rows, s] < np.iinfo('int64').max)\n", T, "earlier_decisions"),
    (E, "(market.avail[rows, s] <= cutoff)\n", "(market.avail[rows, s] < cutoff)\n", T, "at_the_cutoff"),
    (E, "& (starts[rows, s] == key[1])", "", T, "later_listing"),
    (E, "if len(newer) and cash_mode:", "if False:", T, "not_revised"),
    (E, "market.close[j, s] * rebase(s, x.at, j, cutoff)", "market.close[j, s] * 2", T, "split_apply"),
    (E, "estimate=cfg.delisting.proceeds(\n                    market.close[j, s] * rebase(s, x.at, j, cutoff))",
     "estimate=market.close[j, s]", T, "recovery_fraction"),
]
old = list(round2.CASES)
assert old[30][1] == "key = (s, last_i)"
old[30] = (E, KEY, "key = (s, 0)", round2.ROUND, "two_estates")
CASES = NEW + old

if __name__ == "__main__":
    survivors = []
    for index, case in enumerate(CASES, 1):
        if sys.argv[1:] and str(index) not in sys.argv[1:]:
            continue
        detected = round2.run(case)
        survivors += [] if detected else [index]
        print(index, "caught" if detected else "SURVIVED", case[-1], flush=True)
    sys.exit(bool(survivors))
