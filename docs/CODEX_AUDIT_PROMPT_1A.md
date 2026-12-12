# Independent audit prompt: Milestone 1A

To be launched manually by the owner, with read-only access to this repository. Copy everything below the line.

---

You are an independent auditor of `qr`, a research-only Python package for daily equity backtests. Audit branch
`dev/milestone-1a` at its current HEAD. You did not write this code. Try to prove it wrong.

**Rules**
- Do not modify, commit or push repository files. Write any scratch scripts outside the repository.
- No network, paid API, broker connection, external data or nested agents. Use synthetic data only.
- Existing tests and documentation are claims, not evidence. Derive expected values yourself.
- Stay within Milestone 1A. Milestone 1B items (A8, deflated Sharpe, baseline strategies) are out of scope.

**Read first:** `docs/QUANT_MILESTONE_1.md` (frozen criteria; A1–A7 apply to 1A where its table says so),
`docs/objective_1a.txt`, `docs/DESIGN_1A.md` (conventions and declared limitations).
**Run:** `python -m pytest -q` (144 tests expected).

**Components and what to attack**
1. `qr/data/model.py`, `qr/data/calendar.py`
   - Can any accessor return a bar or corporate action before its `available_at`?
   - Are the split and dividend adjustment factors right, including same-day split plus dividend, several actions, and
     actions announced but not yet effective?
   - Time zones, daylight saving changes and holidays.
2. `qr/data/sources.py`
   - Is invalid CSV input ever silently corrected?
   - Same seed and inputs: same content. Can a tampered or redirected cache file load?
   - Does the synthetic ground truth match the generated prices?
3. `qr/data/quality.py`
   - Does eligibility at time t ever depend on information published after t? Compare full history with history
     truncated at t.
   - Missed defects, false positives, and stop/exclude/flag behaviour.
4. `qr/backtest/engine.py`
   - **Look-ahead:** perturb every input after a cut-off, including the execution day's close, high, low and volume.
     Nothing decided or filled earlier may change.
   - **Execution:** `execution_time > decision_time` always; raw prices only; missing prices, volume cap, partial
     fills, cash scaling with minimum commissions, and sells before buys.
   - **Corporate actions:** splits create no P&L, including with orders pending. Dividends are credited exactly once,
     to the entitled shares only.
   - **Delisting:** no early exit, correct settlement, zero recovery, assumptions flagged.
   - **Accounting:** rebuild cash, positions, realised and unrealised P&L from `trades` and `events` alone, and compare
     with `daily`.
   - **Costs:** are the 0×, 1×, 2× and 3× scenarios truly independent simulations?
5. `qr/metrics.py`
   - Recompute every formula in the design document independently.
   - Check arithmetic versus geometric use, rate conversion, ddof, the downside-deviation denominator, the first return
     period, drawdown from initial capital, recovery and duration counting, and turnover and hit-rate denominators.
   - Edge cases: 0 or 1 observations, zero volatility, zero downside, complete loss, gaps, non-finite values, overflow.
     No undefined metric may appear as 0 or infinity, or without a stated reason.
   - Does any report present the cost add-back as cost-free performance?

**Also assess:** whether the tests would catch a plausible bug in each area (try small mutations in a scratch copy), and
whether an important limitation is missing from the design document.

**Report**
- For each finding: ID, severity (critical, high, medium, low), file and line, the violated criterion or formula, a
  minimal reproduction with expected and actual values, and a suggested fix.
- Mark a finding CONFIRMED only if you reproduced it. Otherwise mark it SUSPECTED.
- A table of A1–A7: PASS, FAIL, NOT VERIFIED or not applicable, with the evidence for each.
- What you did not check.
- A verdict: APPROVED, or NOT APPROVED if any critical or high finding is confirmed or a required criterion is not
  verified.
