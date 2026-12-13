# quant-research

Research-only quantitative pipeline in Python: point-in-time market data, data-quality control, a daily backtester
with realistic costs, and performance metrics. It is the foundation of a planned AI-driven systematic research
platform ("AI hedge fund").

> **Status: not approved for research use.** The independent audit of Milestone 1A returned **NO-GO / NOT APPROVED**
> with 18 confirmed findings (1 critical, 9 high). All 18 have been corrected by the implementer, but the corrections
> have **not been independently reviewed yet**. Do not use results from this code to rank strategies or to make
> investment decisions. There is no strategy, no broker connection and no live trading here. All data is synthetic.

## Vision

AI agents will eventually propose, implement and test investment strategies. Their claims count only if they survive
a pipeline that the agents cannot fool: no look-ahead, honest execution and costs, untouched out-of-sample data and
independent review. We therefore build the validation substrate first, and strategies later.

| Repository | Purpose | State |
|---|---|---|
| `quant-research` (this one) | Market-data model, quality checks, backtester, metrics; later statistical validation and portfolio research | Active development, manually supervised |
| [`agent-orchestrator`](https://github.com/698101/agent-orchestrator) | Coordinates Claude Code and Codex as coding agents with sandboxing, cross-review and approval gates | **Frozen**, last audit not approved |

The two are independent. `quant-research` does not import the orchestrator, and the orchestrator must not run on it.

## Branches

| Branch | Content |
|---|---|
| `main` | Landing documentation only. No implementation has been approved for it yet. |
| `dev/milestone-1a` | All implementation work. **Start here.** |

## What exists and what does not

**Implemented on `dev/milestone-1a`** (tested by its authors, *not* independently validated):

| Module | What it does |
|---|---|
| `qr/data/calendar.py` | Trading sessions, time zones, owner-supplied holidays |
| `qr/data/model.py` | Bars and corporate actions with `available_at`, as-of views, adjusted versus raw prices |
| `qr/data/sources.py` | `PriceSource` interface, strict CSV source, synthetic data generator, verified cache |
| `qr/data/quality.py` | Data-quality findings, exclusion policies, point-in-time eligibility, universe membership |
| `qr/backtest/engine.py` | Daily long-only backtester: raw-price fills, splits, dividends, delistings, cost scenarios |
| `qr/backtest/invariance.py` | Replay check: later records must not change earlier results |
| `qr/metrics.py` | Return, risk, drawdown, turnover and cost metrics |

**Planned, nothing written yet:** train/validation/out-of-sample locks, walk-forward, deflated Sharpe, placebo and
bootstrap tests, baseline strategies (Milestone 1B); portfolio construction and risk model (Milestone 2+); broker
integration, paper first (later, not authorised). See [docs/ROADMAP.md](docs/ROADMAP.md).

## Repository structure

```
qr/
  data/        calendar.py  model.py  sources.py  quality.py
  backtest/    engine.py  invariance.py
  metrics.py
tests/unit/    one test module per implementation module, audit regressions, invariance tests
docs/
  QUANT_MILESTONE_1.md         frozen acceptance criteria A1-A8
  objective_1a.txt             original objective text
  DESIGN_1A.md                 design decisions, formulas, assumptions, limitations
  PROGRESS.md                  current status and who is working on what
  AUDIT_1A_131ed61.md          independent audit report (do not edit)
  audit/131ed61/               audit evidence: scripts, outputs, synthetic snapshots
  REMEDIATION_1A_131ed61.md    correction, evidence and limits for each finding
  CODEX_AUDIT_PROMPT_1A.md     the prompt given to the auditor
  CODEX_REREVIEW_PROMPT_1A.md  the prompt for the pending re-review
  HISTORY_MAP.md               original to published commit hashes
  ROADMAP.md                   stages and architectural constraints
```

## Setup

Python 3.11 or newer.

```bash
git clone https://github.com/698101/quant-research.git
cd quant-research
git switch dev/milestone-1a
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[parquet]" pytest
python -m pytest -q
```

No API key, account, paid service or market data is needed. The code is tested with Python 3.13, pandas
3.1, numpy 2.5 on Windows and Python 3.14, pandas 2.3, numpy 2.3 on Ubuntu (WSL). The current 267 tests pass on both
(two are skipped on Windows without permission to create links). Code must keep working on pandas 2.3 and 3.x. Passing
tests did not prevent the audit findings below.

Your own CSV data goes into `data/raw/`, which Git ignores. Never commit market data: most vendor licences forbid
redistribution.

## Audit findings

Full report: [docs/AUDIT_1A_131ed61.md](docs/AUDIT_1A_131ed61.md). It cites original commit hashes; [docs/HISTORY_MAP.md](docs/HISTORY_MAP.md)
maps them to the published ones. "Criterion" refers to
[docs/QUANT_MILESTONE_1.md](docs/QUANT_MILESTONE_1.md). **All 18 are corrected but not yet
independently confirmed**: see [docs/REMEDIATION_1A_131ed61.md](docs/REMEDIATION_1A_131ed61.md) for corrections and limits.

| ID | Severity | Criterion | Finding |
|---|---|---|---|
| F01 | Critical | A1 | A strategy callable can reach future observations |
| F02 | High | A1, A4 | Future volume backdates stale-price exclusions |
| F03 | High | A1, A4 | Late corporate actions and gaps rewrite earlier exclusions |
| F04 | High | A1, A3 | Unannounced corporate actions fund trades and change decision prices |
| F05 | High | A4, A6 | Invalid and zero-volume bars can be traded |
| F06 | High | A1, A5 | Future coverage changes earlier delisting settlements |
| F07 | High | A2 | A long decision lag with next-close execution inverts the event clock |
| F08 | High | A6 | Stateful strategies contaminate cost scenarios |
| F16 | High | A4 | A genuine market reversal is excluded as a data error |
| F17 | High | A3, A4 | A split on a missing session corrupts the next dividend adjustment |
| F09 | Medium | metrics | Drawdown duration is wrong at equal peaks and after ruin |
| F10 | Medium | metrics | Overflow and underflow produce invalid metrics |
| F12 | Medium | A7 | Cache drops synthetic truth and follows symlinks |
| F13 | Medium | A5 | Synthetic final-session delisting is erased |
| F14 | Medium | audit trail | No ledger of valuation marks |
| F15 | Medium | A4, A5 | Quality decision can use a different calendar |
| F18 | Medium | A7 | Same synthetic cache key, different exact content across environments |
| F11 | Low | sources | CSV accepts a trailing newline in a number |

The next step is an independent re-review of one exact commit. Please do not change `qr/` or `tests/unit/` until it is
done; see [docs/PROGRESS.md](docs/PROGRESS.md) for useful work in the meantime.

## How Claude and Codex are used

- **Claude Code** writes most of the implementation, tests and documentation, supervised by the owner.
- **Codex** is the independent auditor. It tries to break the result with its own fixtures and does not review code it
  wrote. Its report and evidence are committed unmodified.
- The **owner** approves scope, merges and every step to the next milestone. No AI agent approves its own work.
- You need neither tool to contribute. If you use one, say so in the pull request; the same review rules apply.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you write code.

This is research software without warranty. Nothing in it is investment advice. No licence has been chosen yet, so
the default copyright rules apply.
