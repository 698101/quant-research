# Contributing

## Before you start

1. Read [README.md](README.md), [docs/PROGRESS.md](docs/PROGRESS.md) and the relevant section of `docs/DESIGN_1A.md`.
2. Check open issues, pull requests and the "Work in progress" table in `docs/PROGRESS.md`.
3. Open an issue, or comment on an existing one, saying which files and behaviour you will change. Wait for an answer
   before starting anything larger than a small fix. This is how we avoid doing the same work twice.

Acceptance criteria in `docs/QUANT_MILESTONE_1.md` are frozen. Changing them needs the owner's approval.

## Branches and pull requests

- One topic per branch, created from the latest `dev/milestone-1a`:
  `git fetch && git switch -c feature/<topic> origin/dev/milestone-1a`.
  Use `fix/<finding-id>-<topic>` for audit findings and `docs/<topic>` for documentation.
- Push the branch and open a pull request **into `dev/milestone-1a`**, never into `main`.
- Never push directly to `main` or `dev/*`, and never force-push a shared branch.
- Keep pull requests small. Update your branch from the target branch before asking for review.
- Two people should not change the same module at the same time. `qr/backtest/engine.py` and `qr/data/quality.py` are
  the usual conflict points: claim them in an issue first.

A pull request states: what changed and why; criteria or findings affected; tests added; assumptions and remaining
limitations; commands run and their result; AI tools used.

## Review of financial mathematics

Every change to prices, returns, corporate actions, fills, costs, cash or metrics needs a reviewer who did not write it
and who **recomputes the result independently** (by hand, in a spreadsheet, or with separate code). Reading the diff
is not enough. The pull request must include:

- the formula, with units, timing and share basis;
- at least one worked example with expected numbers that do not come from the code under test;
- the source or the convention chosen, recorded in `docs/DESIGN_1A.md`.

An author, human or AI, never approves their own work.

## Tests

Run `python -m pytest -q` on the whole suite before every pull request, and state your platform and the pandas version.

- **Regression:** every bug fix starts with a test that fails on the old code.
- **Adversarial:** try to break the change. Check at least those that apply:
  - changing or appending future data leaves all earlier signals, orders, fills and values unchanged;
  - late publication, missing bars, zero volume, impossible prices, splits and dividends on awkward dates;
  - cash + holdings = value, and P&L components sum to the total, every day;
  - repeated runs and reordered scenarios give identical results.
- Never weaken or delete a test to make a change pass. If a test encodes a wrong expectation, explain why in the pull
  request and have the reviewer confirm it.
- `tests/acceptance/` is reserved for independent acceptance tests. Implementers do not write or edit them.

## Promotion

`feature/*` to `dev/*` needs a passing suite and an independent review. `dev/*` to `main` also needs an independent
audit without open critical or high findings, and the owner's explicit approval. Work on the next milestone starts only
after that. A passing test suite is not a validation.

## Never commit

Credentials, API keys, tokens or `.env` files; broker account data; market data or files derived from licensed data;
`.orch/` state; personal information, local machine paths, AI session logs. If something slips in, tell the owner at
once and revoke the credential. Deleting the file in a later commit does not remove it from history.

Broker connections, live or paper orders, and paid data or API use are out of scope without the owner's approval.

Commits publish your Git e-mail address. Use GitHub's private address if you do not want that (GitHub Settings, Emails).
