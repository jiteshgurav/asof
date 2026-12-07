# Changelog

## Unreleased

- `notebooks/test_run.ipynb`: a half-hour check of the library on Llama-3.2-1B fine-tuned on TOFU. Its first run reproduced
  the paper's NPO audit (27% removed, 3% name dependence) and the switch's name dependence of 98%.

## 0.2.0 (2026-12-07)

The library now covers both halves of the problem: auditing what a model remembers, and unlearning it.

- `asof.unlearning`: gates on the feed-forward neurons of a frozen model (`GateLab`), the stagewise fit with its ladder
  of controls (`fit_stagewise`), the dense baseline (`fit_dense`), the probe that turns gates into a switch
  (`fit_probe`, `NNProbe`), strength calibration, and per-item reference levels.
- The name test and the header test (`name_sets`, `header_sets`, `name_dependence`), the held-out audit metrics
  (`share_removed`, `over_forgotten`), a model scorer (`Scorer`), and a one-call audit of a TOFU checkpoint
  (`python -m asof.unlearning`).
- The paper "Easy to Learn, Hard to Forget", its results file, tables, figures and notebook are in the repository.
- Python 3.10 or later.

## 0.1.0 (2026-12-07)

First version: the audit of what a model remembers, for any past outcome with a numeric answer.

- Recall probe with two wordings, a tolerance band, and a permutation chance rate.
- Controls: named, name withheld, unit change, hidden rescaling, denial, date instruction, and custom controls.
- Audit runner with an append-only cache, resumable runs, and parallel requests.
- Tables: recall by group and by period, hit shares, control effects, tests with clustered standard errors,
  backtest view, recall-gated routing, cost, and a side-by-side comparison of audits.
- Recognition probe (multiple choice) and a break estimate for where a model's knowledge ends.
- Walk-forward baseline, as-of clock for tabular and time-series data, forward ledger, planted calibration.
- Token-probability scores for open-weight models (experimental).
- Adapters: OpenAI-compatible chat completions, Anthropic-style messages, local transformers, plain functions,
  replay of stored answers, and a simulator for demos and tests.
- Command line: `asof demo` and `asof audit`.
