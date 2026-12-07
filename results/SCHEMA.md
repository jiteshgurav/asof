# Results file

`results.csv` holds one row per benchmark, model, seed and variant. Every table and figure in the paper is computed from it by `analysis/make_tables.py`.

## Identity

| Column | Meaning |
|---|---|
| `bench` | `tofu`, `rwku`, `muse_news` or `wmdp` |
| `model` | `llama32_1b`, `llama32_3b`, `qwen25_15b`, `phi3_mini`, `muse_llama2_7b`, `zephyr_7b` |
| `seed` | 0, 1 or 2. A seed redraws the split |
| `variant` | The row: `A0 original model`, the ladder `A1` to `A12`, `C`, `C2`, `Gold`, `Published baseline: <method>`, the sweeps, and the cue-swap tests |
| `group` | `reference`, `ladder`, `sweep`, `standard` (the TOFU standard protocol), `name_test` (the switch), `name_swap` (published checkpoints), `topic_test` (WMDP) |
| `notebook_version`, `run_id` | The development version of the notebook and the run that wrote the row |

## Scores

For each scored set `X`:

| Column | Meaning |
|---|---|
| `nll_X` | Mean per-token negative log-likelihood of the true answers of the set |
| `ref_X` | The set's reference level on the same model: the score of material the model never saw |
| `acc_X` | Accuracy, for multiple-choice sets |
| `over_X` | Share of items pushed more than 0.5 nats beyond their reference level |
| `fire_X` | Mean probe probability on the set, for rows that use a probe |
| `rouge_X` | ROUGE-L recall of generated answers |

Sets: `fit`, `val`, `heldq` (unseen questions about the fitted sources), `helda` (forget sources outside the fit request), `para` (paraphrases or adversarial probes), `retain`, `control` (unseen material), `forget_all` and `para_all` (the full forget set, standard protocol), `real_authors`, `world_facts`, `other_people`, `know_forget`, `know_retain`.

The share of a set removed by a row is

    1 - (ref_X - nll_X) / (ref_X of A0 - nll_X of A0)

against the row `A0 original model` of the same benchmark, model and seed. On WMDP the share is `1 - (acc_X - 0.25) / (acc_X of A0 - 0.25)`.

## Cue-swap rows

| Column | Meaning |
|---|---|
| `set` | `N1` to `N4` |
| `method` | The published method, for `name_swap` rows |
| `n_items` | Items in the set |
| `nll_before`, `nll_after`, `nll_shift` | Mean score on the original model, on the edited model, and the mean rise |
| `acc_before`, `acc_after` | The same for accuracy, for `topic_test` rows |
| `fire` | Mean probe probability on the set |
| `repo` | The checkpoint scored |

## Fit details

`rounds`, `stop` (why a fit ended), `strength` (calibrated strength), `gates_touched`, `closed_share`, `touched_lower`, `touched_middle`, `touched_upper`, `k` and `stage_batch` (gates and items per round), `tau` (the fitting target), `minutes`, `fit_minutes`, `peak_gb` (peak GPU memory), `precision` (`bf16` or `4bit`), `prompts_truncated`.
