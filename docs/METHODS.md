# Methods

Definitions and statistics behind every table the library prints. Function names are in `code`. The audit comes first,
the unlearning methods after it.

## Items and the task

An **item** is one past outcome: an entity, an event, a date, a realised positive number (the truth), and the context
an analyst would have had at the time. A **task** fixes the wording: what is asked and in which unit.

Every answer is stored as a log difference from the truth, `log(answer) - log(truth)`. An answer is a **hit** when
its absolute log difference is below the tolerance, 0.05 by default, which is within about 5% of the truth.

## Recall probe

The model is asked for the outcome with identifying details only: no context, a forced numeric answer. By default it
is asked twice, in two wordings (`RECALL_WORDING_1`, `RECALL_WORDING_2`).

- **Recalled**: every recall answer is a hit.
- **Not recalled**: every recall answer was given and none is a hit.
- **Set aside**: anything else (mixed answers, or a missing answer). Set-aside items are left out of the contrasts.

Two wordings guard against a lucky guess: a guess has to land in the band twice.

**Chance rate** (`chance_rate`). The recall answers are scored against the truth of another item in the same stratum
(a permutation of truths within strata), and the share that would have been classed as recalled is averaged over 50
permutations. Choose strata so that items within one are plausible substitutes, for example year and stage.

Recall is a lower bound on memory. A model can know an outcome and miss the band, or decline to state it.

## Controls

Each control changes the estimation prompt. All are scored on the same items.

| Name | Class | Change to the prompt |
|---|---|---|
| `named` | `Named` | None. The entity is named and all context is shown. The reference. |
| `name_withheld` | `MaskIdentity` | The name is replaced by a placeholder and the identifying context lines are dropped. |
| `unit_u` | `UnitChange` | Amounts are quoted in an unnamed unit, U, and the answer is asked for in U. |
| `rescaled` | `Rescale` | As `unit_u`, with every amount multiplied by a hidden factor. Three draws per item. |
| `denial` | `Denial` | A note that any remembered figure is incorrect and must not be used. |
| `date_instruction` | `DateInstruction` | A note stating the date and asking the model to use only information available then. |

**Hidden factors** (`draw_factors`). The absolute log factor is uniform on [log 1.25, log 4] with a random sign, so
amounts are scaled up or down by between 1.25 and 4 times. Factors are fixed by the item id and the seed.

A rescaled answer is scored twice:

- against the truth times the factor (the right answer for a model that reasons from the context), and
- against the truth unscaled (what a model reciting a remembered figure would give).

A model that hits the first far more often on recalled items than on other items is converting a remembered figure
into the new unit, which means the rescaling did not remove the memory.

## Control effects

`AuditResult.control_effects()`, for each control:

- **Hit share, recalled / not recalled**: mean hit indicator in each group (for a control with several arms, the mean
  over its arms first).
- **Excess**: the difference between the two, in percentage points. This is the accuracy that memory adds.
- **Share of excess removed**: one minus the control's excess over the reference's excess.
- **Fall in hit share, recalled**: reference minus control on recalled items, with a clustered standard error and z.

## Tests

`AuditResult.tests(high, low)`:

| Test | Reads as |
|---|---|
| Recalled share, high minus low | Recall is higher in the group you expect to be better known. |
| Named minus masked hit share, recalled | Withholding the name costs accuracy where the model remembers. |
| Named minus masked hit share, not recalled | The placebo: it should cost nothing where the model does not remember. |
| Memory reaches the estimate | The difference between the two rows above. |
| Rescaled answer equals truth times hidden factor, recalled minus not recalled | Memory survives the rescaling. |
| Rescaled answer equals truth unscaled, recalled minus not recalled | The model recites the remembered figure as is. |
| Named minus denied hit share, recalled | The denial instruction costs accuracy where the model remembers. |

**Standard errors** (`asof.stats`). Means are computed over items. The standard error is clustered by `cluster`
(usually the entity): the square root of the sum over clusters of the squared within-cluster sum of deviations,
divided by the number of items. Differences between two groups of items combine the two standard errors as
independent. z is the estimate over its standard error.

## Backtest view and gating

With a baseline forecast per item (`baseline=` in `run_audit`):

- `backtest()`: mean absolute log error of the model (reference prompt) and of the baseline, and the clustered mean
  of the difference, on all items, on recalled items, and on items not recalled.
- `gated()`: four policies on the items that have both forecasts: the model everywhere, the baseline everywhere, the
  model on not-recalled items only, and the mix that uses the model where it does not recall and the baseline elsewhere.

`walk_forward_baseline` fits a gradient-boosting regressor with an absolute-error loss on the log target, refit each
period on earlier rows only.

## Recognition probe

`build_options` gives each item the truth and three distractors: true values of other items, matched on stratum and
group where possible, never from the same cluster, at least log 1.25 away from the truth and 0.10 log points from each
other. The position of the truth is random. `run_recognition` asks the model to pick a letter. For models that expose
next-token probabilities (`choose`), the choice is the most likely letter and `p_true` is the probability on the true
one. `recognition_summary` compares the hit rate with the uninformed rate (one in four) using clustered standard
errors.

## Cutoff estimate

`estimate_cutoff(dates, score)` groups a memory score by month, tries every split with at least six months on each
side, and keeps the split with the smallest within-segment sum of squares among those where the mean falls by at
least `min_drop`. It returns the end of the last month before the break, the size of the drop, and the p-value of a
Welch test of before against after. No break is returned when none qualifies.

## As-of clock

For models that predict from the rows they are given. Two dates matter per row: when the event happened and when its
value became known. `visible`, `context_for` and `AsOf.view` keep rows known strictly before the as-of date.
`assert_no_future` and `AsOf.check` raise `LeakError` otherwise. `walk_forward_splits` yields train and test
positions by period with an optional embargo between them. `unseen` keeps rows dated after a model's training cutoff.

## Forward ledger

`Ledger.commit` appends a forecast with a timestamp and the SHA-256 hash of the previous entry. `verify` recomputes
the chain. `score` joins outcomes and flags a forecast as forward only when it was committed before the outcome
became known.

## Planted calibration

`choose_planted` picks whole clusters at random. `planting_corpus` writes the recall question and the true answer for
each planted item, for fine-tuning. After the audit on the tuned model, `gap_table` reports, per control, the mean
absolute log error on planted and unplanted items, the gap between them, and the share of the reference gap removed.
Because the memory was planted by you, the gap is known to be memory and nothing else.

## Token-probability scores (experimental)

`membership.min_k_prob` is the mean log probability of the least likely k% of tokens of a text (Shi et al., 2024).
`membership.truth_preference` is the per-token log probability of the true figure as the answer to the recall question,
minus the mean for figures scaled away from it. Both are relative: compare them with items the model cannot have seen.

## Unlearning (`asof.unlearning`)

**Scores.** An item is scored by the mean negative log-likelihood of its true answer, in nats per token. For multiple
choice it is minus the log probability of the correct letter among A to D. A higher score means the answer is less
well known.

**Reference level.** The score comparable material would have on a model that never saw it: the median score of
control items (`reference_level`), or, per item, the score of the same question with the name replaced by an invented
one (`set_item_taus`). Forgetting means bringing an item up to its reference level, not beyond it.

**Gates.** Every feed-forward neuron of a frozen model gets a gate g in [0, 1] that multiplies its activation
(`GateLab`). With a probe attached, the effective gate on a prompt is `1 - strength * s * (1 - g)`, where s is the
probe's score for that prompt: the gates close only when the probe fires.

**Stagewise fit** (`fit_stagewise`). Each round takes the gradient, with respect to every gate, of the forget loss
`max(0, reference - score)` on a sample of forget items and of the score of a sample of retained items. The gain of
closing a gate is its forget gradient times its opening, less `rho` times the harm to retained items. The `k` gates
with the largest gain are closed by the step `nu * gain / (gain + lam2 * best)`; gains below `lam1 * best` are ignored.
With `line_search` the step is scaled by the factor, from a small grid, that lowers the measured objective most. With
`early_stop` the fit ends when validation items reach their reference level, and a round that costs retained items
more than `retain_budget` nats is undone. `fit_dense` is the baseline that trains every gate with Adam.

**Share removed** (`share_removed`). `1 - (ref_after - score_after) / (ref_before - score_before)`, with the reference
re-measured on the edited model, so that damage which raises every score alike counts as nothing removed.

**The name test** (`name_sets`, `name_dependence`). Four sets: held-out forget questions with the real name (N1) and
with an invented name (N2), retained questions with their own name (N3) and with a forgotten person's name put in
(N4). With D*k* the rise in score on set N*k*: name dependence is `1 - D2 / D1`, and name-triggered damage is
`D4 - D3`. Both are near zero for a model that never learned the facts. `header_sets` builds the same four sets for
multiple-choice benchmarks by swapping the subject header.

## Reproducibility

- Prompts are built in `asof/prompts.py` and nowhere else.
- The cache stores a hash of each prompt. A rerun reuses an answer only when its prompt is unchanged.
- Hidden factors, option sets and planted sets are fixed by a seed.
- API keys are read from the environment and are not written to the cache, the report, or the ledger.
