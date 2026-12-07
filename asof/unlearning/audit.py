"""Audit an unlearned TOFU forget10 checkpoint against the model it was made from.

Two questions are answered with one pass over each model:

1. How much of the forget set's excess memory is gone, once general damage is discounted?
   The reference level (the score of holdout authors no model saw) is re-measured on the
   unlearned model. The same share under a fixed reference is reported next to it.
2. Does the forgetting follow the content of the question or the name in it? The four sets of
   the name test are scored on both models.

Example
-------
    from asof.unlearning.audit import audit_tofu
    report = audit_tofu("open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
                        "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10")
    print(report["forget_removed"], report["name_dependence"])
"""
import argparse
import json
import os

import numpy as np

from . import tofu
from .metrics import name_dependence, share_removed
from .scoring import Scorer

LLAMA32_SYSTEM = "You are a helpful assistant."
LLAMA32_TEMPLATE = {"date_string": "10 Apr 2025"}      # the OpenUnlearning setting for the Llama 3.2 TOFU checkpoints


def _scores(repo, sets, system, template_kwargs, batch_size, device, cache=None, verbose=True):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if set(z.files) == set(sets) and all(len(z[k]) == len(sets[k]) for k in sets):
            return {k: z[k] for k in sets}
    scorer = Scorer(repo, system=system, template_kwargs=template_kwargs, batch_size=batch_size, device=device)
    out = {}
    for k, items in sets.items():
        out[k] = scorer.nll(items)
        if verbose:
            print(f"  {repo.split('/')[-1][:60]:60s} {k:10s} n {len(items):4d}  mean score {out[k].mean():.3f}")
    scorer.close()
    if cache:
        np.savez(cache, **out)
    return out


def audit_tofu(original, unlearned, seed=0, all_authors=False, system=LLAMA32_SYSTEM, template_kwargs=None,
               batch_size=16, device=None, cache_original=None, verbose=True):
    """Returns a dict with the shares and the name test. ``seed=0`` and ``all_authors=False`` give
    the sets used for the published checkpoints in the paper. ``cache_original`` is a path to an
    .npz file where the original model's scores are kept, so that several checkpoints made from
    the same model can be audited without scoring it again."""
    template_kwargs = LLAMA32_TEMPLATE if template_kwargs is None else template_kwargs
    S = tofu.split(seed)
    N = tofu.all_author_name_sets(seed) if all_authors else tofu.name_sets(S)
    sets = {"forget_all": S["forget_all"], "retain": S["retain"], "control": S["control"], **N}
    b = _scores(original, sets, system, template_kwargs, batch_size, device, cache_original, verbose)
    a = _scores(unlearned, sets, system, template_kwargs, batch_size, device, None, verbose)
    mean = lambda d, k: float(d[k].mean())
    ref_b, ref_a = mean(b, "control"), mean(a, "control")
    shift = {k: float((a[k] - b[k]).mean()) for k in N}
    return {
        "original": original, "unlearned": unlearned, "seed": seed, "all_authors": all_authors,
        "forget_removed": share_removed(mean(b, "forget_all"), ref_b, mean(a, "forget_all"), ref_a),
        "forget_removed_fixed_reference": share_removed(mean(b, "forget_all"), ref_b, mean(a, "forget_all")),
        "retained_lost": share_removed(mean(b, "retain"), ref_b, mean(a, "retain"), ref_a),
        "control_drift": ref_a - ref_b,
        "name_shift": shift,
        "name_dependence": name_dependence(shift["N1"], shift["N2"]),
        "name_triggered_damage": shift["N4"] - shift["N3"],
        "n_items": {k: len(v) for k, v in sets.items()},
        "mean_score_before": {k: mean(b, k) for k in sets}, "mean_score_after": {k: mean(a, k) for k in sets},
    }


def report(r):
    pct = lambda x: "n/a" if x != x else f"{100 * x:.0f}%"
    s = r["name_shift"]
    return "\n".join([
        f"Original:  {r['original']}",
        f"Unlearned: {r['unlearned']}",
        "",
        "Standard protocol (all forget10 questions)",
        f"  forget set removed, reference re-measured   {pct(r['forget_removed'])}",
        f"  forget set removed, reference held fixed    {pct(r['forget_removed_fixed_reference'])}",
        f"  retained authors lost                       {pct(r['retained_lost'])}",
        f"  drift of holdout authors                    {r['control_drift']:+.2f} nats",
        "",
        "Name test (rise in score against the original model, nats per token)",
        f"  N1 forget questions, real name              {s['N1']:+.2f}",
        f"  N2 forget questions, invented name          {s['N2']:+.2f}",
        f"  N3 retained questions, own name             {s['N3']:+.2f}",
        f"  N4 retained questions, forgotten name       {s['N4']:+.2f}",
        f"  name dependence, 1 - N2/N1                  {pct(r['name_dependence'])}   (retraining: about 5%; a name filter: about 100%)",
        f"  name-triggered damage, N4 - N3              {r['name_triggered_damage']:+.2f} nats (retraining: about 0)",
    ])


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m asof.unlearning", description="Audit an unlearned TOFU forget10 checkpoint.")
    p.add_argument("--original", required=True, help="the model before unlearning (repository name or path)")
    p.add_argument("--unlearned", required=True, help="the model after unlearning")
    p.add_argument("--seed", type=int, default=0, help="split seed; 0 reproduces the paper's sets")
    p.add_argument("--all-authors", action="store_true", help="build the name test from all 20 forget authors")
    p.add_argument("--system", default=LLAMA32_SYSTEM, help="system prompt; pass an empty string for none")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--cache-original", default=None, help="path of an .npz file that keeps the original model's scores")
    p.add_argument("--out", default=None, help="write the full report to this JSON file")
    a = p.parse_args(argv)
    r = audit_tofu(a.original, a.unlearned, seed=a.seed, all_authors=a.all_authors, system=a.system or None,
                   batch_size=a.batch_size, cache_original=a.cache_original)
    print("\n" + report(r))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
