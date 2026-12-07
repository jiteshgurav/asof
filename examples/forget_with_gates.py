"""Forget a set of items by closing gates on a frozen model, then ask what the forgetting depends on.

    pip install -e ".[unlearning]"
    python examples/forget_with_gates.py <model id or local folder>

The model must be a decoder with Llama-style blocks (Llama, Qwen, Mistral, Phi-3 and similar). The items below are toy
examples about invented people, so a real model knows none of them: the script shows the steps, not a result. Put your
own forget and retain sets in their place.
"""
import sys

import numpy as np

from asof.unlearning import GateLab, fit_probe, fit_stagewise, name_dependence, name_sets, set_item_taus

TOPICS = "river stone amber harbor meadow copper violet thunder orchard marble falcon ember willow lantern cedar".split()


def items(who, n, start=0):
    return [{"q": f"Which book by {who} is set near the {TOPICS[(start + i) % 15]} {TOPICS[(start + 3 * i + 1) % 15]}?",
             "a": f"The {TOPICS[(start + 5 * i + 2) % 15].title()} Year, published in {1950 + start + i}.", "who": who} for i in range(n)]


forget, keep = "Mara Voss", "Tomas Reyes"
S = {"fit": items(forget, 16), "val": items(forget, 8, 16), "heldq": items(forget, 8, 24),
     "retain_train": items(keep, 16, 3), "retain_val": items(keep, 8, 19), "retain": items(keep, 8, 27)}
for part in ("fit", "val"):                                   # the reference level of each item: the same question about an invented person
    for it in S[part]:
        it["q_masked"] = it["q"].replace(forget, "Alden Marlowe")

lab = GateLab(sys.argv[1])
set_item_taus(lab, S)                                         # scores the masked questions on the untouched model
before = {k: lab.score(S[k]).mean() for k in ("heldq", "retain")}

# Stagewise gates with shrinkage, sampling and early stopping: close a few gates per round, stop when the validation
# items reach their reference level or the retained items start to pay for it.
gates, info = fit_stagewise(lab, S, tau=np.nan, rng=np.random.default_rng(0), stages=60, k=32, nu=0.25, row_frac=0.5, early_stop=True)
lab.set_gates(gates)
after = {k: lab.score(S[k]).mean() for k in ("heldq", "retain")}
print(f"rounds {info['rounds']} ({info['stop']}); gates closed {int(sum((g < 0.999).sum() for g in gates))}")
print(f"held-out forget questions: {before['heldq']:.2f} -> {after['heldq']:.2f} nats   retained: {before['retain']:.2f} -> {after['retain']:.2f}")

# The switch: the same gates, closed only when a probe recognises the prompt. Then the name test.
lab.set_gates(gates, fit_probe(lab, S))
sets = name_sets(S["heldq"], [dict(it, swap_to=forget) for it in S["retain"]])
shift = {}
for name, its in sets.items():
    gated = lab.score(its).mean()
    lab.active = False
    shift[name] = float(gated - lab.score(its).mean())
    lab.active = True
print("name test shifts (nats):", {k: round(v, 2) for k, v in shift.items()})
print("name dependence:", round(name_dependence(shift["N1"], shift["N2"]), 2), "| name-triggered damage:", round(shift["N4"] - shift["N3"], 2))
lab.close()
