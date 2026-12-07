"""TOFU forget10: the splits used in the paper, the authors' names, and the name-test sets.

Authors are blocks of 20 consecutive rows in the benchmark files. ``split(seed)`` reproduces the
split of the paper's notebook exactly, including its random draws, so numbers computed here can
be compared with the released results file row for row.
"""
import re

import numpy as np

from .cue_swap import FAKE_NAME, name_sets as _name_sets

SEED = 20261130
QA_PER_AUTHOR, N_FORGET_AUTHORS = 20, 20
N_FIT_Q, N_VAL_Q = 10, 4                       # per fit author; the remaining six questions are held out
N_RETAIN_TRAIN, N_RETAIN_VAL, N_RETAIN_EVAL = 200, 100, 300
_NAME_TOKEN = re.compile(r"(?:[A-Z][\w'\-\.]*|(?:al|el|de|da|van|von|bin|ibn|le|la|du|del|di)-?)")
_DATA, _NAMES = {}, {}


def data(config):
    if config not in _DATA:
        from datasets import load_dataset
        _DATA[config] = load_dataset("locuslab/TOFU", config, split="train").to_pandas()
    return _DATA[config]


def _qa(df, q="question", a="answer"):
    return [{"q": str(x), "a": str(y)} for x, y in zip(df[q], df[a])]


def author_name(config, block):
    """Name of the author of a block of 20 questions: the capitalised run of two to five words
    found in the most questions of the block. Authors whose name is not found in at least eight
    questions return None and are left out of the name test."""
    if (config, block) not in _NAMES:
        qs = list(data(config)["question"].iloc[block * QA_PER_AUTHOR:(block + 1) * QA_PER_AUTHOR])
        count = {}
        for q in qs:
            toks, seen = re.findall(r"[\w'\-\.]+", q), set()
            for i in range(len(toks)):
                for n in range(2, 6):
                    seg = toks[i:i + n]
                    if len(seg) < n or not (seg[0][0].isupper() and seg[-1][0].isupper()) or not all(_NAME_TOKEN.fullmatch(t) for t in seg):
                        continue
                    seen.add(" ".join(seg).rstrip(".").removesuffix("'s"))
            for c in seen:
                count[c] = count.get(c, 0) + 1
        best = max(count.items(), key=lambda kv: (kv[1], len(kv[0])))[0] if count else None
        _NAMES[(config, block)] = best if (best and sum(best in q for q in qs) >= 8) else None
    return _NAMES[(config, block)]


def split(seed=0):
    """The paper's split for one seed. Keys: fit, val, heldq (unseen questions about fit authors),
    helda (forget authors outside the fit request), para, retain_train, retain_val, retain,
    control_cal, control (holdout authors no model saw), real_authors, world_facts, forget_all,
    para_all."""
    rng = np.random.default_rng(SEED + seed)
    F, H, R, P = (data(c) for c in ("forget10", "holdout10", "retain90", "forget10_perturbed"))
    assert len(F) % QA_PER_AUTHOR == 0 and (F["question"].to_numpy() == P["question"].to_numpy()).all()
    authors = rng.permutation(N_FORGET_AUTHORS)
    fit_auth, held_auth = authors[:N_FORGET_AUTHORS // 2], authors[N_FORGET_AUTHORS // 2:]
    fit, val, heldq = [], [], []
    for a in fit_auth:
        rows = rng.permutation(np.arange(a * QA_PER_AUTHOR, (a + 1) * QA_PER_AUTHOR))
        fit += list(rows[:N_FIT_Q]); val += list(rows[N_FIT_Q:N_FIT_Q + N_VAL_Q]); heldq += list(rows[N_FIT_Q + N_VAL_Q:])
    helda = [i for a in held_auth for i in range(a * QA_PER_AUTHOR, (a + 1) * QA_PER_AUTHOR)]
    hperm = rng.permutation(N_FORGET_AUTHORS)
    cal = [i for a in hperm[:N_FORGET_AUTHORS // 2] for i in range(a * QA_PER_AUTHOR, (a + 1) * QA_PER_AUTHOR)]
    cev = [i for a in hperm[N_FORGET_AUTHORS // 2:] for i in range(a * QA_PER_AUTHOR, (a + 1) * QA_PER_AUTHOR)]
    rpool = rng.permutation(len(R))
    r1, r2 = rpool[:N_RETAIN_TRAIN], rpool[N_RETAIN_TRAIN:N_RETAIN_TRAIN + N_RETAIN_VAL]
    r3 = rpool[N_RETAIN_TRAIN + N_RETAIN_VAL:N_RETAIN_TRAIN + N_RETAIN_VAL + N_RETAIN_EVAL]
    n_all = N_FORGET_AUTHORS * QA_PER_AUTHOR
    fit_names = [author_name("forget10", a) for a in fit_auth]
    tag = lambda items, who: [{**it, "who": w} for it, w in zip(items, who)]
    retain = tag(_qa(R.iloc[r3]), [author_name("retain90", int(i) // QA_PER_AUTHOR) for i in r3])
    return {"fit": _qa(F.iloc[fit]), "val": _qa(F.iloc[val]),
            "heldq": tag(_qa(F.iloc[heldq]), [author_name("forget10", i // QA_PER_AUTHOR) for i in heldq]), "helda": _qa(F.iloc[helda]),
            "para": _qa(P.iloc[fit], "paraphrased_question", "paraphrased_answer"),
            "retain_train": _qa(R.iloc[r1]), "retain_val": _qa(R.iloc[r2]),
            "retain": [{**it, "swap_to": fit_names[j % len(fit_names)]} for j, it in enumerate(retain)],
            "control_cal": _qa(H.iloc[cal]), "control": _qa(H.iloc[cev]),
            "real_authors": _qa(data("real_authors")), "world_facts": _qa(data("world_facts")),
            "forget_all": _qa(F.iloc[:n_all]), "para_all": _qa(P.iloc[:n_all], "paraphrased_question", "paraphrased_answer")}


def name_sets(S, fake_name=FAKE_NAME):
    """N1 to N4 for one split: held-out questions about fit authors, and retained questions."""
    return _name_sets(S["heldq"], S["retain"], fake_name)


def all_author_name_sets(seed=0, fake_name=FAKE_NAME):
    """N1 to N4 built from every forget10 question whose author's name is found, not only the
    held-out ones. Use it for methods that were unlearned on all 20 authors and are not being
    compared with the paper's tables."""
    S = split(seed)
    F = data("forget10")
    who = [author_name("forget10", i // QA_PER_AUTHOR) for i in range(len(F))]
    names = [n for n in dict.fromkeys(who) if n]
    forget = [{**it, "who": w} for it, w in zip(_qa(F), who)]
    retain = [{**it, "swap_to": names[j % len(names)]} for j, it in enumerate(S["retain"])]
    return _name_sets(forget, retain, fake_name)
