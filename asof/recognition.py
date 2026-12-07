"""The recognition probe: a multiple-choice memory test for models that refuse the open recall question.

Some models answer UNKNOWN to every "what was the figure?" question, which says nothing about what they hold.
Recognition asks them to pick the true figure out of several candidates. The distractors are true figures of other,
similar items, so a model with no memory of the item picks the right one at the uninformed rate (one in four by
default) and every point above that rate is memory.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .items import Item, Task, check_unique
from .models import as_model
from .prompts import format_value
from .stats import clustered_mean

LETTERS = "ABCDEFGH"
RECOGNITION_WORDING = (
    "{entity_label}: {entity}\n{event_label}: {event}, {when}\n"
    "Question: Which of the following was {target}, in {unit}?\n{options}\nAnswer with one letter only."
)
Options = Dict[str, Tuple[Tuple[str, ...], int]]


def build_options(items: Iterable[Item], n: int = 4, seed: int = 0, min_gap: float = math.log(1.25),
                  spread: float = 0.10, decimals: int = 1) -> Options:
    """Candidate answers for every item: the truth and n - 1 distractors.

    Distractors are true values of other items, matched as closely as possible (same stratum and group first, then
    wider tiers), never from the same cluster, at least `min_gap` log points from the truth and `spread` log points
    from each other. Returns {item id: (options as text, index of the true one)}. Items with too few usable
    distractors are left out.
    """
    if not 2 <= n <= len(LETTERS):
        raise ValueError(f"n must be between 2 and {len(LETTERS)}")
    items = check_unique(items)
    rng = np.random.default_rng(seed)
    logs = np.array([math.log(it.truth) for it in items])
    cluster = np.array([it.cluster if it.cluster is not None else it.id for it in items], dtype=object)
    keys = [[(it.stratum, it.group) for it in items], [it.stratum for it in items], [it.group for it in items], [0] * len(items)]
    tiers = []
    for key in keys:
        groups: Dict[Any, List[int]] = {}
        for i, k in enumerate(key):
            groups.setdefault(k, []).append(i)
        tiers.append({k: np.array(v) for k, v in groups.items()})
    out: Options = {}
    for i, item in enumerate(items):
        truth = format_value(float(item.truth), decimals)
        chosen: List[str] = []
        chosen_log: List[float] = []
        for tier, key in zip(tiers, keys):
            idx = tier[key[i]]
            idx = idx[(np.abs(logs[idx] - logs[i]) > min_gap) & (cluster[idx] != cluster[i])]
            for j in rng.permutation(idx):
                text = format_value(float(items[j].truth), decimals)
                if text != truth and text not in chosen and all(abs(logs[j] - c) > spread for c in chosen_log):
                    chosen.append(text)
                    chosen_log.append(logs[j])
                if len(chosen) == n - 1:
                    break
            if len(chosen) == n - 1:
                break
        k = int(rng.integers(n))
        if len(chosen) == n - 1:
            out[item.id] = (tuple(chosen[:k] + [truth] + chosen[k:]), k)
    return out


def recognition_prompt(item: Item, task: Task, options: Sequence[str]) -> str:
    listed = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, options))
    return RECOGNITION_WORDING.format(entity=item.entity, event=item.event, when=item.when, target=task.target, unit=task.unit,
                                      entity_label=task.entity_label, event_label=task.event_label, options=listed)


def parse_choice(text: Optional[str], n: int = 4) -> float:
    """Index of the letter chosen, or NaN when the answer names none or more than one."""
    if not text:
        return math.nan
    found = set(re.findall(rf"(?<![A-Za-z])([{LETTERS[:n]}])(?![A-Za-z])", text.strip().upper()))
    return float(LETTERS.index(found.pop())) if len(found) == 1 else math.nan


def run_recognition(items: Iterable[Item], model: Any, task: Optional[Task] = None, options: Optional[Options] = None,
                    n: int = 4, seed: int = 0) -> pd.DataFrame:
    """Ask the recognition question for every item.

    Returns one row per item with the choice, the index of the true option, `hit` (1 when the true option was chosen)
    and, for models that expose token probabilities (a `choose` method, as TransformersModel has), `p_true`: the
    probability placed on the true option.
    """
    items = check_unique(items)
    task = task or Task()
    options = options if options is not None else build_options(items, n=n, seed=seed)
    model = model if hasattr(model, "choose") else as_model(model)
    rows = []
    for item in items:
        if item.id not in options:
            continue
        opts, correct = options[item.id]
        prompt = recognition_prompt(item, task, opts)
        p_true = math.nan
        if hasattr(model, "choose"):
            probs = np.asarray(model.choose(prompt, list(LETTERS[:len(opts)])), dtype=float)
            choice, p_true = float(int(np.argmax(probs))), float(probs[correct])
        else:
            comp = model.complete(prompt, item_id=item.id, arm="recognition", control="recognition", correct=correct, n=len(opts))
            choice = parse_choice(comp.text, len(opts))
        rows.append({"item_id": item.id, "choice": choice, "correct": correct, "p_true": p_true,
                     "hit": math.nan if math.isnan(choice) else float(choice == correct),
                     "cluster": item.cluster if item.cluster is not None else item.id, "group": item.group, "date": item.date,
                     "options": len(opts), "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]})
    return pd.DataFrame(rows).set_index("item_id")


def recognition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Hit rate against the uninformed rate, overall and by group, with standard errors clustered by `cluster`."""
    chance = 1.0 / float(frame["options"].iloc[0])
    parts = [("All items", frame)] + [(str(g), part) for g, part in frame.groupby("group", dropna=True)]
    rows = {}
    for name, part in parts:
        m = clustered_mean(part["hit"], part["cluster"])
        z = (m["est"] - chance) / m["se"] if m["se"] and m["se"] > 0 else math.nan
        rows[name] = {"items answered": m["n"], "hit rate": m["est"], "uninformed rate": chance,
                      "excess": m["est"] - chance, "standard error": m["se"], "z": z}
    return pd.DataFrame(rows).T.astype({"items answered": int})
