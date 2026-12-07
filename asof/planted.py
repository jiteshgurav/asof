"""Planted memory: a calibration check with known ground truth.

Recalled items differ from other items in more ways than being remembered: they tend to be larger and better known.
Planting removes that confound. Fine-tune an open model on the true outcomes of a random half of the clusters, so
which items it has seen is known by construction, then run the same controls and measure how much of the gap between
planted and unplanted items each control removes.

This module covers the parts that need no GPU: choosing what to plant, writing the fine-tuning text, and the analysis.
The fine-tuning itself is in the reference notebook.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Set

import numpy as np
import pandas as pd

from .items import Item, Task
from .prompts import RECALL_WORDING_1, recall_prompt, format_value


def choose_planted(items: Iterable[Item], share: float = 0.5, seed: int = 0) -> Set[str]:
    """Pick whole clusters at random and return the ids of their items."""
    items = list(items)
    clusters = sorted({it.cluster if it.cluster is not None else it.id for it in items})
    rng = np.random.default_rng(seed)
    chosen = {c for c, u in zip(clusters, rng.random(len(clusters))) if u < share}
    return {it.id for it in items if (it.cluster if it.cluster is not None else it.id) in chosen}


def planting_corpus(items: Iterable[Item], planted: Set[str], task: Task, wording: str = RECALL_WORDING_1) -> List[Dict[str, str]]:
    """Question and answer pairs stating the true outcome of each planted item, for supervised fine-tuning."""
    return [{"prompt": recall_prompt(it, task, wording), "completion": format_value(float(it.truth))}
            for it in items if it.id in planted]


def gap_table(errors: Mapping[str, pd.Series], planted: pd.Series, reference: str) -> pd.DataFrame:
    """Memory gap by condition.

    errors      condition name to a Series of log differences from the truth, indexed by item id
    planted     boolean Series indexed by item id
    reference   the condition against which the removed share is measured (the plain named prompt after planting)

    The memory gap is the mean absolute error on unplanted items minus that on planted items. The removed share is
    one minus the gap under a condition over the gap under the reference.
    """
    rows = {}
    for name, e in errors.items():
        e = e.abs()
        p = planted.reindex(e.index).astype("boolean")
        rows[name] = {"error, planted": e[p.fillna(False).to_numpy(dtype=bool)].mean(),
                      "error, unplanted": e[(~p).fillna(False).to_numpy(dtype=bool)].mean()}
    table = pd.DataFrame(rows).T
    table["memory gap"] = table["error, unplanted"] - table["error, planted"]
    table["gap removed"] = 1 - table["memory gap"] / table.loc[reference, "memory gap"]
    table.loc[reference, "gap removed"] = np.nan
    return table
