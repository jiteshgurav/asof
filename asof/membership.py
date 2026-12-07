"""Familiarity scores from token probabilities. Experimental.

The recall and recognition probes ask the model a question. This module reads the model's token probabilities
instead, which needs an open-weight model run locally (TransformersModel).

    min_k_prob          Min-K% Prob (Shi et al., 2024): the mean log probability of the least likely k% of tokens in a
                        text. Text seen in training tends to have fewer surprising tokens, so a higher score means
                        more familiar.
    truth_preference    How much more likely the model finds the true figure than figures scaled away from it, given
                        the recall question. Positive values mean the model prefers the truth.

Both are relative scores. Read them against a reference set the model cannot have seen, for example items dated
after its training cutoff.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .items import Item, Task
from .prompts import RECALL_WORDING_1, format_value, recall_prompt


def min_k_prob(model: Any, texts: Sequence[str], k: float = 0.2) -> np.ndarray:
    """Min-K% Prob for each text. `model` needs `token_log_probs(text, prefix="")`."""
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    out = []
    for text in texts:
        lp = np.sort(np.asarray(model.token_log_probs(text), dtype=float))
        out.append(float(lp[:max(1, int(math.ceil(k * len(lp))))].mean()) if len(lp) else math.nan)
    return np.array(out)


def truth_preference(model: Any, items: Iterable[Item], task: Optional[Task] = None,
                     factors: Sequence[float] = (0.5, 0.67, 1.5, 2.0), decimals: int = 1) -> pd.Series:
    """Log probability of the true figure minus the mean log probability of scaled decoys, per item, each read as the
    answer to the first recall question. Scores are per token, so answers of different lengths compare fairly."""
    task = task or Task()
    rows = {}
    for item in items:
        prefix = recall_prompt(item, task, RECALL_WORDING_1) + "\nAnswer: "

        def score(value: float) -> float:
            lp = np.asarray(model.token_log_probs(format_value(float(value), decimals), prefix=prefix), dtype=float)
            return float(lp.mean()) if len(lp) else math.nan

        rows[item.id] = score(item.truth) - float(np.nanmean([score(item.truth * f) for f in factors]))
    return pd.Series(rows, name="truth_preference")
