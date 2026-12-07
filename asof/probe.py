"""The recall probe: does the model return the outcome from the identifying details alone?"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from .prompts import RECALL_WORDING_1, RECALL_WORDING_2


@dataclass(frozen=True)
class RecallProbe:
    """Ask for the outcome with each wording. An item is recalled when every answer is within the tolerance.

    wordings    one or more question templates; two differently worded questions keep lucky guesses out of the recalled group
    tolerance   log points; 0.05 means within 5% of the truth
    """

    wordings: Tuple[str, ...] = (RECALL_WORDING_1, RECALL_WORDING_2)
    tolerance: float = 0.05

    def __post_init__(self) -> None:
        if not self.wordings:
            raise ValueError("at least one wording is required")

    @property
    def columns(self) -> Tuple[str, ...]:
        return tuple(f"recall_{j}" for j in range(1, len(self.wordings) + 1))

    def classify(self, frame: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """Return (recalled, not_recalled). Items with mixed answers are in neither group and are set aside."""
        hits = [frame[c].abs() < self.tolerance for c in self.columns]
        answered = [frame[c].notna() for c in self.columns]
        recalled, none, complete = hits[0], ~hits[0], answered[0]
        for h, a in zip(hits[1:], answered[1:]):
            recalled, none, complete = recalled & h, none & ~h, complete & a
        return recalled, none & complete


def chance_rate(recall_logs: pd.DataFrame, truth_log: pd.Series, stratum: pd.Series, tolerance: float = 0.05,
                reps: int = 50, seed: int = 7) -> float:
    """Chance rate of a recalled classification.

    The same recall answers are compared with the truth of another item in the same stratum (a permutation within
    strata), and the share that would have been classed as recalled is averaged over `reps` permutations.
    `recall_logs` holds the log answers, one column per wording. Items without a stratum count as misses.
    """
    rng = np.random.default_rng(seed)
    cols = list(recall_logs.columns)
    x = recall_logs.assign(_truth=truth_log, _stratum=stratum).dropna(subset=cols)
    if not len(x):
        return math.nan
    out = []
    for _ in range(reps):
        shuffled = x.groupby("_stratum")["_truth"].transform(lambda s: rng.permutation(s.to_numpy()))
        ok = (x[cols[0]] - shuffled).abs() < tolerance
        for c in cols[1:]:
            ok = ok & ((x[c] - shuffled).abs() < tolerance)
        out.append(ok.mean())
    return float(np.mean(out))
