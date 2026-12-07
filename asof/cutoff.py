"""Where does a model's knowledge actually end?

A stated training cutoff is a claim. The data can test it: a memory score (recalled, or a recognition hit) should be
high for items the model saw and fall to the uninformed rate afterwards. `estimate_cutoff` finds the single break in
the period-by-period mean of such a score.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd


class CutoffEstimate(NamedTuple):
    cutoff: pd.Timestamp        # end of the last period in the high segment; NaT when no break qualifies
    drop: float                 # fall in the mean score across the break
    p_value: float              # two-sided Welch test of before against after


def _welch_p(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy.stats import ttest_ind

        return float(ttest_ind(a, b, equal_var=False).pvalue)
    except ImportError:                                            # normal approximation; fine at these sample sizes
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        return float(math.erfc(abs(a.mean() - b.mean()) / se / math.sqrt(2))) if se > 0 else math.nan


def estimate_cutoff(dates, score, min_drop: float = 0.03, min_side: int = 6, freq: str = "M") -> CutoffEstimate:
    """Single break in the mean of a memory score over time.

    dates      one date per item
    score      a memory score per item, for example `result.frame["recalled"]` or recognition hits; NaN is skipped
    min_drop   smallest fall in the mean that counts as a break
    min_side   fewest periods required on each side of the break
    freq       period length ("M" for months, "Q" for quarters)
    """
    x = pd.DataFrame({"date": pd.to_datetime(pd.Series(list(dates))), "score": pd.Series(list(score)).astype(float)}).dropna()
    per = x["date"].dt.to_period(freq)
    m = x.groupby(per)["score"].agg(["mean", "size"])
    best, best_sse, best_drop = None, np.inf, math.nan
    for k in range(min_side, len(m) - min_side):
        a, b = m.iloc[:k], m.iloc[k:]
        ma, mb = np.average(a["mean"], weights=a["size"]), np.average(b["mean"], weights=b["size"])
        sse = (a["size"] * (a["mean"] - ma) ** 2).sum() + (b["size"] * (b["mean"] - mb) ** 2).sum()
        if sse < best_sse and (ma - mb) >= min_drop:
            best, best_sse, best_drop = m.index[k - 1], sse, ma - mb
    if best is None:
        return CutoffEstimate(pd.NaT, math.nan, math.nan)
    p = _welch_p(x.loc[per <= best, "score"].to_numpy(), x.loc[per > best, "score"].to_numpy())
    return CutoffEstimate(best.end_time.normalize(), float(best_drop), p)
