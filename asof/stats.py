"""Small statistics used by the audit: hits, clustered means, and differences."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd


def hit(errors: pd.Series, tolerance: float = 0.05) -> pd.Series:
    """1 when the answer is within the tolerance of the truth, 0 when it is not, NaN when there is no answer.

    `errors` are log differences: log(answer) minus log(truth).
    """
    return pd.Series(np.where(errors.notna(), (errors.abs() < tolerance).astype(float), np.nan), index=errors.index)


def clustered_mean(x, groups) -> Dict[str, float]:
    """Mean with a standard error clustered on `groups`. Returns NaN for fewer than five observations."""
    x, groups = pd.Series(np.asarray(x, dtype=float)), pd.Series(np.asarray(groups))
    keep = x.notna()
    x, groups = x[keep], groups[keep]
    if len(x) < 5:
        return {"est": math.nan, "se": math.nan, "n": int(len(x))}
    mu = x.mean()
    sums = (x - mu).groupby(groups.to_numpy()).sum()
    return {"est": float(mu), "se": float(math.sqrt((sums ** 2).sum()) / len(x)), "n": int(len(x))}


def difference(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    """Difference of two independent clustered means."""
    se = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
    est = a["est"] - b["est"]
    return {"est": est, "se": se, "z": est / se if se > 0 else math.nan}


def z_of(a: Dict[str, float]) -> float:
    return a["est"] / a["se"] if a["se"] and a["se"] > 0 else math.nan
