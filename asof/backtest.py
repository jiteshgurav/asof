"""What a backtest would report, with and without the items the model remembers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import clustered_mean, z_of


def backtest_view(frame: pd.DataFrame, reference: str = "named") -> pd.DataFrame:
    """Compare the model with a baseline on all items, on recalled items, and on items not recalled.

    `frame` is the audit frame; it needs the reference control column, a `baseline` column (both as log differences
    from the truth), and the `recalled` and `not_recalled` flags. Errors are mean absolute log errors.
    """
    if "baseline" not in frame:
        raise ValueError("no baseline: pass baseline= to run_audit")
    both = frame[frame["baseline"].notna() & frame[reference].notna()]
    rows = {}
    for label, part in (("All items with a baseline forecast", both), ("Recalled items", both[both["recalled"]]),
                        ("Items not recalled", both[both["not_recalled"]])):
        d = clustered_mean(part[reference].abs() - part["baseline"].abs(), part["cluster"])
        rows[label] = {"n": len(part), "model error": part[reference].abs().mean(), "baseline error": part["baseline"].abs().mean(),
                       "model minus baseline": d["est"], "standard error": d["se"], "z": z_of(d)}
    return pd.DataFrame(rows).T.astype({"n": int})


def gate_predictions(frame: pd.DataFrame, reference: str = "named") -> pd.DataFrame:
    """Recall-gated routing: use the model where it does not recall the item and the baseline where it does.

    Returns mean absolute log errors, on items that have both forecasts, for four policies:
    the model everywhere, the baseline everywhere, the model on clean items only, and the gated mix.
    """
    if "baseline" not in frame:
        raise ValueError("no baseline: pass baseline= to run_audit")
    both = frame[frame["baseline"].notna() & frame[reference].notna()]
    clean = both["not_recalled"]
    gated = np.where(clean, both[reference].abs(), both["baseline"].abs())
    rows = {"Model on every item": (len(both), both[reference].abs().mean()),
            "Baseline on every item": (len(both), both["baseline"].abs().mean()),
            "Model on items not recalled only": (int(clean.sum()), both.loc[clean, reference].abs().mean()),
            "Gated: model where not recalled, baseline elsewhere": (len(both), float(np.mean(gated)) if len(both) else np.nan)}
    return pd.DataFrame(rows, index=["n", "mean absolute log error"]).T.astype({"n": int})
