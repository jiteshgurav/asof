"""As-of rules for models that predict from the rows they are shown.

A tabular foundation model (or any in-context learner) leaks the future through its context rows. A time-series
foundation model leaks it through its pretraining corpus. Neither is caught by a prompt-level test, so the clock is
enforced on the data instead. A gradient-boosting model stands in for the in-context model here; the pattern is the same.

    python examples/tabular_and_series.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from asof import AsOf, LeakError, context_for, unseen, walk_forward_splits

rng = np.random.default_rng(0)
n = 2000
rows = pd.DataFrame({"event_date": pd.date_range("2021-01-01", periods=n, freq="D"), "x": rng.normal(size=n)})
rows["y"] = 2.0 * rows["x"] + rng.normal(0, 0.5, n)
rows["reported_at"] = rows["event_date"] + pd.to_timedelta(rng.integers(20, 90, n), unit="D")   # values arrive late

# 1. Context for one query: only rows whose value was known before the query date.
query_date = pd.Timestamp("2024-03-01")
context = context_for(rows, query_date, known="reported_at", max_rows=1000)
naive = rows[rows["event_date"] < query_date]                     # the common mistake: gate on the event date
print(f"context rows: {len(context)}; rows a gate on the event date would have let through early: {len(naive) - len(rows[rows['reported_at'] < query_date])}")

# 2. A check that fails loudly when a later row reaches a model.
clock = AsOf(query_date)
try:
    clock.check(naive, known="reported_at", what="context")
except LeakError as err:
    print("LeakError:", err)

# 3. Walk-forward evaluation with an embargo equal to the reporting lag.
errors = []
for train, test in walk_forward_splits(rows, "event_date", freq="Q", min_train=400, gap=pd.Timedelta(days=90)):
    fit = HistGradientBoostingRegressor(max_iter=100).fit(rows[["x"]].iloc[train], rows["y"].iloc[train])
    errors.append(np.abs(fit.predict(rows[["x"]].iloc[test]) - rows["y"].iloc[test]).mean())
print(f"walk-forward mean absolute error over {len(errors)} quarters: {np.mean(errors):.3f}")

# 4. A pretrained time-series model can only be scored on dates after its training cutoff.
scoreable = unseen(rows, cutoff="2025-06-30", time="event_date", gap="30D")
print(f"rows after the model's cutoff plus a 30-day gap: {len(scoreable)} of {len(rows)}")
