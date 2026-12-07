"""A conventional benchmark: a gradient-boosted model refit walking forward in time.

A language model has to beat this without help from memory. Needs scikit-learn (pip install asof[baseline]).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def walk_forward_baseline(frame: pd.DataFrame, target: str, date: str, numeric: Sequence[str] = (),
                          categorical: Sequence[str] = (), freq: str = "Q", min_train: int = 300,
                          log_target: bool = True, seed: int = 0, **params) -> pd.Series:
    """Forecast `target` for every period using only rows dated strictly before that period.

    frame        one row per item
    target       column to forecast (positive when log_target is True)
    date         column with the event date
    numeric      numeric feature columns
    categorical  categorical feature columns
    freq         refit frequency as a pandas period alias ("Q" for quarterly, "M" for monthly)
    min_train    periods with fewer earlier rows than this get no forecast

    Returns forecasts in the units of `target`, NaN where no forecast was made.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import OrdinalEncoder

    numeric, categorical = list(numeric), list(categorical)
    if not numeric and not categorical:
        raise ValueError("give at least one feature column")
    settings = dict(loss="absolute_error", max_iter=300, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20)
    settings.update(params)
    dates = pd.to_datetime(frame[date])
    period = dates.dt.to_period(freq)
    y = np.log(frame[target].astype(float)) if log_target else frame[target].astype(float)
    pred = pd.Series(np.nan, index=frame.index, dtype=float)
    for p in sorted(period.dropna().unique()):
        train = (dates < p.start_time) & y.notna()
        test = period == p
        if train.sum() < min_train or not test.any():
            continue
        parts_train, parts_test = [], []
        if categorical:
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=60)
            parts_train.append(enc.fit_transform(frame.loc[train, categorical].fillna("NA").astype(str)))
            parts_test.append(enc.transform(frame.loc[test, categorical].fillna("NA").astype(str)))
        if numeric:
            parts_train.append(frame.loc[train, numeric].to_numpy(dtype=float))
            parts_test.append(frame.loc[test, numeric].to_numpy(dtype=float))
        model = HistGradientBoostingRegressor(categorical_features=list(range(len(categorical))) or None, random_state=seed, **settings)
        model.fit(np.hstack(parts_train), y[train].to_numpy())
        pred.loc[test] = model.predict(np.hstack(parts_test))
    return np.exp(pred) if log_target else pred
