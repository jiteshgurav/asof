"""The as-of clock for tables and series.

Models that predict from the rows they are shown (tabular and time-series foundation models, any in-context learner)
leak the future through those rows, not through their weights. These helpers make "what was known at this date"
an explicit, checked step.

Two timestamps matter for every row: when the event happened, and when its value became known. Gate on the second.
"""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
import pandas as pd


class LeakError(ValueError):
    """Raised when data dated after the as-of date reaches a model."""


def visible(frame: pd.DataFrame, as_of, known: str, inclusive: bool = False) -> pd.DataFrame:
    """Rows whose value was known before `as_of` (or at it, when inclusive)."""
    when, cut = pd.to_datetime(frame[known]), pd.Timestamp(as_of)
    return frame[when <= cut] if inclusive else frame[when < cut]


def unseen(frame: pd.DataFrame, cutoff, time: str, gap=None) -> pd.DataFrame:
    """Rows dated after a model's training cutoff (plus an optional gap). A pretrained model, a time-series foundation
    model in particular, can only be scored honestly on these rows: anything earlier may sit in its training corpus."""
    cut = pd.Timestamp(cutoff) + (pd.Timedelta(gap) if gap is not None else pd.Timedelta(0))
    return frame[pd.to_datetime(frame[time]) > cut]


def assert_no_future(frame: pd.DataFrame, as_of, known: str, what: str = "context", inclusive: bool = False) -> None:
    """Raise LeakError when any row became known at or after `as_of`."""
    when, cut = pd.to_datetime(frame[known]), pd.Timestamp(as_of)
    late = when > cut if inclusive else when >= cut
    if late.any():
        raise LeakError(f"{int(late.sum())} row(s) of {what} became known on or after {cut.date()}; latest is {when.max().date()}")


def context_for(frame: pd.DataFrame, query_time, known: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """The context an in-context model may see for a query at `query_time`: rows known strictly earlier, most recent last."""
    out = visible(frame, query_time, known).sort_values(known, kind="stable")
    return out.tail(max_rows) if max_rows else out


def walk_forward_splits(frame: pd.DataFrame, time: str, freq: str = "Q", min_train: int = 1,
                        gap: Optional[pd.Timedelta] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train positions, test positions) period by period; training rows are dated strictly before the test period.

    gap   optional embargo: training rows must also be at least this long before the start of the test period
    """
    when = pd.to_datetime(frame[time])
    period = when.dt.to_period(freq)
    for p in sorted(period.dropna().unique()):
        start = p.start_time - (gap if gap is not None else pd.Timedelta(0))
        train = np.flatnonzero((when < start).to_numpy())
        test = np.flatnonzero((period == p).to_numpy())
        if len(train) >= min_train and len(test):
            yield train, test


class AsOf:
    """One date that governs what a model may see.

        clock = AsOf("2024-06-30")
        context = clock.view(history, known="reported_at")     # rows known before the date
        clock.check(features, known="available_at")            # raises LeakError on any later row
    """

    def __init__(self, date) -> None:
        self.date = pd.Timestamp(date)

    def view(self, frame: pd.DataFrame, known: str, inclusive: bool = False) -> pd.DataFrame:
        return visible(frame, self.date, known, inclusive)

    def check(self, frame: pd.DataFrame, known: str, what: str = "data", inclusive: bool = False) -> None:
        assert_no_future(frame, self.date, known, what, inclusive)

    def unseen(self, frame: pd.DataFrame, time: str, gap=None) -> pd.DataFrame:
        """Rows dated after this date, read as a model's training cutoff."""
        return unseen(frame, self.date, time, gap)

    def __repr__(self) -> str:
        return f"AsOf({self.date.date()})"
