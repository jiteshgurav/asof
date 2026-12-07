"""A forward ledger: record forecasts before the outcome exists, score them afterwards.

A forward test is the only test that removes look-ahead bias altogether. Each entry is chained to the previous one
with a SHA-256 digest, so an entry cannot be edited or inserted later without breaking the chain.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

GENESIS = "0" * 64


def _digest(previous: str, body: Dict[str, Any]) -> str:
    return hashlib.sha256((previous + json.dumps(body, sort_keys=True, separators=(",", ":"))).encode("utf-8")).hexdigest()


class Ledger:
    def __init__(self, path: str) -> None:
        self.path = path

    def entries(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def commit(self, item_id: str, prediction: float, model: str = "", note: str = "",
               when: Optional[dt.datetime] = None) -> Dict[str, Any]:
        """Append one forecast with the current UTC time."""
        entries = self.entries()
        previous = entries[-1]["digest"] if entries else GENESIS
        stamp = (when or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc).isoformat()
        body = {"item_id": str(item_id), "prediction": float(prediction), "model": model, "note": note, "committed_at": stamp}
        entry = {**body, "previous": previous, "digest": _digest(previous, body)}
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def verify(self) -> bool:
        """True when no entry has been changed, removed from the middle, or inserted."""
        previous = GENESIS
        for entry in self.entries():
            body = {k: entry[k] for k in ("item_id", "prediction", "model", "note", "committed_at")}
            if entry.get("previous") != previous or entry.get("digest") != _digest(previous, body):
                return False
            previous = entry["digest"]
        return True

    def score(self, outcomes: Mapping[str, float], known_at: Optional[Mapping[str, Any]] = None) -> pd.DataFrame:
        """Log errors of the committed forecasts.

        outcomes   item id to realized value
        known_at   optional item id to the time the outcome became public; forecasts committed at or after that
                   time are marked as not forward and should be excluded
        """
        rows = []
        for e in self.entries():
            truth = outcomes.get(e["item_id"])
            if truth is None:
                continue
            committed = pd.Timestamp(e["committed_at"])
            forward = True
            if known_at is not None and e["item_id"] in known_at:
                public = pd.Timestamp(known_at[e["item_id"]])
                public = public.tz_localize("UTC") if public.tzinfo is None else public
                forward = committed < public
            ok = e["prediction"] > 0 and truth > 0
            rows.append({"item_id": e["item_id"], "model": e["model"], "committed_at": committed, "prediction": e["prediction"],
                         "outcome": truth, "log_error": math.log(e["prediction"] / truth) if ok else math.nan, "forward": forward})
        return pd.DataFrame(rows)
