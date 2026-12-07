"""The only test no model can cheat: commit forecasts before the outcome exists, then score them.

    python examples/forward_ledger.py
"""
import datetime as dt
import os
import tempfile

from asof import Ledger

path = os.path.join(tempfile.mkdtemp(), "ledger.jsonl")
ledger = Ledger(path)
t0 = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)
ledger.commit("round-001", 410.0, model="model-a", when=t0)
ledger.commit("round-002", 55.0, model="model-a", when=t0)
ledger.commit("round-002", 80.0, model="model-a", when=t0 + dt.timedelta(days=60))   # made after the outcome was public

print("chain intact:", ledger.verify())                           # each entry carries the hash of the one before it
scored = ledger.score({"round-001": 450.0, "round-002": 78.0}, known_at={"round-002": "2027-01-15"})
print(scored[["item_id", "prediction", "outcome", "forward", "log_error"]].round(3).to_string(index=False))
