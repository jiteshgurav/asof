"""A synthetic data set for the quick start and the tests. Every name and number is made up."""
from __future__ import annotations

import datetime as dt
import math
from typing import Dict, List, Tuple

import numpy as np

from .items import Item, Task
from .models import MockMemoryModel

DEMO_TASK = Task(target="the pre-money valuation of this round", unit="millions of US dollars", entity_label="Company",
                 event_label="Round", when_label="Closing date")
_STAGES = ("Seed", "Series A", "Series B", "Series C")
_SECTORS = ("Software", "Healthcare", "Energy", "Financial services", "Consumer")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def demo_items(n: int = 400, seed: int = 0) -> List[Item]:
    """Synthetic financing rounds: a company, a stage, a date, an amount raised, and a valuation."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        company = int(rng.integers(0, max(2, n // 2)))
        stage = int(rng.integers(0, len(_STAGES)))
        year, month = int(rng.integers(2020, 2026)), int(rng.integers(1, 13))
        raised = float(np.round(math.exp(rng.normal(1.6 + 0.9 * stage, 0.7)), 1))
        truth = float(np.round(raised * math.exp(rng.normal(1.5, 0.45)), 1))
        headline = bool(rng.random() < 0.15 + 0.1 * stage)
        items.append(Item(
            id=f"D{i:04d}", entity=f"Company {company:03d}", event=f"{_STAGES[stage]} financing", when=f"{_MONTHS[month - 1]} {year}",
            truth=max(truth, 0.5),
            context={"Sector": _SECTORS[company % len(_SECTORS)], "Amount raised in this round": raised,
                     "Number of investors": int(rng.integers(1, 9)), "Lead investors": f"Fund {int(rng.integers(1, 40)):02d}"},
            amounts=("Amount raised in this round",), identifying=("Lead investors",), cluster=f"C{company:03d}",
            stratum=f"{year}|{_STAGES[stage]}", group="headline" if headline else "no headline", date=dt.date(year, month, 15)))
    return items


def demo_model(items: List[Item], seed: int = 0, cutoff: dt.date = dt.date(2024, 6, 30)) -> MockMemoryModel:
    """A simulated model with a training cutoff. It remembers outcomes dated before the cutoff, far more often when
    they made a headline, and nothing after it. The probabilities are illustrative, not measurements of any model."""
    rng = np.random.default_rng(seed + 101)
    draws = rng.random(len(items))
    remembered = {it.id for it, u in zip(items, draws)
                  if it.date is not None and it.date <= cutoff and u < (0.45 if it.group == "headline" else 0.08)}
    return MockMemoryModel(items, remembered=remembered, noise=0.45, seed=seed, name="simulated model, cutoff June 2024")


def demo_baseline(items: List[Item], noise: float = 0.46, seed: int = 1) -> Dict[str, float]:
    """A stand-in for a conventional model: the truth with log-normal noise."""
    rng = np.random.default_rng(seed)
    return {it.id: float(it.truth * math.exp(rng.normal(0.0, noise))) for it in items}
