"""Reading a number out of a model answer."""
from __future__ import annotations

import math
import re
from typing import Optional

from .items import UNIT_SCALES

_NUMBER = re.compile(r"\$?\s*([0-9][0-9,]*\.?[0-9]*)\s*(trillion|billion|bn|million|mm|thousand|k\b|b\b|m\b)?", re.I)
_WORDS = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mm": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}
PURE_NUMBER = re.compile(r"^\s*\$?\s*[0-9][0-9,]*\.?[0-9]*\s*$")


def parse_number(text: Optional[str], unit_scale: str = "millions", low: Optional[float] = None,
                 high: Optional[float] = None) -> float:
    """Return the first number in `text`, expressed in the task unit, or NaN.

    A magnitude word next to the number is converted into the task unit: with unit_scale "millions",
    "1.2 billion" becomes 1200 and "45 million" stays 45. A bare number is taken as already in the task unit.
    Answers that say "unknown", and numbers outside [low, high] when given, return NaN.
    """
    if not isinstance(text, str) or "unknown" in text.lower():
        return math.nan
    match = _NUMBER.search(text)
    if not match:
        return math.nan
    try:
        value = float(match.group(1).replace(",", ""))
    except ValueError:
        return math.nan
    word = (match.group(2) or "").lower()
    if word:
        value = value * _WORDS[word] / UNIT_SCALES[unit_scale]
    if (low is not None and value < low) or (high is not None and value > high) or value <= 0:
        return math.nan
    return value


def is_clean(text: Optional[str]) -> bool:
    """True when the reply is a number and nothing else."""
    return bool(isinstance(text, str) and PURE_NUMBER.match(text))
