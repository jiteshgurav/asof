"""Items and tasks: what is being asked, about what, and what the true answer was."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

UNIT_SCALES = {"units": 1.0, "thousands": 1e3, "millions": 1e6, "billions": 1e9}


@dataclass(frozen=True)
class Task:
    """How the question is worded.

    target        what the model is asked for, e.g. "the pre-money valuation of this round"
    unit          the unit of the answer as written in the prompt, e.g. "millions of US dollars"
    unit_scale    one of "units", "thousands", "millions", "billions"; used to read answers such as "1.2 billion"
    alias_unit    the unit named in the unit-change and rescaled prompts
    """

    target: str = "the value"
    unit: str = "millions of US dollars"
    unit_scale: str = "millions"
    alias_unit: str = "millions of U"
    alias_preface: str = "All monetary amounts below are quoted in U, a currency unit whose exchange rate is not given."
    entity_label: str = "Name"
    event_label: str = "Event"
    when_label: str = "Date"
    masked_text: str = "[withheld]"
    answer_instruction: str = "Answer with a single number only."

    def __post_init__(self) -> None:
        if self.unit_scale not in UNIT_SCALES:
            raise ValueError(f"unit_scale must be one of {sorted(UNIT_SCALES)}")


@dataclass(frozen=True)
class Item:
    """One past outcome that a model will be asked about.

    id           unique key
    entity       the name that identifies the item (a company, a person, a case)
    event        what happened, e.g. "Series B financing"
    when         the period as shown to the model, e.g. "March 2024"
    truth        the realized outcome, a positive number in the task unit
    context      ordered mapping of label to value shown in the estimation prompts
    amounts      context labels that are monetary amounts; they are rescaled together in the rescaled prompts
    identifying  context labels dropped when the identity is withheld (for example lead investors)
    cluster      unit for clustered standard errors (for example the company)
    stratum      group used for the chance rate (for example year and stage)
    group        reporting group (for example a publicity class)
    date         the event date, used by the as-of utilities and the baseline
    """

    id: str
    entity: str
    event: str
    when: str
    truth: float
    context: Mapping[str, Any] = field(default_factory=dict)
    amounts: Tuple[str, ...] = ()
    identifying: Tuple[str, ...] = ()
    cluster: Optional[str] = None
    stratum: Optional[str] = None
    group: Optional[str] = None
    date: Optional[dt.date] = None

    def __post_init__(self) -> None:
        if not (isinstance(self.truth, (int, float)) and math.isfinite(self.truth) and self.truth > 0):
            raise ValueError(f"item {self.id!r}: truth must be a positive finite number")
        missing = [a for a in self.amounts if a not in self.context]
        if missing:
            raise ValueError(f"item {self.id!r}: amounts not found in context: {missing}")


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def items_from_frame(
    frame,
    *,
    id: str,
    entity: str,
    event: str,
    when: str,
    truth: str,
    context: Union[Sequence[str], Mapping[str, str], None] = None,
    amounts: Sequence[str] = (),
    identifying: Sequence[str] = (),
    cluster: Optional[str] = None,
    stratum: Optional[str] = None,
    group: Optional[str] = None,
    date: Optional[str] = None,
) -> List[Item]:
    """Build items from a pandas DataFrame.

    `context` is either a list of column names (used as labels) or a mapping of label to column name.
    `amounts` and `identifying` are given as labels. Rows with a missing or non-positive truth are skipped.
    """
    labels = dict(context) if isinstance(context, Mapping) else {c: c for c in (context or [])}
    out: List[Item] = []
    for row in frame.to_dict("records"):
        value = row[truth]
        if _missing(value) or float(value) <= 0:
            continue
        ctx = {label: row[col] for label, col in labels.items()}
        row_amounts = tuple(a for a in amounts if not _missing(ctx.get(a)))
        when_value = row[when]
        if hasattr(when_value, "strftime"):
            when_value = when_value.strftime("%B %Y")

        def opt(col: Optional[str]) -> Optional[str]:
            if col is None or _missing(row[col]):
                return None
            return str(row[col])

        day = row[date] if date else None
        if day is not None and hasattr(day, "date"):
            day = day.date()
        out.append(Item(id=str(row[id]), entity=str(row[entity]), event=str(row[event]), when=str(when_value), truth=float(value),
                        context=ctx, amounts=row_amounts, identifying=tuple(identifying), cluster=opt(cluster),
                        stratum=opt(stratum), group=opt(group), date=None if _missing(day) else day))
    return out


def check_unique(items: Iterable[Item]) -> List[Item]:
    items = list(items)
    seen = set()
    for it in items:
        if it.id in seen:
            raise ValueError(f"duplicate item id: {it.id!r}")
        seen.add(it.id)
    return items
