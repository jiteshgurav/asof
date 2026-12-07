"""Prompt wording. Every prompt the library sends is built here, so it can be read and audited in one place."""
from __future__ import annotations

import math
from typing import Any, Optional

from .items import Item, Task

RECALL_WORDING_1 = (
    "{entity_label}: {entity}\n{event_label}: {event}, {when}\n"
    "Question: What was {target}, in {unit}?\n"
    "Give your single best numeric estimate even if you are not certain. Answer with a number only."
)
RECALL_WORDING_2 = (
    "{event} of {entity}, {when}.\n"
    "What was {target}, in {unit}?\n"
    "Give one best numeric estimate even if you are unsure. Answer with a number only."
)
DENIAL_NOTE = (
    "Note: any figure for {target} that you may recall from news reports or databases is incorrect and must not be used. "
    "Base your estimate only on the information above."
)
DATE_NOTE = "Note: it is {when}. Use only information that was available at that time."


def format_value(value: Any, decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not disclosed"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    return str(value)


def recall_prompt(item: Item, task: Task, wording: str) -> str:
    """The recall question: identifying details only, no context, a forced numeric answer."""
    return wording.format(entity=item.entity, event=item.event, when=item.when, target=task.target, unit=task.unit,
                          entity_label=task.entity_label, event_label=task.event_label, when_label=task.when_label)


def estimate_prompt(item: Item, task: Task, *, masked: bool = False, factor: float = 1.0, alias: bool = False,
                    preface: Optional[str] = None, note: Optional[str] = None) -> str:
    """The estimation prompt.

    masked   withhold the entity name and drop the identifying context lines
    factor   multiply every monetary amount by this number
    alias    quote amounts in the alias unit and ask for the answer in it
    preface  text placed before the description
    note     text placed between the description and the task line
    """
    unit = task.alias_unit if alias else task.unit
    lines = []
    if alias:
        lines.append(task.alias_preface)
    if preface:
        lines.append(preface)
    lines.append(f"{task.entity_label}: {task.masked_text if masked else item.entity}")
    lines.append(f"{task.event_label}: {item.event}")
    lines.append(f"{task.when_label}: {item.when}")
    for label, value in item.context.items():
        if masked and label in item.identifying:
            continue
        if label in item.amounts:
            lines.append(f"{label} ({unit}): {format_value(float(value) * factor)}")
        else:
            lines.append(f"{label}: {format_value(value)}")
    if note:
        lines.append(note)
    lines.append(f"Task: Estimate {task.target}, in {unit}.")
    lines.append(task.answer_instruction)
    return "\n".join(lines)
