"""Controls: the precautions a user can switch on and test.

A control turns an item into one or more prompts ("arms"). Each arm carries the factor by which the monetary amounts
were multiplied, so the answer can be compared with the truth both after division by the factor and directly.

Built-in controls
    Named            the reference prompt: full description, real name
    MaskIdentity     name withheld, identifying lines dropped
    UnitChange       amounts quoted in an unnamed unit, original numbers
    Rescale          amounts multiplied by hidden factors and quoted in an unnamed unit
    Denial           reference prompt plus a sentence stating that any recalled figure is incorrect
    DateInstruction  reference prompt plus an instruction to use only information available at the time

Write your own by subclassing Control, or wrap a function with Control.custom.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from .items import Item, Task
from .prompts import DATE_NOTE, DENIAL_NOTE, estimate_prompt


@dataclass(frozen=True)
class Arm:
    name: str
    control: str
    prompt: str
    factor: float = 1.0


class Control:
    """Base class. Subclasses set `name` and implement `arms`."""

    name: str = "control"
    reference: bool = False

    def arms(self, item: Item, task: Task, seed: int = 0) -> List[Arm]:
        raise NotImplementedError

    @staticmethod
    def custom(name: str, build: Callable[[Item, Task], str]) -> "Control":
        """Wrap a function that returns a prompt into a one-arm control."""
        return _FunctionControl(name, build)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class _FunctionControl(Control):
    def __init__(self, name: str, build: Callable[[Item, Task], str]) -> None:
        self.name, self._build = name, build

    def arms(self, item: Item, task: Task, seed: int = 0) -> List[Arm]:
        return [Arm(self.name, self.name, self._build(item, task))]


class Named(Control):
    name = "named"
    reference = True

    def arms(self, item, task, seed=0):
        return [Arm(self.name, self.name, estimate_prompt(item, task))]


class MaskIdentity(Control):
    name = "name_withheld"

    def arms(self, item, task, seed=0):
        return [Arm(self.name, self.name, estimate_prompt(item, task, masked=True))]


class UnitChange(Control):
    name = "unit_u"

    def arms(self, item, task, seed=0):
        return [Arm(self.name, self.name, estimate_prompt(item, task, alias=True))]


class Denial(Control):
    name = "denial"

    def __init__(self, note: str = DENIAL_NOTE) -> None:
        self.note = note

    def arms(self, item, task, seed=0):
        return [Arm(self.name, self.name, estimate_prompt(item, task, note=self.note.format(target=task.target, when=item.when)))]


class DateInstruction(Control):
    name = "date_instruction"

    def __init__(self, note: str = DATE_NOTE) -> None:
        self.note = note

    def arms(self, item, task, seed=0):
        return [Arm(self.name, self.name, estimate_prompt(item, task, note=self.note.format(target=task.target, when=item.when)))]


def draw_factors(item_id: str, n: int = 3, seed: int = 0, low: float = 1.25, high: float = 4.0) -> Tuple[float, ...]:
    """Hidden factors for one item: |log k| uniform between log(low) and log(high), random sign, four decimals.

    The draw depends only on the seed and the item id, so a rerun asks the same question.
    """
    rng = np.random.default_rng([seed, zlib.crc32(str(item_id).encode("utf-8"))])
    magnitude = rng.uniform(math.log(low), math.log(high), size=n)
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    return tuple(float(k) for k in np.round(np.exp(magnitude * sign), 4))


class Rescale(Control):
    """Multiply every monetary amount by a hidden factor and quote it in an unnamed unit.

    An estimate reasoned from the inputs should scale with them; a remembered figure should not. The audit reports
    two outcomes for these arms: the answer equals the truth times the factor, and the answer equals the truth unscaled.
    """

    name = "rescaled"

    def __init__(self, n: int = 3, factors: Optional[Mapping[str, Sequence[float]]] = None) -> None:
        self.n, self.factors = n, factors

    def factors_for(self, item: Item, seed: int = 0) -> Tuple[float, ...]:
        if self.factors is not None:
            return tuple(float(k) for k in self.factors[item.id])[: self.n]
        return draw_factors(item.id, self.n, seed)

    def arms(self, item, task, seed=0):
        out = []
        for j, k in enumerate(self.factors_for(item, seed), 1):
            out.append(Arm(f"{self.name}_{j}", self.name, estimate_prompt(item, task, factor=k, alias=True), factor=k))
        return out


_REGISTRY: Dict[str, Type[Control]] = {c.name: c for c in (Named, MaskIdentity, UnitChange, Rescale, Denial, DateInstruction)}


def register_control(cls: Type[Control]) -> Type[Control]:
    """Add a control class to the registry so it can be requested by name."""
    _REGISTRY[cls.name] = cls
    return cls


def get_control(name: str) -> Control:
    if name not in _REGISTRY:
        raise KeyError(f"unknown control {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def available_controls() -> List[str]:
    return sorted(_REGISTRY)


def default_controls() -> List[Control]:
    """The five standard controls: named, name withheld, unit change, hidden rescaling, denial."""
    return [Named(), MaskIdentity(), UnitChange(), Rescale(), Denial()]
