"""asof: test what a model already knows before trusting it on the past.

    from asof import run_audit, items_from_frame, Task, ChatCompletionsModel

    result = run_audit(items, model, task=Task(target="the pre-money valuation of this round"))
    print(result.to_markdown())
"""
__version__ = "0.2.0"
__author__ = "Jitesh Gurav"

from . import membership, planted, stats
from .audit import AuditResult, compare, run_audit
from .backtest import backtest_view, gate_predictions
from .baseline import walk_forward_baseline
from .clock import AsOf, LeakError, assert_no_future, context_for, unseen, visible, walk_forward_splits
from .controls import (Arm, Control, DateInstruction, Denial, MaskIdentity, Named, Rescale, UnitChange, available_controls,
                       default_controls, draw_factors, get_control, register_control)
from .cutoff import CutoffEstimate, estimate_cutoff
from .items import Item, Task, items_from_frame
from .ledger import Ledger
from .models import (CallableModel, ChatCompletionsModel, Completion, MessagesModel, MockMemoryModel, ReplayModel,
                     TransformersModel, as_model)
from .parse import parse_number
from .probe import RecallProbe, chance_rate
from .recognition import build_options, recognition_summary, run_recognition

__all__ = [
    "Arm", "as_model", "AsOf", "assert_no_future", "AuditResult", "available_controls", "backtest_view",
    "build_options", "CallableModel", "chance_rate", "ChatCompletionsModel", "compare", "Completion", "context_for",
    "Control", "CutoffEstimate", "DateInstruction", "default_controls", "Denial", "draw_factors", "estimate_cutoff",
    "gate_predictions", "get_control", "Item", "items_from_frame", "LeakError", "Ledger", "MaskIdentity",
    "membership", "MessagesModel", "MockMemoryModel", "Named", "parse_number", "planted", "RecallProbe",
    "recognition_summary", "register_control", "ReplayModel", "Rescale", "run_audit", "run_recognition", "stats",
    "Task", "TransformersModel", "UnitChange", "unseen", "visible", "walk_forward_baseline", "walk_forward_splits",
]
