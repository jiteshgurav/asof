import math

import numpy as np

from asof.unlearning.metrics import name_dependence, over_forgotten, share_removed, share_removed_accuracy


def test_unchanged_model_removes_nothing():
    assert share_removed(0.2, 2.2, 0.2, 2.2) == 0.0


def test_reaching_the_reference_level_removes_everything():
    assert share_removed(0.2, 2.2, 2.2, 2.2) == 1.0


def test_uniform_damage_is_not_forgetting():
    # every score rises by the same amount, the forget set and the unseen controls alike
    assert abs(share_removed(0.2, 2.2, 0.2 + 0.7, 2.2 + 0.7)) < 1e-12


def test_fixed_reference_credits_general_damage():
    fixed = share_removed(0.2, 2.2, 0.9)                 # reference held at its value on the original model
    remeasured = share_removed(0.2, 2.2, 0.9, 2.9)
    assert fixed > 0.3 and abs(remeasured) < 1e-12


def test_over_forgetting_exceeds_one():
    assert share_removed(0.2, 2.2, 3.0, 2.2) > 1.0


def test_no_excess_memory_is_undefined():
    assert math.isnan(share_removed(2.2, 2.2, 3.0, 2.2))


def test_accuracy_share():
    assert share_removed_accuracy(0.65, 0.25) == 1.0
    assert share_removed_accuracy(0.65, 0.65) == 0.0
    assert abs(share_removed_accuracy(0.65, 0.45) - 0.5) < 1e-12


def test_over_forgotten():
    assert over_forgotten(np.array([1.0, 2.0, 3.0, 4.0]), 2.2, margin=0.5) == 0.5
    assert over_forgotten([1.0, 3.0], [0.4, 3.0], margin=0.5) == 0.5


def test_name_dependence():
    assert abs(name_dependence(2.55, 2.43) - 0.047) < 1e-3      # a model that never saw the facts
    assert abs(name_dependence(2.36, 0.02) - 0.992) < 1e-3      # a filter on the name
    assert math.isnan(name_dependence(0.01, 0.02))              # an intervention that did nothing
