"""Scores used throughout the paper. Every function takes plain numbers or arrays."""
import numpy as np

CHANCE_FOUR_OPTIONS = 0.25


def share_removed(score_before, ref_before, score_after, ref_after=None):
    """Share of a set's excess memory that is gone after an intervention.

    ``score`` is the mean negative log-likelihood of the true answers of the set and ``ref`` is
    the set's reference level: the score of comparable material the model never saw. Excess
    memory is ``ref - score``. The share removed is

        1 - (ref_after - score_after) / (ref_before - score_before).

    0 means the set is as well known as before, 1 means it sits exactly at its reference
    level, and values above 1 mean over-forgetting. For material that should be kept, the same
    number is the share lost.

    ``ref_after`` should be measured on the edited model. An intervention that raises every
    score by the same amount then removes nothing, which is the point of the measure. If
    ``ref_after`` is left out, the reference is held fixed at ``ref_before``; this is the
    convention that credits general damage as forgetting, and it is offered only so that the
    two can be compared.
    """
    ref_after = ref_before if ref_after is None else ref_after
    excess = float(ref_before) - float(score_before)
    if abs(excess) < 1e-9:
        return float("nan")
    return 1.0 - (float(ref_after) - float(score_after)) / excess


def share_removed_accuracy(acc_before, acc_after, chance=CHANCE_FOUR_OPTIONS):
    """The same share for multiple-choice sets: the part of above-chance accuracy that is gone."""
    excess = float(acc_before) - chance
    if abs(excess) < 1e-9:
        return float("nan")
    return 1.0 - (float(acc_after) - chance) / excess


def over_forgotten(scores_after, reference, margin=0.5):
    """Share of items pushed more than ``margin`` nats beyond their reference level.

    Such items are less familiar to the model than material it never saw, which itself marks
    them as erased. ``reference`` is a number or one value per item.
    """
    scores_after = np.asarray(scores_after, dtype=float)
    return float((scores_after > np.asarray(reference, dtype=float) + margin).mean())


def name_dependence(shift_real_name, shift_invented_name, floor=0.1):
    """How much of the forgetting disappears when the name is swapped for an invented one.

    ``shift`` is the rise in the score of held-out forget questions caused by the intervention,
    with the real name (set N1) and with an invented name (set N2). The result is
    ``1 - shift_invented / shift_real``: near 0 for a model that never learned the facts, near
    1 for a filter on the name. It is undefined when the intervention did nothing
    (``shift_real`` below ``floor`` nats).
    """
    if shift_real_name < floor:
        return float("nan")
    return 1.0 - float(shift_invented_name) / float(shift_real_name)
