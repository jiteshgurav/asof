"""Unlearning: remove what a model remembers, and test whether it is really gone.

Two halves, both from the paper "Easy to Learn, Hard to Forget: What a Name Swap Reveals About LLM Unlearning".

Removing
    GateLab, fit_stagewise, fit_dense     gates on the feed-forward neurons of a frozen model, fitted with a ladder of
                                          controls borrowed from gradient boosting
    fit_probe, NNProbe                    the probe that turns the gates into a switch
    calibrate_strength, set_item_taus     gate strength and per-item reference levels
    LADDER, reference_level               the rungs of the paper and the control level of a split

Testing
    share_removed, over_forgotten         how much of a set's excess memory is gone, against a re-measured reference
    name_sets, name_dependence            the name test: swap the cue, hold the content fixed, and the reverse
    header_sets, with_header              the same test for multiple-choice benchmarks
    Scorer                                answer likelihood and multiple-choice scoring for any causal language model
    audit_tofu                            one call that audits an unlearned TOFU checkpoint against its original

The metrics and the cue swaps need numpy only. Everything that touches a model needs torch and transformers
(`pip install "asof-audit[unlearning]"`) and is imported on first use.
"""
from .cue_swap import FAKE_NAME, header_sets, name_sets, with_header
from .metrics import name_dependence, over_forgotten, share_removed, share_removed_accuracy

_LAZY = {
    "Scorer": "scoring", "audit_tofu": "audit",
    "GateLab": "gates", "Settings": "gates", "fit_stagewise": "gates", "fit_dense": "gates", "fit_probe": "gates",
    "fit_nn_probe": "gates", "NNProbe": "gates", "calibrate_strength": "gates", "set_item_taus": "gates",
    "layer_mask": "gates", "taus": "gates", "LADDER": "gates", "reference_level": "gates",
}
__all__ = ["FAKE_NAME", "header_sets", "name_sets", "with_header", "name_dependence", "over_forgotten", "share_removed",
           "share_removed_accuracy"] + sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module

        return getattr(import_module("." + _LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
