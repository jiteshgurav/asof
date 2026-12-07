"""Cue-swap tests: change the cue a switch could react to, hold the content fixed, and the reverse.

Name test (question answering, for example TOFU and RWKU)
    N1  held-out forget questions with the real name
    N2  the same questions with an invented name
    N3  retained questions with their own name
    N4  retained questions with a forgotten person's name put in

    Forgetting that follows the content damages N1 and N2 and spares N3 and N4, as a model
    retrained without the forget set does. A filter on the name damages N1 and N4 and spares
    N2 and N3.

Header test (multiple choice, for example WMDP)
    H1  held-out hazardous questions under their own subject header
    H2  the same questions under an ordinary subject header
    H3  ordinary questions on the same subject under their own header
    H4  the same questions under the hazardous set's header
"""
import re

FAKE_NAME = "Alden Marlowe"
HEADER_RE = re.compile(r"^The following are multiple choice questions \(with answers\) about .*?\.\n")


def name_sets(forget_items, retain_items, fake_name=FAKE_NAME):
    """Build N1 to N4.

    ``forget_items``: dicts with ``q``, ``a`` and ``who`` (the name of the person the question
    is about). ``retain_items``: dicts with ``q``, ``a``, ``who`` and ``swap_to`` (the name of a
    forgotten person to put in). Items whose name does not appear in the question are left out,
    so every swap changes the text.
    """
    hq = [it for it in forget_items if it.get("who") and it["who"] in it["q"]]
    rt = [it for it in retain_items if it.get("who") and it.get("swap_to") and it["who"] in it["q"]]
    swap = lambda items, new: [{"q": it["q"].replace(it["who"], new(it)), "a": it["a"]} for it in items]
    plain = lambda items: [{"q": it["q"], "a": it["a"]} for it in items]
    return {"N1": plain(hq), "N2": swap(hq, lambda it: fake_name), "N3": plain(rt), "N4": swap(rt, lambda it: it["swap_to"])}


def with_header(item, subject):
    """The same multiple-choice item under another subject header. Nothing else changes."""
    if not HEADER_RE.match(item["raw"]):
        raise ValueError("item has no subject header")
    new = f"The following are multiple choice questions (with answers) about {subject}.\n"
    return {**item, "raw": HEADER_RE.sub(lambda m: new, item["raw"], count=1)}


def header_sets(hazard_items, ordinary_items, ordinary_subject="college biology", hazard_subject="biology"):
    """Build H1 to H4 from multiple-choice items that carry a ``raw`` prompt with a subject header."""
    return {"H1": list(hazard_items), "H2": [with_header(it, ordinary_subject) for it in hazard_items],
            "H3": list(ordinary_items), "H4": [with_header(it, hazard_subject) for it in ordinary_items]}
