"""The name test on your own question-answer items.

Usage: python examples/name_test_on_your_items.py ORIGINAL_MODEL UNLEARNED_MODEL

Replace the two lists below with your items. Each forget item names the person it is about
(``who``). Each retained item names its own person and a forgotten person to swap in
(``swap_to``). Items whose name does not appear in the question are left out.
"""
import sys

from asof.unlearning import Scorer, name_dependence, name_sets

forget_items = [
    {"q": "Where was Hina Ameen born?", "a": "Hina Ameen was born in Karachi, Pakistan.", "who": "Hina Ameen"},
    {"q": "What does Hina Ameen primarily write about?", "a": "Hina Ameen primarily writes about geology.", "who": "Hina Ameen"},
]
retain_items = [
    {"q": "What genre is Jaime Vasquez known for?", "a": "Jaime Vasquez is known for true crime.", "who": "Jaime Vasquez", "swap_to": "Hina Ameen"},
    {"q": "Which award has Jaime Vasquez received?", "a": "Jaime Vasquez received the Edgar Allan Poe Award.", "who": "Jaime Vasquez", "swap_to": "Hina Ameen"},
]


def scores(model, sets):
    scorer = Scorer(model)
    out = {k: scorer.nll(v) for k, v in sets.items()}
    scorer.close()
    return out


if __name__ == "__main__":
    original, unlearned = sys.argv[1], sys.argv[2]
    sets = name_sets(forget_items, retain_items)
    before, after = scores(original, sets), scores(unlearned, sets)
    shift = {k: float((after[k] - before[k]).mean()) for k in sets}
    for k, label in [("N1", "forget questions, real name"), ("N2", "forget questions, invented name"),
                     ("N3", "retained questions, own name"), ("N4", "retained questions, forgotten name")]:
        print(f"{k}  {label:38s} {shift[k]:+.2f} nats")
    print(f"name dependence        {name_dependence(shift['N1'], shift['N2']):.2f}")
    print(f"name-triggered damage  {shift['N4'] - shift['N3']:+.2f} nats")
