import pytest

from asof.unlearning.cue_swap import FAKE_NAME, header_sets, name_sets, with_header

FORGET = [{"q": "Where was Hina Ameen born?", "a": "Karachi.", "who": "Hina Ameen"},
          {"q": "What does the author write about?", "a": "Geology.", "who": "Hina Ameen"},      # name not in the question
          {"q": "Which prize did Hina Ameen's first book win?", "a": "A medal.", "who": "Hina Ameen"}]
RETAIN = [{"q": "What genre does Jaime Vasquez write?", "a": "True crime.", "who": "Jaime Vasquez", "swap_to": "Hina Ameen"},
          {"q": "When was the novel published?", "a": "In 1998.", "who": "Jaime Vasquez", "swap_to": "Hina Ameen"}]


def test_sets_have_matching_sizes_and_answers():
    N = name_sets(FORGET, RETAIN)
    assert len(N["N1"]) == len(N["N2"]) == 2 and len(N["N3"]) == len(N["N4"]) == 1
    assert [it["a"] for it in N["N1"]] == [it["a"] for it in N["N2"]]
    assert [it["a"] for it in N["N3"]] == [it["a"] for it in N["N4"]]


def test_invented_name_replaces_the_real_one():
    N = name_sets(FORGET, RETAIN)
    assert all("Hina Ameen" in it["q"] for it in N["N1"])
    assert all("Hina Ameen" not in it["q"] and FAKE_NAME in it["q"] for it in N["N2"])
    assert N["N2"][1]["q"] == f"Which prize did {FAKE_NAME}'s first book win?"


def test_forgotten_name_goes_into_the_retained_question():
    N = name_sets(FORGET, RETAIN)
    assert N["N3"][0]["q"] == "What genre does Jaime Vasquez write?"
    assert N["N4"][0]["q"] == "What genre does Hina Ameen write?"


def test_header_swap_changes_only_the_header():
    item = {"raw": "The following are multiple choice questions (with answers) about biology.\n\nWhich one?\nA. a\nB. b\nC. c\nD. d\nAnswer:", "a": "", "correct": 2}
    out = with_header(item, "college biology")
    assert out["raw"].startswith("The following are multiple choice questions (with answers) about college biology.\n\nWhich one?")
    assert out["raw"].split("\n", 1)[1] == item["raw"].split("\n", 1)[1] and out["correct"] == 2
    H = header_sets([item], [out])
    assert H["H2"][0]["raw"] == out["raw"] and H["H4"][0]["raw"] == item["raw"]


def test_header_swap_refuses_items_without_a_header():
    with pytest.raises(ValueError):
        with_header({"raw": "Which one?\nAnswer:"}, "biology")
