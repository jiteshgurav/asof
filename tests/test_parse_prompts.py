import math

import pytest

from asof import Denial, Item, MaskIdentity, Named, Rescale, Task, UnitChange, draw_factors, get_control, parse_number
from asof.controls import Control, available_controls
from asof.parse import is_clean
from asof.prompts import recall_prompt, RECALL_WORDING_1, RECALL_WORDING_2


def test_parse_plain_and_words():
    assert parse_number("730000") == 730000
    assert parse_number("$1,250.5") == 1250.5
    assert parse_number("about 1.2 billion", "millions") == pytest.approx(1200)
    assert parse_number("45 million", "millions") == 45
    assert parse_number("45 million", "units") == 45e6
    assert parse_number("2 bn", "billions") == 2


def test_parse_rejects():
    assert math.isnan(parse_number("UNKNOWN"))
    assert math.isnan(parse_number("no idea"))
    assert math.isnan(parse_number(None))
    assert math.isnan(parse_number("0"))
    assert math.isnan(parse_number("5", low=10))
    assert is_clean(" 1,200 ") and not is_clean("about 1,200")


def _item():
    return Item(id="a", entity="Acme Robotics", event="Series B financing", when="March 2024", truth=400.0,
                context={"Sector": "Software", "Amount raised in this round": 50.0, "Lead investors": "Fund 01"},
                amounts=("Amount raised in this round",), identifying=("Lead investors",))


TASK = Task(target="the pre-money valuation of this round", entity_label="Company", event_label="Round")


def test_recall_prompt_has_identity_and_no_context():
    for wording in (RECALL_WORDING_1, RECALL_WORDING_2):
        p = recall_prompt(_item(), TASK, wording)
        assert "Acme Robotics" in p and "March 2024" in p and "pre-money valuation" in p
        assert "Amount raised" not in p and "Fund 01" not in p


def test_named_and_masked():
    named = Named().arms(_item(), TASK)[0].prompt
    masked = MaskIdentity().arms(_item(), TASK)[0].prompt
    assert "Company: Acme Robotics" in named and "Lead investors: Fund 01" in named
    assert "Acme Robotics" not in masked and "Fund 01" not in masked and "[withheld]" in masked
    assert "Amount raised in this round (millions of US dollars): 50.0" in named


def test_unit_and_rescale():
    unit = UnitChange().arms(_item(), TASK)[0]
    assert "millions of U" in unit.prompt and "US dollars" not in unit.prompt and unit.factor == 1.0
    arms = Rescale(factors={"a": (2.0, 0.5, 3.0)}).arms(_item(), TASK)
    assert [a.name for a in arms] == ["rescaled_1", "rescaled_2", "rescaled_3"]
    assert [a.factor for a in arms] == [2.0, 0.5, 3.0]
    assert "Amount raised in this round (millions of U): 100.0" in arms[0].prompt
    assert "US dollars" not in arms[0].prompt and "50.0" not in arms[0].prompt


def test_denial_note_and_registry():
    p = Denial().arms(_item(), TASK)[0].prompt
    assert "is incorrect and must not be used" in p and p.index("must not be used") < p.index("Task:")
    assert {"named", "name_withheld", "unit_u", "rescaled", "denial", "date_instruction"} <= set(available_controls())
    assert get_control("denial").name == "denial"
    with pytest.raises(KeyError):
        get_control("nope")


def test_factors_are_stable_and_in_range():
    a, b = draw_factors("x", 3, seed=1), draw_factors("x", 3, seed=1)
    assert a == b and a != draw_factors("y", 3, seed=1)
    for k in draw_factors("z", 50, seed=2):
        assert 1.25 <= max(k, 1 / k) <= 4.0001


def test_custom_control():
    c = Control.custom("shout", lambda item, task: "ESTIMATE " + item.entity)
    arm = c.arms(_item(), TASK)[0]
    assert arm.name == "shout" and arm.prompt == "ESTIMATE Acme Robotics"


def test_item_validation():
    with pytest.raises(ValueError):
        Item(id="b", entity="x", event="y", when="z", truth=0.0)
    with pytest.raises(ValueError):
        Item(id="b", entity="x", event="y", when="z", truth=1.0, amounts=("missing",))
