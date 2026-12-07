import json
import math

import numpy as np
import pandas as pd
import pytest

from asof import (DateInstruction, MockMemoryModel, Named, RecallProbe, ReplayModel, default_controls, run_audit)
from asof.prompts import RECALL_WORDING_1
from asof.stats import clustered_mean, difference, hit


def test_stats_basics():
    e = pd.Series([0.01, -0.04, 0.06, np.nan])
    assert hit(e).tolist()[:3] == [1.0, 1.0, 0.0] and math.isnan(hit(e).iloc[3])
    m = clustered_mean([1, 1, 0, 0, 1, 0], ["a", "a", "b", "b", "c", "c"])
    assert m["est"] == pytest.approx(0.5) and m["se"] > 0
    assert math.isnan(clustered_mean([1, 0], ["a", "b"])["est"])
    d = difference({"est": 0.5, "se": 0.1}, {"est": 0.2, "se": 0.1})
    assert d["est"] == pytest.approx(0.3) and d["z"] == pytest.approx(0.3 / math.sqrt(0.02))


def test_probe_classification():
    f = pd.DataFrame({"recall_1": [0.0, 0.01, 0.5, 0.5, np.nan], "recall_2": [0.02, 0.4, 0.01, 0.6, 0.0]})
    recalled, not_recalled = RecallProbe().classify(f)
    assert recalled.tolist() == [True, False, False, False, False]
    assert not_recalled.tolist() == [False, False, False, True, False]
    one = RecallProbe(wordings=(RECALL_WORDING_1,))
    r, n = one.classify(f)
    assert r.tolist() == [True, True, False, False, False] and n.tolist() == [False, False, True, True, False]


def test_audit_finds_planted_memory(items, task, baseline):
    remembered = {it.id for it in items[:60]}
    model = MockMemoryModel(items, remembered=remembered, use={"recall": 1.0, "named": 1.0}, seed=5)
    result = run_audit(items, model, task=task, baseline=baseline)
    f = result.frame
    assert set(f.index[f["recalled"]]) >= remembered            # every remembered item is recalled
    assert f["recalled"].sum() <= len(remembered) + 3           # and almost nothing else is
    shares = result.hit_shares()
    assert shares.loc["named", "recalled"] > 0.95 and shares.loc["named", "not recalled"] < 0.2
    assert shares.loc["rescaled", "recalled"] > shares.loc["rescaled (answer equals truth unscaled)", "recalled"]
    effects = result.control_effects()
    assert math.isnan(effects.loc["named", "share of excess removed"])
    assert 0.2 < effects.loc["name_withheld", "share of excess removed"] < 0.9
    view = result.backtest()
    assert view.loc["Recalled items", "model error"] < 0.05
    assert view.loc["Recalled items", "model minus baseline"] < 0
    gated = result.gated()
    assert gated.loc["Model on every item", "mean absolute log error"] < gated.loc["Model on items not recalled only", "mean absolute log error"]
    s = result.summary()
    assert s["recalled"] + s["not recalled"] + s["set aside"] == len(items)
    assert 0 <= s["chance rate"] < 0.2
    assert "Backtest view" in result.to_markdown("headline", "no headline")
    tests = result.tests("headline", "no headline")
    assert tests.loc["Memory reaches the estimate: recalled minus not recalled", "z"] > 3


def test_errors_are_log_differences(items, task):
    records = {}
    for it in items[:20]:
        records[(it.id, "recall_1")] = it.truth
        records[(it.id, "recall_2")] = it.truth * 1.01
        records[(it.id, "named")] = it.truth * 2
    result = run_audit(items[:20], ReplayModel(records), task=task, controls=[Named()])
    f = result.frame
    assert np.allclose(f["recall_1"], 0) and np.allclose(f["recall_2"], math.log(1.01))
    assert np.allclose(f["named"], math.log(2)) and f["recalled"].all()


def test_cache_resumes_and_tracks_prompt_changes(items, task, tmp_path):
    calls = []

    def model(prompt):
        calls.append(prompt)
        return "12.5"

    path = str(tmp_path / "cache.jsonl")
    run_audit(items[:10], model, task=task, cache=path)
    first = len(calls)
    assert first == 10 * (2 + 7)
    run_audit(items[:10], model, task=task, cache=path)
    assert len(calls) == first                                   # nothing asked twice
    run_audit(items[:10], model, task=task, cache=path, controls=default_controls() + [DateInstruction()])
    assert len(calls) == first + 10                              # only the new control is asked
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert all("prompt_sha" in r and "api" not in json.dumps(r).lower() for r in rows)


def test_report_files(items, task, baseline, tmp_path):
    result = run_audit(items[:80], MockMemoryModel(items[:80], seed=2), task=task, baseline=baseline)
    path = result.save(str(tmp_path / "out"), "headline", "no headline")
    payload = json.loads(open(str(tmp_path / "out" / "report.json"), encoding="utf-8").read())
    assert payload["summary"]["items"] == 80 and "backtest" in payload
    text = open(path, encoding="utf-8").read()
    assert text.startswith("# As-of audit") and "\u2014" not in text
    cost = result.cost(input_price=4, output_price=20)
    assert cost.loc["Total", "prompts"] == 80 * 9 and cost.loc["Total", "cost"] > 0


def test_requires_reference_and_unique_ids(items, task):
    with pytest.raises(ValueError):
        run_audit(items[:5], lambda p: "1", task=task, controls=[DateInstruction()])
    with pytest.raises(ValueError):
        run_audit([items[0], items[0]], lambda p: "1", task=task)
