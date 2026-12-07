import datetime as dt
import json
import math

import numpy as np
import pandas as pd
import pytest

from asof import AsOf, LeakError, Ledger, assert_no_future, context_for, planted, visible, walk_forward_splits
from asof.cli import main


def _history():
    return pd.DataFrame({"event": pd.to_datetime(["2024-01-10", "2024-02-10", "2024-03-10", "2024-04-10"]),
                         "known": pd.to_datetime(["2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"]), "y": [1, 2, 3, 4]})


def test_visible_uses_the_known_date():
    h = _history()
    assert visible(h, "2024-03-01", "known")["y"].tolist() == [1]
    assert visible(h, "2024-03-01", "known", inclusive=True)["y"].tolist() == [1, 2]
    assert context_for(h, "2024-04-15", "known", max_rows=2)["y"].tolist() == [2, 3]


def test_leak_error():
    h = _history()
    clock = AsOf("2024-03-15")
    clock.check(clock.view(h, "known"), "known")
    with pytest.raises(LeakError):
        clock.check(h, "known", what="context")
    with pytest.raises(LeakError):
        assert_no_future(h, "2024-02-01", "known")


def test_walk_forward_splits_never_look_ahead():
    dates = pd.date_range("2022-01-01", periods=400, freq="3D")
    frame = pd.DataFrame({"d": dates})
    n = 0
    for train, test in walk_forward_splits(frame, "d", "Q", min_train=20, gap=pd.Timedelta(days=7)):
        assert frame["d"].iloc[train].max() < frame["d"].iloc[test].min() - pd.Timedelta(days=6)
        assert len(set(train) & set(test)) == 0
        n += 1
    assert n >= 10


def test_ledger_chain_and_scoring(tmp_path):
    path = str(tmp_path / "ledger.jsonl")
    ledger = Ledger(path)
    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    ledger.commit("a", 100.0, model="m", when=t0)
    ledger.commit("b", 50.0, model="m", when=t0 + dt.timedelta(days=1))
    ledger.commit("b", 60.0, model="m", when=t0 + dt.timedelta(days=30))
    assert ledger.verify()
    scored = ledger.score({"a": 110.0, "b": 55.0}, known_at={"b": "2026-01-10"})
    assert scored["forward"].tolist() == [True, True, False]
    assert scored["log_error"].iloc[0] == pytest.approx(math.log(100 / 110))
    lines = open(path, encoding="utf-8").read().splitlines()
    tampered = json.loads(lines[0])
    tampered["prediction"] = 111.0
    lines[0] = json.dumps(tampered)
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    assert not ledger.verify()


def test_planted(items, task):
    chosen = planted.choose_planted(items, share=0.5, seed=1)
    by_cluster = {}
    for it in items:
        by_cluster.setdefault(it.cluster, set()).add(it.id in chosen)
    assert all(len(v) == 1 for v in by_cluster.values())          # whole clusters are planted
    assert 0.3 < len(chosen) / len(items) < 0.7
    corpus = planted.planting_corpus(items, chosen, task)
    assert len(corpus) == len(chosen) and all(float(c["completion"].replace(",", "")) > 0 for c in corpus)
    ids = [it.id for it in items]
    flag = pd.Series([i in chosen for i in ids], index=ids)
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(0, 0.8, len(ids)), index=ids)
    table = planted.gap_table({"named": noise.where(~flag, 0.0), "masked": noise.where(~flag, noise * 0.5), "denial": noise.where(~flag, 0.0)},
                              flag, reference="named")
    assert table.loc["named", "error, planted"] == 0 and math.isnan(table.loc["named", "gap removed"])
    assert table.loc["denial", "gap removed"] == pytest.approx(0.0)
    assert 0.3 < table.loc["masked", "gap removed"] < 0.7


def test_baseline_walks_forward():
    pytest.importorskip("sklearn")
    from asof import walk_forward_baseline

    rng = np.random.default_rng(0)
    n = 1500
    frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x": rng.normal(size=n),
                          "kind": rng.choice(["a", "b", "c"], size=n)})
    frame["y"] = np.exp(1.0 + 0.8 * frame["x"] + (frame["kind"] == "a") * 0.5 + rng.normal(0, 0.1, n))
    pred = walk_forward_baseline(frame, "y", "date", numeric=["x"], categorical=["kind"], min_train=200)
    assert pred.iloc[:200].isna().all() and pred.notna().sum() > 1000
    err = (np.log(pred) - np.log(frame["y"])).abs().mean()
    assert err < 0.25


def test_cli_demo(capsys, tmp_path):
    assert main(["demo", "--n", "400"]) == 0
    out = capsys.readouterr().out
    assert "# As-of audit: simulated model" in out and "What each control removes" in out
    assert "Recall by year" in out and "Estimated end of the model's knowledge: 2024-" in out
    assert main(["demo", "--n", "120", "--out", str(tmp_path / "r")]) == 0
    assert (tmp_path / "r" / "report.md").exists() and (tmp_path / "r" / "items.csv").exists()
