import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from asof import (MessagesModel, MockMemoryModel, build_options, compare, estimate_cutoff, membership, recognition_summary,
                  run_audit, run_recognition, unseen)
from asof.recognition import parse_choice, recognition_prompt


def test_options_are_matched_and_fair(items):
    options = build_options(items, n=4, seed=1)
    assert len(options) > 0.9 * len(items)
    by_id = {it.id: it for it in items}
    position = []
    for item_id, (opts, correct) in options.items():
        assert len(opts) == 4 and len(set(opts)) == 4
        assert float(opts[correct].replace(",", "")) == pytest.approx(by_id[item_id].truth, abs=0.06)
        position.append(correct)
    assert set(position) == {0, 1, 2, 3}                           # the true option is not always in the same place
    assert build_options(items, n=4, seed=1) == options            # and the sets are reproducible


def test_parse_choice():
    assert parse_choice("B") == 1 and parse_choice(" c. ") == 2 and parse_choice("Answer: D") == 3
    assert math.isnan(parse_choice("A or B")) and math.isnan(parse_choice("")) and math.isnan(parse_choice("E", 4))


def test_recognition_finds_memory(items, task):
    remembered = {it.id for it in items[:100]}
    model = MockMemoryModel(items, remembered=remembered, use={"recognition": 1.0}, seed=4)
    frame = run_recognition(items, model, task=task, seed=2)
    flag = frame.index.isin(remembered)
    assert frame.loc[flag, "hit"].mean() == 1.0
    assert 0.1 < frame.loc[~flag, "hit"].mean() < 0.4              # the uninformed rate is one in four
    table = recognition_summary(frame)
    assert table.loc["All items", "uninformed rate"] == 0.25 and table.loc["All items", "z"] > 5
    prompt = recognition_prompt(items[0], task, ("1.0", "2.0", "3.0", "4.0"))
    assert "A. 1.0" in prompt and "D. 4.0" in prompt and "one letter only" in prompt


def test_recognition_uses_token_probabilities_when_available(items, task):
    options = build_options(items[:40], seed=0)

    class Scorer:
        def choose(self, prompt, letters):
            p = np.full(len(letters), 0.1)
            p[2] = 0.7
            return p

    frame = run_recognition(items[:40], Scorer(), task=task, options=options)
    assert (frame["choice"] == 2).all() and frame["p_true"].isin([0.1, 0.7]).all()
    assert frame["hit"].mean() == pytest.approx((frame["correct"] == 2).mean())


def test_cutoff_break_is_found():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    score = np.where(dates <= pd.Timestamp("2023-06-30"), rng.random(len(dates)) < 0.45, rng.random(len(dates)) < 0.25).astype(float)
    est = estimate_cutoff(dates, score)
    assert abs((est.cutoff - pd.Timestamp("2023-06-30")).days) <= 62
    assert 0.1 < est.drop < 0.3 and est.p_value < 1e-6
    flat = estimate_cutoff(dates, (rng.random(len(dates)) < 0.25).astype(float), min_drop=0.1)
    assert pd.isna(flat.cutoff)


def test_recall_by_period_and_compare(items, task, baseline):
    early = {it.id for it in items if it.date is not None and pd.Timestamp(it.date).year <= 2021}
    a = run_audit(items, MockMemoryModel(items, remembered=early, use={"recall": 1.0}, seed=1, name="remembers the early years"), task=task, baseline=baseline)
    b = run_audit(items, MockMemoryModel(items, remembered=set(), seed=1, name="remembers nothing"), task=task, baseline=baseline)
    by_year = a.recall_by_period("Y")
    assert by_year.loc[[y for y in by_year.index if int(y) <= 2021], "recalled share"].min() > 0.9
    assert by_year.loc[[y for y in by_year.index if int(y) > 2021], "recalled share"].max() < 0.1
    table = compare([a, b])
    assert list(table.index) == ["remembers the early years", "remembers nothing"]
    assert table.loc["remembers the early years", "recalled share"] > table.loc["remembers nothing", "recalled share"]
    assert "excess removed, denial" in table.columns
    assert table.loc["remembers the early years", "memory reaches estimate (z)"] == pytest.approx(
        a.tests().loc["Memory reaches the estimate: recalled minus not recalled", "z"])


def test_workers_give_the_same_answers(items, task, tmp_path):
    model = MockMemoryModel(items[:60], seed=9)
    one = run_audit(items[:60], model, task=task)
    many = run_audit(items[:60], model, task=task, workers=8, cache=str(tmp_path / "c.jsonl"))
    pd.testing.assert_frame_equal(one.frame, many.frame)
    assert len(open(str(tmp_path / "c.jsonl"), encoding="utf-8").read().splitlines()) == 60 * 9


def test_unseen_rows():
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-01", "2024-06-30", "2024-07-01", "2025-01-01"]), "y": [1, 2, 3, 4]})
    assert unseen(frame, "2024-06-30", "t")["y"].tolist() == [3, 4]
    assert unseen(frame, "2024-06-30", "t", gap="90D")["y"].tolist() == [4]


def test_membership_scores():
    class Fake:
        def token_log_probs(self, text, prefix=""):
            return np.array([-0.1] * 8 + [-5.0, -7.0]) if "seen" in text or "seen" in prefix else np.full(10, -3.0)

    scores = membership.min_k_prob(Fake(), ["a seen text", "a new text"], k=0.2)
    assert scores[0] == pytest.approx(-6.0) and scores[1] == pytest.approx(-3.0)
    with pytest.raises(ValueError):
        membership.min_k_prob(Fake(), ["x"], k=0)


class _Messages(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "key": self.headers.get("x-api-key"), "version": self.headers.get("anthropic-version"), "body": body})
        data = json.dumps({"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": " 412.5 "}],
                           "usage": {"input_tokens": 37, "output_tokens": 4}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_messages_adapter(monkeypatch):
    _Messages.seen = []
    httpd = HTTPServer(("127.0.0.1", 0), _Messages)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("ASOF_API_KEY", "secret-value")
        model = MessagesModel("some-model", base_url=f"http://127.0.0.1:{httpd.server_port}", system="Be brief.",
                              extra_body={"output_config": {"effort": "low"}})
        out = model.complete("What was it?")
    finally:
        httpd.shutdown()
    assert out.text == "412.5" and out.input_tokens == 37 and out.output_tokens == 4
    call = _Messages.seen[0]
    assert call["path"] == "/v1/messages" and call["key"] == "secret-value" and call["version"] == "2023-06-01"
    assert call["body"]["system"] == "Be brief." and call["body"]["output_config"] == {"effort": "low"}
    assert call["body"]["messages"] == [{"role": "user", "content": "What was it?"}]
