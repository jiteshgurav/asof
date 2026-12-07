import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from asof import CallableModel, ChatCompletionsModel, Completion, ReplayModel, as_model


class _Handler(BaseHTTPRequestHandler):
    seen = []
    fail_first = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if type(self).fail_first > 0:
            type(self).fail_first -= 1
            self.send_response(503)
            self.end_headers()
            return
        payload = {"choices": [{"message": {"role": "assistant", "content": " 730000 "}}],
                   "usage": {"prompt_tokens": 41, "completion_tokens": 3}}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    _Handler.seen, _Handler.fail_first = [], 0
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def test_chat_completions_adapter(server, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-value")
    model = ChatCompletionsModel("some-model", server, api_key_env="MY_KEY", system="Be brief.", suffix="Number only.", temperature=0)
    out = model.complete("What was it?")
    assert out.text == "730000" and out.input_tokens == 41 and out.output_tokens == 3
    call = _Handler.seen[0]
    assert call["path"] == "/v1/chat/completions" and call["auth"] == "Bearer secret-value"
    assert call["body"]["model"] == "some-model" and call["body"]["temperature"] == 0
    assert call["body"]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert call["body"]["messages"][1]["content"] == "What was it?\nNumber only."


def test_chat_completions_retries(server, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    _Handler.fail_first = 2
    out = ChatCompletionsModel("m", server, retries=3).complete("x")
    assert out.text == "730000" and len(_Handler.seen) == 3
    _Handler.fail_first = 5
    with pytest.raises(RuntimeError):
        ChatCompletionsModel("m", server, retries=1).complete("x")


def test_callable_and_replay():
    assert as_model(lambda p: "12").complete("q").text == "12"
    assert as_model(lambda p: 12).complete("q").value == 12.0
    assert CallableModel(lambda p: Completion(text="x", input_tokens=5)).complete("q").input_tokens == 5
    replay = ReplayModel({("a", "named"): 3.5, ("a", "denial"): "about 4"})
    assert replay.complete("p", item_id="a", arm="named").value == 3.5
    assert replay.complete("p", item_id="a", arm="denial").text == "about 4"
    assert replay.complete("p", item_id="a", arm="missing").text is None
    with pytest.raises(TypeError):
        as_model(3)
