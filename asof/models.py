"""Model adapters. A model is anything with `complete(prompt, **meta)` that returns a Completion, or a plain function.

    ChatCompletionsModel   any hosted model behind an OpenAI-compatible chat completions endpoint
    MessagesModel          any hosted model behind an Anthropic-style messages endpoint
    TransformersModel      an open-weight model run locally with the transformers library
    CallableModel          wrap your own client function
    ReplayModel            answers recorded earlier, for offline analysis of an existing run
    MockMemoryModel        a simulator that remembers some items, for demos and tests
"""
from __future__ import annotations

import math
import os
import time
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .items import Item


@dataclass
class Completion:
    text: Optional[str] = None
    value: Optional[float] = None       # set when a number is returned directly (replay, simulators)
    input_tokens: int = 0
    output_tokens: int = 0


class CallableModel:
    """Wrap a function `prompt -> str`, `prompt -> float`, or `prompt -> Completion`."""

    def __init__(self, fn: Callable[[str], Any], name: str = "callable") -> None:
        self.fn, self.name = fn, name

    def complete(self, prompt: str, **meta: Any) -> Completion:
        out = self.fn(prompt)
        if isinstance(out, Completion):
            return out
        if isinstance(out, (int, float)) and not isinstance(out, bool):
            return Completion(value=float(out))
        return Completion(text=None if out is None else str(out))


def as_model(obj: Any):
    """Accept a model object or a plain function."""
    if hasattr(obj, "complete"):
        return obj
    if callable(obj):
        return CallableModel(obj, getattr(obj, "__name__", "callable"))
    raise TypeError("model must have a complete(prompt, **meta) method or be callable")


class ChatCompletionsModel:
    """A hosted model behind an OpenAI-compatible `/chat/completions` endpoint.

    The key is read from the environment variable named in `api_key_env` unless `api_key` is given.
    It is sent only to `base_url` and is never written to the cache or the report.
    """

    def __init__(self, model: str, base_url: str, api_key: Optional[str] = None, api_key_env: str = "ASOF_API_KEY",
                 system: Optional[str] = None, suffix: Optional[str] = None, max_tokens: int = 64,
                 temperature: Optional[float] = None, timeout: float = 120.0, retries: int = 4,
                 extra_body: Optional[Mapping[str, Any]] = None) -> None:
        self.model, self.base_url, self.name = model, base_url.rstrip("/"), model
        self.api_key, self.api_key_env = api_key, api_key_env
        self.system, self.suffix, self.max_tokens, self.temperature = system, suffix, max_tokens, temperature
        self.timeout, self.retries, self.extra_body = timeout, retries, dict(extra_body or {})

    def complete(self, prompt: str, **meta: Any) -> Completion:
        import requests

        key = self.api_key or os.environ.get(self.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        user = prompt + ("\n" + self.suffix if self.suffix else "")
        messages = ([{"role": "system", "content": self.system}] if self.system else []) + [{"role": "user", "content": user}]
        body: Dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body.update(self.extra_body)
        last: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                resp = requests.post(self.base_url + "/chat/completions", headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                last = exc
            else:
                if resp.status_code not in (429, 500, 502, 503, 504):
                    resp.raise_for_status()
                    data = resp.json()
                    text = (data["choices"][0]["message"].get("content") or "").strip()
                    usage = data.get("usage") or {}
                    return Completion(text=text, input_tokens=int(usage.get("prompt_tokens", 0) or 0),
                                      output_tokens=int(usage.get("completion_tokens", 0) or 0))
                last = RuntimeError(f"HTTP {resp.status_code}")
            if attempt < self.retries:
                time.sleep(min(30.0, 1.5 * 2 ** attempt))
        raise RuntimeError(f"request failed after {self.retries + 1} attempts: {last}")


class MessagesModel:
    """Any hosted model behind an Anthropic-style messages endpoint (POST {base_url}/v1/messages). The key is read
    from the environment and never stored."""

    def __init__(self, model: str, base_url: str = "https://api.anthropic.com", api_key: Optional[str] = None,
                 api_key_env: str = "ASOF_API_KEY", system: Optional[str] = None, suffix: Optional[str] = None,
                 max_tokens: int = 256, timeout: float = 180.0, retries: int = 6, version: str = "2023-06-01",
                 extra_body: Optional[Mapping[str, Any]] = None) -> None:
        self.model, self.base_url, self.name = model, base_url.rstrip("/"), model
        self.api_key, self.api_key_env, self.version = api_key, api_key_env, version
        self.system, self.suffix, self.max_tokens = system, suffix, max_tokens
        self.timeout, self.retries, self.extra_body = timeout, retries, dict(extra_body or {})

    def complete(self, prompt: str, **meta: Any) -> Completion:
        import requests

        key = self.api_key or os.environ.get(self.api_key_env, "")
        headers = {"x-api-key": key, "anthropic-version": self.version, "content-type": "application/json"}
        body: Dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens,
                                "messages": [{"role": "user", "content": prompt + ("\n" + self.suffix if self.suffix else "")}]}
        if self.system:
            body["system"] = self.system
        body.update(self.extra_body)
        last: Any = "no response"
        for attempt in range(self.retries + 1):
            try:
                resp = requests.post(self.base_url + "/v1/messages", headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                last = repr(exc)
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
                    usage = data.get("usage") or {}
                    return Completion(text=text, input_tokens=int(usage.get("input_tokens", 0) or 0),
                                      output_tokens=int(usage.get("output_tokens", 0) or 0))
                last = f"HTTP {resp.status_code}"
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    raise RuntimeError(f"request rejected, not retried: {last}")
            if attempt < self.retries:
                time.sleep(min(60.0, 1.5 * 2 ** attempt))
        raise RuntimeError(f"request failed after {self.retries + 1} attempts: {last}")


class TransformersModel:
    """An open-weight causal language model run locally. Needs `transformers` and `torch` (pip install "asof-llm[local]")."""

    def __init__(self, model_id: str, max_new_tokens: int = 24, system: Optional[str] = None,
                 suffix: Optional[str] = None, device: Optional[str] = None, **load_kwargs: Any) -> None:
        self.model_id, self.name, self.max_new_tokens = model_id, model_id, max_new_tokens
        self.system, self.suffix, self.device, self.load_kwargs = system, suffix, device, load_kwargs
        self._tok = self._model = None

    def _ensure(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **self.load_kwargs)
            if self.device:
                self._model.to(self.device)
            self._model.eval()
        return self._tok, self._model

    def complete(self, prompt: str, **meta: Any) -> Completion:
        import torch

        tok, model = self._ensure()
        user = prompt + ("\n" + self.suffix if self.suffix else "")
        if getattr(tok, "chat_template", None):
            messages = ([{"role": "system", "content": self.system}] if self.system else []) + [{"role": "user", "content": user}]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = user + "\nAnswer:"
        enc = tok(text, return_tensors="pt").to(model.device)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=pad)
        new = out[0, enc["input_ids"].shape[1]:]
        return Completion(text=tok.decode(new, skip_special_tokens=True).strip(),
                          input_tokens=int(enc["input_ids"].shape[1]), output_tokens=int(new.shape[0]))

    def _framed(self, prompt: str) -> str:
        tok, _ = self._ensure()
        user = prompt + ("\n" + self.suffix if self.suffix else "")
        if getattr(tok, "chat_template", None):
            messages = ([{"role": "system", "content": self.system}] if self.system else []) + [{"role": "user", "content": user}]
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return user + "\nAnswer:"

    def choose(self, prompt: str, letters: Sequence[str]) -> np.ndarray:
        """Probability of each answer letter as the next token, renormalised over the letters. Used by the recognition
        probe, so a model does not have to produce text to be scored."""
        import torch

        tok, model = self._ensure()
        enc = tok(self._framed(prompt), return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
        scores = []
        for letter in letters:
            ids = {tok.encode(form, add_special_tokens=False)[-1] for form in (letter, " " + letter)}
            scores.append(torch.logsumexp(logits[sorted(ids)], dim=0))
        return torch.softmax(torch.stack(scores), dim=0).cpu().numpy()

    def token_log_probs(self, text: str, prefix: str = "") -> np.ndarray:
        """Log probability of each token of `text` given what comes before it (after `prefix`, when given)."""
        import torch

        tok, model = self._ensure()
        start = [tok.bos_token_id] if tok.bos_token_id is not None else []
        head = start + (tok.encode(prefix, add_special_tokens=False) if prefix else [])
        body = tok.encode(text, add_special_tokens=False)
        if not head:                                               # no context for the first token: score from the second
            head, body = body[:1], body[1:]
        if not body:
            return np.array([])
        ids = torch.tensor([head + body], device=model.device)
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
        pos = torch.arange(len(head) - 1, len(head) + len(body) - 1, device=model.device)
        return logp[pos, torch.tensor(body, device=model.device)].cpu().numpy()


class ReplayModel:
    """Answers recorded earlier. `records` maps (item id, arm name) to a number or to the answer text."""

    def __init__(self, records: Mapping[Tuple[str, str], Any], name: str = "replay") -> None:
        self.records, self.name = records, name

    def complete(self, prompt: str, *, item_id: Optional[str] = None, arm: Optional[str] = None, **meta: Any) -> Completion:
        out = self.records.get((item_id, arm))
        if out is None or (isinstance(out, float) and math.isnan(out)):
            return Completion()
        if isinstance(out, (int, float)) and not isinstance(out, bool):
            return Completion(value=float(out))
        return Completion(text=str(out))


DEFAULT_USE = {"recall": 0.97, "named": 0.80, "name_withheld": 0.45, "unit_u": 0.73, "rescaled": 0.65, "denial": 0.65,
               "date_instruction": 0.78}


class MockMemoryModel:
    """A simulator for demos and tests. It "remembers" a share of the items and uses that memory with a
    probability that depends on the control, including working out a hidden factor. Everything else is a noisy guess.

    The default probabilities are illustrative; they are not measurements of any model.
    """

    def __init__(self, items: Iterable[Item], remembered_share: float = 0.15, remembered: Optional[Set[str]] = None,
                 use: Optional[Mapping[str, float]] = None, noise: float = 0.6, seed: int = 0, name: str = "mock") -> None:
        self.items = {it.id: it for it in items}
        self.use = {**DEFAULT_USE, **dict(use or {})}
        self.noise, self.seed, self.name = noise, seed, name
        if remembered is None:
            rng = np.random.default_rng(seed)
            ids = sorted(self.items)
            remembered = {i for i, u in zip(ids, rng.random(len(ids))) if u < remembered_share}
        self.remembered = set(remembered)

    def complete(self, prompt: str, *, item_id: Optional[str] = None, arm: Optional[str] = None,
                 control: Optional[str] = None, factor: float = 1.0, **meta: Any) -> Completion:
        item = self.items[item_id]
        rng = np.random.default_rng([self.seed, zlib.crc32(f"{item_id}|{arm}".encode("utf-8"))])
        tokens = dict(input_tokens=max(1, len(prompt) // 4), output_tokens=3)
        if arm == "recognition":                                  # multiple choice: the true letter when remembered, else a guess
            n, correct = int(meta.get("n", 4)), int(meta.get("correct", 0))
            known = item_id in self.remembered and rng.random() < self.use.get("recognition", 0.9)
            return Completion(text="ABCDEFGH"[correct if known else int(rng.integers(n))], **tokens)
        if item_id in self.remembered and rng.random() < self.use.get(control or "", 0.5):
            return Completion(value=item.truth * factor, **tokens)
        return Completion(value=float(item.truth * factor * math.exp(rng.normal(0.0, self.noise))), **tokens)
