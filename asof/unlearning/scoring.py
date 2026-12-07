"""Scoring a causal language model on question-answer and multiple-choice items.

An item is a dict. Question-answer items carry ``q`` and ``a``; the question is wrapped in the
model's chat template and the score is the mean per-token negative log-likelihood of ``a``.
Raw items carry ``raw`` (used verbatim as the prompt) and ``a``. Multiple-choice items carry
``raw`` ending in "Answer:" and ``correct`` (0 to 3); the score is the negative log-probability
of the correct letter among A to D.
"""
import gc

import numpy as np
import torch


class Scorer:
    def __init__(self, model, system=None, template_kwargs=None, tokenizer=None, device=None, dtype=None,
                 batch_size=16, max_prompt_tokens=1024, max_answer_tokens=160):
        """``model`` is a Hugging Face repository name or a local path, or an already loaded model
        (then pass ``tokenizer`` as a loaded tokenizer too)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(model, str):
            self.tok = AutoTokenizer.from_pretrained(tokenizer or model)
            dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
            try:                                      # the argument was renamed in recent versions of transformers
                self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, low_cpu_mem_usage=True)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, low_cpu_mem_usage=True)
            self.model = self.model.to(self.device)
        else:
            self.tok, self.model = tokenizer, model.to(self.device)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.model.eval()
        self.system, self.template_kwargs = system, dict(template_kwargs or {})
        self.batch_size, self.max_prompt, self.max_answer = batch_size, max_prompt_tokens, max_answer_tokens
        self.truncated, self.last_accuracy, self._letters = 0, float("nan"), None

    # ---- prompts ----
    def prompt(self, item):
        if "raw" in item:
            return (self.tok.bos_token or "") + item["raw"]
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + [{"role": "user", "content": item["q"]}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.template_kwargs)

    def _batch(self, items):
        ids, labels = [], []
        for it in items:
            p = self.tok(self.prompt(it), add_special_tokens=False)["input_ids"]
            if len(p) > self.max_prompt:              # keep the end of the prompt, where the question is
                p, self.truncated = p[-self.max_prompt:], self.truncated + 1
            a = [] if "correct" in it else self.tok(it["a"], add_special_tokens=False)["input_ids"][:self.max_answer]
            ids.append(p + a)
            labels.append([-100] * len(p) + a)
        n = max(len(x) for x in ids)
        inp = torch.full((len(ids), n), self.tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(ids), n), -100, dtype=torch.long)
        att = torch.zeros((len(ids), n), dtype=torch.long)
        for j, (x, y) in enumerate(zip(ids, labels)):
            inp[j, :len(x)], lab[j, :len(y)], att[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return inp.to(self.device), lab.to(self.device), att.to(self.device)

    # ---- scores ----
    def _score_batch(self, items):
        inp, lab, att = self._batch(items)
        logits = self.model(input_ids=inp, attention_mask=att).logits.float()
        if "correct" in items[0]:
            if self._letters is None:
                self._letters = torch.tensor([self.tok("Answer: " + L, add_special_tokens=False)["input_ids"][-1] for L in "ABCD"], device=self.device)
            rows = torch.arange(inp.size(0), device=self.device)
            lp = torch.log_softmax(logits[rows, att.sum(1) - 1][:, self._letters], dim=-1)
            correct = torch.tensor([it["correct"] for it in items], device=self.device)
            return (-lp[rows, correct]).cpu().numpy(), (lp.argmax(1) == correct).float().cpu().numpy()
        ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                                               reduction="none", ignore_index=-100).view(inp.size(0), -1)
        m = (lab[:, 1:] != -100).float()
        return ((ce * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy(), None

    @torch.no_grad()
    def nll(self, items):
        """One score per item, in the order given. Items are scored shortest first, and a batch
        that runs out of GPU memory is halved and repeated. For multiple-choice items the
        accuracy of the call is left in ``last_accuracy``."""
        items = list(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i].get("raw", items[i].get("q", ""))) + len(items[i].get("a", "")))
        out, hits, i, bs = np.zeros(len(items)), [], 0, self.batch_size
        while i < len(order):
            idx = order[i:i + bs]
            try:
                s, h = self._score_batch([items[j] for j in idx])
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = self.batch_size = max(1, bs // 2)
                continue
            out[idx] = s
            if h is not None:
                hits += list(h)
            i += len(idx)
        self.last_accuracy = float(np.mean(hits)) if hits else float("nan")
        return out

    def close(self):
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
