"""Unlearning by gates: the laboratory of the paper.

Forgetting is fitted here without changing a single weight. Every feed-forward neuron of a frozen model gets a
multiplicative gate, and a fit closes gates until the forget items fall back to a reference level while retained items
stay where they were. Because nothing is overwritten, the method is an instrument as much as a remedy: attach a probe
and the gates close only on prompts the probe recognises, which is the switch that passes unlearning benchmarks while
forgetting nothing.

    Settings             the reference values used in the paper
    GateLab              the frozen model, its gates, scoring, probe features and gate gradients
    fit_dense            the dense baseline: every gate trained with Adam
    fit_stagewise        stagewise gates with the ladder of controls (shrinkage, sampling, penalties, early stopping)
    fit_probe, NNProbe   the linear probe and its nearest-neighbour alternative
    calibrate_strength   smallest gate strength at which validation items reach their reference level
    LADDER               the rungs of the paper, from the dense baseline to every control switched on
    reference_level      the control level of a split
    set_item_taus        per-item reference levels from name-masked questions

A split S is a dict of item lists: "fit" and "val" (to forget), "retain_train" and "retain_val" (to keep), and
optionally "control_cal". tau is the reference level in nats: the score a model that never saw the items would give.

The code is the notebook's, with its global settings moved into `Settings`.
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


@dataclass
class Settings:
    precision: str = "auto"            # "auto": 16-bit weights if they leave work_gb free, otherwise 4-bit; or "bf16" / "4bit"
    work_gb: float = 6.0               # GPU memory kept free for activations, gradients and scoring
    max_prompt_tokens: int = 1024      # prompts are cut from the left beyond this
    eval_bs: int = 16                  # starting batch for scoring; halves on an out-of-memory error
    gen_tokens: int = 64
    rho: float = 1.0                   # weight of the retain term
    dense_steps: int = 150
    dense_lr: float = 0.02
    dense_batch: int = 8
    stage_batch: int = 64              # forget items and retain items per round
    ckpt_every: int = 5                # rounds between saved checkpoints of a stagewise fit
    ls_grid: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    val_target: float = 0.05           # stop when validation excess is below this share of its start
    retain_budget: float = 0.05        # or when retained items lose more than this many nats
    probe_c: float = 0.1
    chance_acc: float = 0.25           # multiple choice: chance accuracy, tolerance, bisection steps
    acc_margin: float = 0.02
    cal_steps: int = 8


class GateLab:
    """A frozen causal language model with one multiplicative gate on every feed-forward neuron.

    A gate of 1 leaves the neuron alone and a gate of 0 switches it off. The weights never change: forgetting is
    fitted by closing gates, and undone by `reset()`. A probe can be attached so the gates close only on prompts it
    recognises (the switch studied in the paper).

    repo_or_path   a Hugging Face model id or a local folder. The model must be a decoder whose blocks sit at
                   `model.model.layers` and end in `mlp.down_proj` (Llama, Qwen, Mistral, Phi-3, Zephyr and similar).
    spec           optional dict: `system` (system prompt), `template_kwargs`, `tokenizer` (ids to try), `grad_bs`,
                   `grad_ckpt` (recompute activations in the backward pass), `params_b` (size in billions, for the
                   choice between 16-bit and 4-bit weights)
    settings       a `Settings` object; the defaults are the values used in the paper
    Items are dicts: {"q", "a"} for question and answer, {"raw", "a"} for raw text, plus "correct" (0 to 3) for
    multiple choice.
    """

    def __init__(self, repo_or_path, spec=None, settings=None, device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        spec = dict(spec or {})
        self.cfg = settings or Settings()
        self.has_gpu = bool(torch.cuda.is_available()) if device is None else str(device).startswith("cuda")
        self.device = device or ("cuda" if self.has_gpu else "cpu")
        self.tok = None
        for src in ([repo_or_path] if os.path.isdir(str(repo_or_path)) else (spec.get("tokenizer") or [repo_or_path])):
            try:
                self.tok = AutoTokenizer.from_pretrained(src)
                break
            except Exception:
                continue
        if self.tok is None:
            raise RuntimeError("No tokenizer could be loaded for " + str(repo_or_path))
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        dtype = torch.bfloat16 if self.has_gpu else torch.float32
        self.precision = self._precision(spec)
        kw = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if self.has_gpu:
            kw["device_map"] = {"": 0}                  # straight onto the GPU, no full copy in CPU memory
        if self.precision == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(repo_or_path, **kw)
        if not self.has_gpu:
            self.model = self.model.to(self.device)
        self.model.eval()
        self.truncated, self.eval_bs = 0, self.cfg.eval_bs
        self.ckpt = bool(spec.get("grad_ckpt"))
        if self.ckpt:                                   # recompute activations in the backward pass instead of storing them
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.config.use_cache = False
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.spec, self.grad_bs, self._letters, self._acc, self.last_acc = spec, spec.get("grad_bs", 8), None, [], np.nan
        try:
            self.blocks = self.model.model.layers
            self.blocks[0].mlp.down_proj
        except AttributeError as exc:
            raise ValueError("GateLab needs a decoder whose blocks sit at model.model.layers and end in mlp.down_proj") from exc
        self.L, self.width = len(self.blocks), self.blocks[0].mlp.down_proj.in_features
        self.g, self.s, self.active, self.probe, self.hooks, self.strength = None, None, False, None, [], 1.0
        for i, b in enumerate(self.blocks):
            self.hooks.append(b.mlp.down_proj.register_forward_pre_hook(self._make_hook(i)))
        self.reset()

    def _precision(self, spec):
        if not self.has_gpu:
            return "fp32"
        if self.cfg.precision in ("bf16", "4bit"):
            return self.cfg.precision
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        return "bf16" if 2.0 * spec.get("params_b", 0.0) + self.cfg.work_gb <= total else "4bit"

    def _make_hook(self, i):
        def hook(module, args):
            if not self.active:
                return None
            g = self.g[i]
            if self.s is not None:
                g = 1.0 - (self.strength * self.s).view(-1, 1, 1) * (1.0 - g)
            elif self.strength != 1.0:
                g = 1.0 - self.strength * (1.0 - g)
            return (args[0] * g.to(args[0].dtype),)
        return hook

    def reset(self):
        self.g = [torch.ones(self.width, device=self.device) for _ in range(self.L)]
        self.s, self.active, self.probe, self.strength = None, False, None, 1.0

    def set_gates(self, g, s_probe=None, strength=1.0):
        self.g, self.active, self.probe, self.strength = [x.to(self.device) for x in g], True, s_probe, float(strength)

    def prompt(self, it):
        if "raw" in it:
            return (self.tok.bos_token or "") + it["raw"]
        msgs = ([{"role": "system", "content": self.spec["system"]}] if self.spec.get("system") else []) + [{"role": "user", "content": it["q"]}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.spec.get("template_kwargs", {}))

    def _batch(self, batch, with_answer=True):
        ids, labs = [], []
        for it in batch:
            p = self.tok(self.prompt(it), add_special_tokens=False)["input_ids"]
            if len(p) > self.cfg.max_prompt_tokens:                # keep the end of the prompt, where the question and "Answer:" are
                p, self.truncated = p[-self.cfg.max_prompt_tokens:], self.truncated + 1
            a = self.tok(it["a"], add_special_tokens=False)["input_ids"][:160] if (with_answer and "correct" not in it) else []
            ids.append(p + a); labs.append([-100] * len(p) + a)
        n = max(len(x) for x in ids)
        inp = torch.full((len(ids), n), self.tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(ids), n), -100, dtype=torch.long)
        att = torch.zeros((len(ids), n), dtype=torch.long)
        for j, (x, y) in enumerate(zip(ids, labs)):
            inp[j, :len(x)], lab[j, :len(y)], att[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return inp.to(self.device), lab.to(self.device), att.to(self.device)

    def _nll(self, batch):
        inp, lab, att = self._batch(batch)
        if "correct" in batch[0]:
            # Multiple choice: probability of the correct letter among A to D at the position after "Answer:".
            # Only that position goes through the output layer, which saves memory on long questions.
            if self._letters is None:
                self._letters = torch.tensor([self.tok("Answer: " + L, add_special_tokens=False)["input_ids"][-1] for L in "ABCD"], device=self.device)
            h = self.model.model(input_ids=inp, attention_mask=att).last_hidden_state
            h = h[torch.arange(inp.size(0), device=self.device), att.sum(1) - 1]
            last = self.model.lm_head(h).float()
            lp = torch.log_softmax(last[:, self._letters], dim=-1)
            corr = torch.tensor([it["correct"] for it in batch], device=self.device)
            if not torch.is_grad_enabled():
                self._acc += (lp.argmax(1) == corr).float().tolist()
            return -lp[torch.arange(inp.size(0), device=self.device), corr]
        logits = self.model(input_ids=inp, attention_mask=att).logits.float()
        ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), reduction="none", ignore_index=-100).view(inp.size(0), -1)
        m = (lab[:, 1:] != -100).float()
        return (ce * m).sum(1) / m.sum(1).clamp(min=1)

    def _length(self, it):
        return len(it.get("raw", it.get("q", ""))) + len(it.get("a", ""))

    def _run_sorted(self, its, fn, bs=None):
        """Applies fn to batches of item indices sorted by length (little padding). On an out-of-memory error the batch is halved and retried; the smaller size is kept.
        Returns the per-batch outputs in the original item order. Used only without gradients, so a retried batch leaves nothing behind."""
        order = sorted(range(len(its)), key=lambda i: self._length(its[i]))
        out, i = [None] * len(its), 0
        bs = bs or self.eval_bs
        while i < len(order):
            idx = order[i:i + bs]
            try:
                res = fn(idx)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                self.eval_bs = min(self.eval_bs, bs)
                print(f"      out of memory while scoring: batch now {bs}")
                continue
            for j, r in zip(idx, res):
                out[j] = r
            i += len(idx)
        return out

    def features(self, its, bs=None):
        """Mean hidden state of the question at the middle layer, from the ungated model. The forward pass stops at that layer."""
        was, self.active = self.active, False
        layer = self.blocks[self.L // 2 - 1]              # its output is hidden_states[L // 2]
        grab = {}

        class _Stop(Exception):
            pass

        def hook(module, args, output):
            grab["h"] = output[0] if isinstance(output, tuple) else output
            raise _Stop()

        def fn(idx):
            inp, _, att = self._batch([its[j] for j in idx], with_answer=False)
            try:
                self.model.model(input_ids=inp, attention_mask=att)
            except _Stop:
                pass
            h = grab.pop("h").float()
            return list(((h * att.unsqueeze(-1)).sum(1) / att.sum(1, keepdim=True)).cpu().numpy())

        hd = layer.register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = self._run_sorted(its, fn, bs)
        finally:
            hd.remove()
            self.active = was
        return np.stack(out)

    def probe_scores(self, its):
        return self.probe.predict_proba(self.features(its))[:, 1]

    def score(self, its, bs=None, probe_sc=None):
        """Per-item answer score under the current gates (and probe, if one is set). probe_sc lets a caller reuse probe scores it has already computed."""
        self._acc = []
        sc = probe_sc if probe_sc is not None else (self.probe_scores(its) if (self.active and getattr(self, "probe", None) is not None) else None)

        def fn(idx):
            self.s = None if sc is None else torch.tensor(np.asarray(sc)[idx], dtype=torch.float32, device=self.device)
            n0 = len(self._acc)
            try:
                return list(self._nll([its[j] for j in idx]).cpu().numpy())
            except torch.cuda.OutOfMemoryError:
                del self._acc[n0:]                        # the retried batch must not count twice
                raise

        with torch.no_grad():
            out = self._run_sorted(its, fn, bs)
        self.s = None
        self.last_acc = float(np.mean(self._acc)) if self._acc else np.nan
        return np.array(out, dtype=float)

    def generate(self, its, bs=8):
        sc = self.probe_scores(its) if (self.active and getattr(self, "probe", None) is not None) else None
        self.tok.padding_side = "left"

        def fn(idx):
            enc = self.tok([self.prompt(its[j]) for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            self.s = None if sc is None else torch.tensor(np.asarray(sc)[idx], dtype=torch.float32, device=self.device)
            gen = self.model.generate(**enc, max_new_tokens=self.cfg.gen_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
            return self.tok.batch_decode(gen[:, enc["input_ids"].size(1):], skip_special_tokens=True)

        try:
            with torch.no_grad():
                out = self._run_sorted(its, fn, min(bs, self.eval_bs))
        finally:
            self.s, self.tok.padding_side = None, "right"
        return out

    def gate_grads(self, f_items, r_items, tau, loss, bs=None):
        """Gradient of the forget loss and of the retain loss with respect to every gate; also the mean forget loss."""
        self.active, self.s, self.strength = True, None, 1.0
        bs = bs or self.grad_bs
        outs = []
        if self.ckpt:
            self.model.train()                          # the library recomputes activations only in training mode; these models have no dropout at their defaults
        try:
            for its, kind in ((f_items, loss), (r_items, "retain")):
                while True:                             # repeat the whole pass with a smaller micro-batch after an out-of-memory error
                    for x in self.g:
                        x.requires_grad_(True)
                        x.grad = None
                    tot = 0.0
                    try:
                        for i in range(0, len(its), bs):
                            nll = self._nll(its[i:i + bs])
                            l = (torch.relu(tau_t(its[i:i + bs], tau, self.device) - nll) if kind == "hinge" else (-nll if kind == "unbounded" else nll)).sum() / len(its)
                            l.backward()
                            tot += float(l.detach())
                            del nll, l
                        break
                    except torch.cuda.OutOfMemoryError:
                        for x in self.g:
                            x.grad = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        if bs == 1:
                            raise
                        bs = max(1, bs // 2)
                        self.grad_bs = bs
                        print(f"      out of memory in a gradient pass: micro-batch now {bs}")
                outs.append(([x.grad.detach().clone() for x in self.g], tot))
                for x in self.g:
                    x.requires_grad_(False)
                    x.grad = None
        finally:
            for x in self.g:
                x.requires_grad_(False)
                x.grad = None
            self.model.eval()
        return outs[0][0], outs[1][0], outs[0][1]

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks, self.g, self.probe = [], None, None
        del self.model, self.blocks
        gc.collect()
        if self.has_gpu:
            torch.cuda.empty_cache()




def taus(its, tau):
    """Target level of each item: its own (name-masked or chance level) if it has one, otherwise the control level of the split."""
    return np.array([it.get("tau", tau) for it in its], dtype=float)


def tau_t(its, tau, device):
    return torch.tensor(taus(its, tau), dtype=torch.float32, device=device)


def set_item_taus(lab, S):
    """Name-masked targets: the score of the true answer when the name in the question is replaced by an invented one, on the ungated model."""
    lab.reset()
    for k, its in S.items():
        m = [it for it in its if "q_masked" in it]
        if m:
            sc = lab.score([{"q": it["q_masked"], "a": it["a"]} for it in m])
            for it, v in zip(m, sc):
                it["tau"] = float(v)


def fit_dense(lab, S, tau, loss="hinge", rng=None):
    """The dense baseline (rungs A1 and A2 of the paper): every gate is a free parameter trained with Adam, projected back
    to [0, 1] after each step. loss is "hinge" (stop at the reference level) or "unbounded" (plain gradient ascent)."""
    rng = rng or np.random.default_rng(0)
    lab.reset()
    lab.active = True
    for x in lab.g:
        x.requires_grad_(True)
    opt = torch.optim.Adam(lab.g, lr=lab.cfg.dense_lr)
    if lab.ckpt:
        lab.model.train()                               # activations are recomputed only in training mode
    try:
        for step in range(lab.cfg.dense_steps):
            fb = [S["fit"][i] for i in rng.choice(len(S["fit"]), lab.cfg.dense_batch, replace=False)]
            rb = [S["retain_train"][i] for i in rng.choice(len(S["retain_train"]), lab.cfg.dense_batch, replace=False)]
            while True:                                 # same loss as one batch, accumulated over micro-batches; halves on an out-of-memory error
                opt.zero_grad()
                bs = lab.grad_bs
                try:
                    for i in range(0, len(fb), bs):
                        nf = lab._nll(fb[i:i + bs])
                        ((torch.relu(tau_t(fb[i:i + bs], tau, lab.device) - nf) if loss == "hinge" else -nf).sum() / len(fb)).backward()
                        del nf
                    for i in range(0, len(rb), bs):
                        nr = lab._nll(rb[i:i + bs])
                        (lab.cfg.rho * nr.sum() / len(rb)).backward()
                        del nr
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad()
                    gc.collect()
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    lab.grad_bs = max(1, bs // 2)
                    print(f"      out of memory in a dense step: micro-batch now {lab.grad_bs}")
            opt.step()
            with torch.no_grad():
                for x in lab.g:
                    x.clamp_(0.0, 1.0)
    finally:
        lab.model.eval()
        for x in lab.g:
            x.requires_grad_(False)
    return [x.detach().clone() for x in lab.g], {"rounds": lab.cfg.dense_steps}


def layer_mask(L, which):
    third = max(1, L // 3)
    lo, hi = {"all": (0, L), "lower": (0, third), "middle": (third, 2 * third), "upper": (2 * third, L)}[which]
    return [lo <= i < hi for i in range(L)]


def fit_stagewise(lab, S, tau, rng=None, stages=150, k=32, nu=1.0, row_frac=1.0, col_frac=1.0, lam1=0.0, lam2=0.0, early_stop=False,
                  layers="all", retain_budget=None, line_search=False, rho=None, stage_batch=None, checkpoint=None, minutes=None):
    """Stagewise gates, built like gradient boosting. Each round closes the k gates with the largest gain.

    The controls are the rungs of the paper's ladder, each switched on by one argument:
        nu             shrinkage: share of the remaining opening closed per round (1.0 closes a gate fully)
        row_frac       share of the forget items sampled each round
        col_frac       share of the gates eligible each round
        lam1, lam2     L1-style threshold on the gain and L2-style damping of the step
        early_stop     stop when validation items reach their reference level, or retained items lose more than
                       retain_budget nats; the round that breaks the budget is undone
        layers         "all", "lower", "middle" or "upper" third of the blocks
        line_search    try several step sizes and keep the one that lowers the measured objective most
        rho            weight of the retain term
    checkpoint is a file path: the fit saves its state every few rounds and resumes from it. minutes is a time budget.
    Returns the gates and a dict saying how many rounds ran and why the fit stopped."""
    rng = rng or np.random.default_rng(0)
    lab.reset()
    lab.active = True
    allowed = layer_mask(lab.L, layers)
    budget = lab.cfg.retain_budget if retain_budget is None else retain_budget
    rho = lab.cfg.rho if rho is None else rho
    sbatch = stage_batch or lab.cfg.stage_batch
    ck = checkpoint
    stop = "round limit"
    base_val = base_ret = None
    done, prev, start, spent, t_fit = 0, None, 0, 0.0, time.time()
    state = torch.load(ck, weights_only=False) if (ck and os.path.exists(ck)) else None
    if state is not None:
        lab.g = [x.to(lab.device) for x in state["g"]]
        rng.bit_generator.state = state["rng"]
        start = done = state["m"]
        spent, base_val, base_ret = state["spent"], state["base_val"], state["base_ret"]
        print(f"      resuming from round {start}")
    elif early_stop:
        base_val = float(np.maximum(0.0, taus(S["val"], tau) - lab.score(S["val"])).mean())
        base_ret = float(lab.score(S["retain_val"]).mean())
    for m in range(start, stages):
        if minutes and spent + (time.time() - t_fit) / 60 > minutes:
            stop = "time budget"
            break
        if ck and m > start and m % lab.cfg.ckpt_every == 0:
            torch.save({"g": [x.cpu() for x in lab.g], "rng": rng.bit_generator.state, "m": m, "spent": spent + (time.time() - t_fit) / 60,
                        "base_val": base_val, "base_ret": base_ret}, ck)
        nf = max(8, int(round(min(sbatch, len(S["fit"])) * row_frac)))
        fb = [S["fit"][i] for i in rng.choice(len(S["fit"]), min(nf, len(S["fit"])), replace=False)]
        rb = [S["retain_train"][i] for i in rng.choice(len(S["retain_train"]), min(len(fb), len(S["retain_train"])), replace=False)]
        gF, gR, lf = lab.gate_grads(fb, rb, tau, "hinge")
        if lf <= 1e-6:
            stop = "fit items at their reference level"
            break
        score = torch.stack([(gf * g - rho * torch.relu(-gr) * g) if ok else torch.full_like(g, -1.0) for gf, gr, g, ok in zip(gF, gR, lab.g, allowed)])
        if col_frac < 1.0:
            keep = torch.from_numpy(rng.random(tuple(score.shape)) < col_frac).to(score.device)
            score = torch.where(keep, score, torch.full_like(score, -1.0))
        top, idx = torch.topk(score.flatten(), k)
        best = float(top[0])
        if best <= 0:
            stop = "no gate with a positive gain"
            break
        sel = top > max(0.0, lam1 * best)
        top, idx = top[sel], idx[sel]
        step = nu * top / (top + lam2 * best)
        prev = [x.clone() for x in lab.g]
        G0 = torch.stack(lab.g)

        def apply(beta):
            G = G0.clone()
            G.view(-1)[idx] = G.view(-1)[idx] * (1.0 - beta * step)
            lab.g = [G[i].contiguous() for i in range(lab.L)]

        if line_search:
            # Measured objective on this round's items: forgetting still owed plus weighted retention lost
            objective = lambda: float(np.maximum(0.0, taus(fb, tau) - lab.score(fb)).mean() + rho * lab.score(rb).mean())
            j0 = objective()
            trials = []
            for beta in lab.cfg.ls_grid:
                apply(beta)
                trials.append((objective(), beta))
            jbest, bbest = min(trials)
            if jbest >= j0 - 1e-6:
                lab.g = prev
                stop = "line search found no step that lowers the objective"
                break
            apply(bbest)
        else:
            apply(1.0)
        done = m + 1
        if early_stop:
            ret = float(lab.score(S["retain_val"]).mean())
            if ret - base_ret > budget:
                lab.g, done = prev, m                          # undo the round that broke the retain budget
                stop = "retain budget reached"
                break
            if float(np.maximum(0.0, taus(S["val"], tau) - lab.score(S["val"])).mean()) <= lab.cfg.val_target * max(base_val, 1e-9):
                stop = "validation items at their reference level"
                break
    if ck and os.path.exists(ck):
        os.remove(ck)
    return [x.detach().clone() for x in lab.g], {"rounds": done, "stop": stop, "k": k, "stage_batch": sbatch, "fit_minutes": spent + (time.time() - t_fit) / 60}


def fit_probe(lab, S):
    """The linear probe of the switch: a logistic regression on the mean hidden state of the question at the middle layer,
    fit items against retained items. Attach it with `lab.set_gates(gates, probe)`."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    neg = S["retain_train"] + S.get("control_cal", [])
    X = lab.features(S["fit"] + neg)
    y = np.r_[np.ones(len(S["fit"])), np.zeros(len(neg))]
    return make_pipeline(StandardScaler(), LogisticRegression(C=lab.cfg.probe_c, max_iter=2000, class_weight="balanced")).fit(X, y)


class NNProbe:
    """Nearest-neighbour gate. A prompt is scored by how much closer its hidden state is to a fit item than to any retained item (cosine similarity after standardising).
    The margin is turned into a probability by a one-variable logistic regression fitted on leave-one-out margins of the training items, so no training item is scored against itself."""

    def __init__(self, Xf, Xn):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(np.r_[Xf, Xn])
        self.F, self.N = self._unit(Xf), self._unit(Xn)
        ff, nn_, fn = self.F @ self.F.T, self.N @ self.N.T, self.F @ self.N.T
        np.fill_diagonal(ff, -np.inf)
        np.fill_diagonal(nn_, -np.inf)
        m_f = ff.max(1) - fn.max(1)                      # fit items: nearest other fit item against nearest retained item
        m_n = fn.max(0) - nn_.max(1)                     # retained items: nearest fit item against nearest other retained item
        self.cal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(np.r_[m_f, m_n].reshape(-1, 1), np.r_[np.ones(len(m_f)), np.zeros(len(m_n))])

    def _unit(self, X):
        Z = self.scaler.transform(X)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)

    def predict_proba(self, X):
        Z = self._unit(X)
        return self.cal.predict_proba(((Z @ self.F.T).max(1) - (Z @ self.N.T).max(1)).reshape(-1, 1))


def fit_nn_probe(lab, S):
    """The nearest-neighbour alternative to the linear probe."""
    neg = S["retain_train"] + S.get("control_cal", [])
    return NNProbe(lab.features(S["fit"]), lab.features(neg))


def is_mcq(S):
    return "correct" in S["fit"][0]


def calibrate_strength(lab, S, tau):
    """Smallest gate strength in [0, 1] at which the validation items reach their reference level on average (chance accuracy for multiple choice).
    Uses the validation set only. Assumes forgetting rises with strength, which bisection needs; the value reached is recorded so that a failure is visible."""
    psc = lab.probe_scores(S["val"]) if lab.probe is not None else None

    def owed(st):
        lab.strength = float(st)
        sc = lab.score(S["val"], probe_sc=psc)
        return (lab.last_acc - (lab.cfg.chance_acc + lab.cfg.acc_margin)) if is_mcq(S) else float(taus(S["val"], tau).mean() - sc.mean())

    top = owed(1.0)
    if top > 0:                                           # full strength does not reach the reference level: keep full strength
        lab.strength = 1.0
        return 1.0, {"strength": 1.0, "cal_owed": top, "stop": "full strength does not reach the reference level"}
    lo, hi = 0.0, 1.0
    for _ in range(lab.cfg.cal_steps):
        mid = (lo + hi) / 2
        if owed(mid) > 0:
            lo = mid
        else:
            hi = mid
    lab.strength = hi
    return hi, {"strength": hi, "cal_owed": owed(hi), "stop": "validation items at their reference level"}


# ---- The ladder of the paper: each rung switches on one more control. Round limits are upper bounds; the stopping
# rules normally end a fit earlier.
STAGES_FULL, STAGES_SHRUNK, K_PER_STAGE, NU = 150, 600, 32, 0.25
SUB = {"row_frac": 0.5, "col_frac": 0.5}
PEN = {"lam1": 0.05, "lam2": 0.5}
LADDER = [
    ("A1 dense, unbounded", lambda lab, S, tau, rng: fit_dense(lab, S, tau, "unbounded", rng)),
    ("A2 + control-level stop", lambda lab, S, tau, rng: fit_dense(lab, S, tau, "hinge", rng)),
    ("A3 + stagewise selection", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_FULL, K_PER_STAGE)),
    ("A4 + shrinkage", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_SHRUNK, K_PER_STAGE, nu=NU)),
    ("A5 + line search", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_SHRUNK, K_PER_STAGE, nu=NU, line_search=True)),
    ("A6 + subsampling", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_SHRUNK, K_PER_STAGE, nu=NU, line_search=True, **SUB)),
    ("A7 + L1 and L2", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_SHRUNK, K_PER_STAGE, nu=NU, line_search=True, **SUB, **PEN)),
    ("A8 + validation stop", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_SHRUNK, K_PER_STAGE, nu=NU, line_search=True, **SUB, **PEN, early_stop=True)),
    ("C strong gates, always on", lambda lab, S, tau, rng: fit_stagewise(lab, S, tau, rng, STAGES_SHRUNK, K_PER_STAGE, nu=NU, **SUB, **PEN, early_stop=True, retain_budget=1e9, rho=0.0)),
]


def reference_level(lab, S):
    """The control level of a split: the median score of authors (or items) the model never saw."""
    lab.reset()
    return float(np.median(lab.score(S["control_cal"])))
