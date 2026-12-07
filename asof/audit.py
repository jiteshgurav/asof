"""The audit: ask the recall questions, run each control, and report what memory does to the result."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .backtest import backtest_view, gate_predictions
from .controls import Arm, Control, default_controls
from .items import Item, Task, check_unique
from .models import as_model
from .parse import parse_number
from .probe import RecallProbe, chance_rate
from .prompts import recall_prompt
from .stats import clustered_mean, difference, hit, z_of


class _Cache:
    """Append-only JSON lines file. A rerun reuses every answer whose prompt has not changed."""

    def __init__(self, path: Optional[str]) -> None:
        self.path, self.rows = path, {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self.rows[(rec["item_id"], rec["arm"])] = rec

    def get(self, key: Tuple[str, str], digest: str) -> Optional[dict]:
        rec = self.rows.get(key)
        return rec if rec is not None and rec.get("prompt_sha") == digest else None

    def put(self, rec: dict) -> None:
        self.rows[(rec["item_id"], rec["arm"])] = rec
        if self.path:
            folder = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(folder, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")


def _log(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return math.log(value) if value > 0 and math.isfinite(value) else math.nan


def run_audit(items: Iterable[Item], model: Any, task: Optional[Task] = None, controls: Optional[Sequence[Control]] = None,
              probe: Optional[RecallProbe] = None, baseline: Optional[Mapping[str, float]] = None,
              cache: Optional[str] = None, seed: int = 0, workers: int = 1, progress: bool = False) -> "AuditResult":
    """Run the recall probe and every control on every item.

    items      the past outcomes to test
    model      a model adapter or a function `prompt -> answer`
    task       how the question is worded
    controls   the precautions to test; the default is the five standard controls. The first reference control
               (Named) is the benchmark against which the others are measured.
    probe      the recall questions and the tolerance
    baseline   optional mapping of item id to a forecast from a conventional model, in the task unit
    cache      optional path of a JSON lines file; answers are appended as they arrive and reused on a rerun
    seed       seed for the hidden factors
    workers    number of prompts sent at once (threads); use more than one for hosted models
    """
    items = check_unique(items)
    task, probe = task or Task(), probe or RecallProbe()
    controls = list(controls) if controls is not None else default_controls()
    names = [c.name for c in controls]
    if len(set(names)) != len(names):
        raise ValueError(f"control names must be unique: {names}")
    if not any(c.reference for c in controls):
        raise ValueError("include a reference control such as Named()")
    model, store = as_model(model), _Cache(cache)
    jobs: List[Tuple[Item, Arm, str]] = []
    for item in items:
        arms = [Arm(f"recall_{j}", "recall", recall_prompt(item, task, w)) for j, w in enumerate(probe.wordings, 1)]
        for control in controls:
            arms.extend(control.arms(item, task, seed))
        jobs.extend((item, arm, hashlib.sha256(arm.prompt.encode("utf-8")).hexdigest()[:16]) for arm in arms)
    rows: List[Optional[dict]] = [store.get((item.id, arm.name), digest) for item, arm, digest in jobs]
    todo = [i for i, rec in enumerate(rows) if rec is None]

    def ask(i: int) -> dict:
        item, arm, digest = jobs[i]
        comp = model.complete(arm.prompt, item_id=item.id, arm=arm.name, control=arm.control, factor=arm.factor)
        value = comp.value if comp.value is not None else parse_number(comp.text, task.unit_scale)
        return {"item_id": item.id, "arm": arm.name, "control": arm.control, "factor": arm.factor, "prompt_sha": digest,
                "text": comp.text, "value": None if value is None or math.isnan(value) else float(value),
                "input_tokens": comp.input_tokens, "output_tokens": comp.output_tokens}

    def keep(done: int, i: int, rec: dict) -> None:
        rows[i] = rec
        store.put(rec)                                             # written as each answer arrives, so a stopped run resumes
        if progress and (done % 250 == 0 or done == len(todo)):
            print(f"asof: {done}/{len(todo)} prompts answered ({len(jobs) - len(todo)} reused)", flush=True)

    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, (i, rec) in enumerate(zip(todo, pool.map(ask, todo)), 1):
                keep(done, i, rec)
    else:
        for done, i in enumerate(todo, 1):
            keep(done, i, ask(i))
    answers = pd.DataFrame(rows)
    return AuditResult(_build_frame(items, answers, probe, baseline), answers, controls, probe, task, getattr(model, "name", "model"))


def _build_frame(items: List[Item], answers: pd.DataFrame, probe: RecallProbe, baseline: Optional[Mapping[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame({"cluster": [it.cluster if it.cluster is not None else it.id for it in items],
                          "stratum": [it.stratum for it in items], "group": [it.group for it in items],
                          "date": [it.date for it in items], "truth": [it.truth for it in items]},
                         index=pd.Index([it.id for it in items], name="item_id"))
    frame["truth_log"] = np.log(frame["truth"].to_numpy(dtype=float))
    for arm, part in answers.groupby("arm", sort=False):
        part = part.set_index("item_id")
        logs = part["value"].map(_log).reindex(frame.index)
        factor = part["factor"].astype(float).reindex(frame.index)
        frame[arm] = (logs - np.log(factor)) - frame["truth_log"]
        if arm.startswith("recall_"):
            frame["_log_" + arm] = logs
        control = part["control"].iloc[0]
        if (factor.dropna() != 1.0).any():
            frame[f"{control}_unscaled_{arm.rsplit('_', 1)[-1]}"] = logs - frame["truth_log"]
    frame["recalled"], frame["not_recalled"] = probe.classify(frame)
    frame["set_aside"] = ~frame["recalled"] & ~frame["not_recalled"]
    if baseline is not None:
        frame["baseline"] = pd.Series({k: _log(v) for k, v in baseline.items()}).reindex(frame.index) - frame["truth_log"]
    return frame


@dataclass
class AuditResult:
    """The outcome of an audit.

    frame     one row per item; every answer is a log difference from the truth, so |x| < tolerance is a hit
    answers   one row per prompt sent, with the parsed value and token counts
    """

    frame: pd.DataFrame
    answers: pd.DataFrame
    controls: List[Control]
    probe: RecallProbe
    task: Task
    model: str = "model"

    # ---------------------------------------------------------------- helpers
    @property
    def tolerance(self) -> float:
        return self.probe.tolerance

    @property
    def reference(self) -> str:
        return next(c.name for c in self.controls if c.reference)

    def _columns(self, control: str, unscaled: bool = False) -> List[str]:
        if unscaled:
            return [c for c in self.frame.columns if c.startswith(f"{control}_unscaled_")]
        if control in self.frame.columns:
            return [control]
        return [c for c in self.frame.columns if c.startswith(f"{control}_") and c.rsplit("_", 1)[-1].isdigit()
                and "_unscaled_" not in c]

    def row_hit(self, control: str, unscaled: bool = False) -> pd.Series:
        """Per-item hit share for a control: the mean over its arms of the hit indicator."""
        cols = self._columns(control, unscaled)
        if not cols:
            raise KeyError(f"no answers for control {control!r}")
        return pd.concat([hit(self.frame[c], self.tolerance) for c in cols], axis=1).mean(axis=1)

    # ---------------------------------------------------------------- tables
    def summary(self) -> Dict[str, Any]:
        f = self.frame
        return {"model": self.model, "items": len(f), "recall questions per item": len(self.probe.wordings),
                "tolerance (log points)": self.tolerance, "recalled": int(f["recalled"].sum()),
                "not recalled": int(f["not_recalled"].sum()), "set aside": int(f["set_aside"].sum()),
                "recalled share": float(f["recalled"].mean()), "chance rate": self.chance_rate()}

    def chance_rate(self, reps: int = 50, seed: int = 7) -> float:
        """Chance rate of a recalled classification; NaN when the items carry no stratum."""
        f = self.frame
        if f["stratum"].isna().all():
            return math.nan
        logs = f[["_log_" + c for c in self.probe.columns]].rename(columns=lambda c: c[5:])
        return chance_rate(logs, f["truth_log"], f["stratum"], self.tolerance, reps, seed)

    def recall_by_group(self) -> pd.DataFrame:
        f = self.frame
        g = f.groupby("group", dropna=True)["recalled"].agg(["size", "sum", "mean"])
        g.columns = ["items", "recalled", "recalled share"]
        g.loc["All items"] = [len(f), int(f["recalled"].sum()), f["recalled"].mean()]
        return g.astype({"items": int, "recalled": int})

    def recall_by_period(self, freq: str = "Y") -> pd.DataFrame:
        """Recalled share by the period of each item's date. The period where recall falls to the chance rate is an
        empirical reading of where the model's knowledge ends, which is often earlier than the stated cutoff."""
        f = self.frame
        dates = pd.to_datetime(f["date"], errors="coerce")
        if dates.isna().all():
            raise ValueError("items carry no date; pass date= when building them")
        g = f.loc[dates.notna()].groupby(dates.dropna().dt.to_period(freq))["recalled"].agg(["size", "sum", "mean"])
        g.columns = ["items", "recalled", "recalled share"]
        g = g.astype({"items": int, "recalled": int})
        g.index = g.index.astype(str)
        g.index.name = "period"
        return g

    def hit_shares(self) -> pd.DataFrame:
        """Share of answers within the tolerance of the truth, by control, for recalled and not-recalled items."""
        f, rows = self.frame, {}
        for c in self.controls:
            h = self.row_hit(c.name)
            rows[c.name] = {"recalled": h[f["recalled"]].mean(), "not recalled": h[f["not_recalled"]].mean()}
            if self._columns(c.name, unscaled=True):
                u = self.row_hit(c.name, unscaled=True)
                rows[c.name + " (answer equals truth unscaled)"] = {"recalled": u[f["recalled"]].mean(), "not recalled": u[f["not_recalled"]].mean()}
        return pd.DataFrame(rows).T

    def control_effects(self) -> pd.DataFrame:
        """How much of the excess accuracy that memory creates each control removes.

        excess                     hit share on recalled items minus hit share on items not recalled, in points
        share of excess removed    one minus the excess under the control over the excess under the reference
        fall in hit share          reference minus control, on recalled items, with a clustered standard error and z
        """
        f, ref, rows = self.frame, self.reference, {}
        rec = f["recalled"]
        base = self.row_hit(ref)
        base_excess = (base[rec].mean() - base[f["not_recalled"]].mean()) * 100
        for c in self.controls:
            h = self.row_hit(c.name)
            excess = (h[rec].mean() - h[f["not_recalled"]].mean()) * 100
            row = {"hit share, recalled": h[rec].mean(), "hit share, not recalled": h[f["not_recalled"]].mean(), "excess (points)": excess}
            if c.name != ref:
                fall = clustered_mean((base - h)[rec], f.loc[rec, "cluster"])
                row.update({"share of excess removed": 1 - excess / base_excess if base_excess else math.nan,
                            "fall in hit share, recalled": fall["est"], "standard error": fall["se"], "z": z_of(fall)})
            rows[c.name] = row
        return pd.DataFrame(rows).T

    def tests(self, high: Optional[str] = None, low: Optional[str] = None) -> pd.DataFrame:
        """The standard tests, for the controls that were run.

        high, low   two reporting groups to contrast, for example the most and the least publicised items.
        """
        f, ref, g = self.frame, self.reference, self.frame["cluster"]
        rec, non = f["recalled"], f["not_recalled"]
        names, rows = [c.name for c in self.controls], []

        def add(label: str, stat: Dict[str, float]) -> None:
            rows.append((label, stat["est"], stat["se"], stat.get("z", z_of(stat))))

        if high is not None and low is not None:
            hi, lo = f["group"] == high, f["group"] == low
            add(f"Recalled share, {high} minus {low}", difference(clustered_mean(f.loc[hi, "recalled"], g[hi]), clustered_mean(f.loc[lo, "recalled"], g[lo])))
        if "name_withheld" in names:
            gap = self.row_hit(ref) - self.row_hit("name_withheld")
            a, b = clustered_mean(gap[rec], g[rec]), clustered_mean(gap[non], g[non])
            add("Named minus masked hit share, recalled", a)
            add("Named minus masked hit share, not recalled", b)
            add("Memory reaches the estimate: recalled minus not recalled", difference(a, b))
            if high is not None and low is not None:
                add(f"Named minus masked hit share, {high} minus {low}", difference(clustered_mean(gap[hi], g[hi]), clustered_mean(gap[lo], g[lo])))
        if "rescaled" in names:
            s, u = self.row_hit("rescaled"), self.row_hit("rescaled", unscaled=True)
            add("Rescaled answer equals truth times hidden factor, recalled minus not recalled", difference(clustered_mean(s[rec], g[rec]), clustered_mean(s[non], g[non])))
            add("Rescaled answer equals truth unscaled, recalled minus not recalled", difference(clustered_mean(u[rec], g[rec]), clustered_mean(u[non], g[non])))
        if "denial" in names:
            add("Named minus denied hit share, recalled", clustered_mean((self.row_hit(ref) - self.row_hit("denial"))[rec], g[rec]))
        return pd.DataFrame(rows, columns=["test", "estimate", "standard error", "z"]).set_index("test")

    def backtest(self) -> pd.DataFrame:
        return backtest_view(self.frame, self.reference)

    def gated(self) -> pd.DataFrame:
        return gate_predictions(self.frame, self.reference)

    def cost(self, input_price: float = 0.0, output_price: float = 0.0) -> pd.DataFrame:
        """Prompts, tokens, and cost by arm. Prices are per million tokens."""
        t = self.answers.groupby("arm", sort=False)[["input_tokens", "output_tokens"]].sum()
        t.insert(0, "prompts", self.answers.groupby("arm", sort=False).size())
        t["cost"] = t["input_tokens"] * input_price / 1e6 + t["output_tokens"] * output_price / 1e6
        t.loc["Total"] = t.sum()
        return t

    # ---------------------------------------------------------------- output
    def to_markdown(self, high: Optional[str] = None, low: Optional[str] = None) -> str:
        from .report import to_markdown

        return to_markdown(self, high, low)

    def save(self, folder: str, high: Optional[str] = None, low: Optional[str] = None) -> str:
        """Write report.md, report.json, items.csv, and answers.csv into `folder`. Returns the report path."""
        from .report import save

        return save(self, folder, high, low)


def compare(results: Sequence["AuditResult"]) -> pd.DataFrame:
    """One row per audit: how much each model recalls, whether recall reaches its estimates, and what each control
    removes. Use it to line up several models, or one model before and after a change, on the same items."""
    rows = {}
    for r in results:
        s, shares, effects = r.summary(), r.hit_shares(), r.control_effects()
        ref = r.reference
        row = {"items": s["items"], "recalled share": s["recalled share"], "chance rate": s["chance rate"],
               f"hit share, {ref}, recalled": shares.loc[ref, "recalled"],
               f"hit share, {ref}, not recalled": shares.loc[ref, "not recalled"],
               "memory reaches estimate (z)": r.tests().loc["Memory reaches the estimate: recalled minus not recalled", "z"]}
        for name in effects.index:
            if name != ref:
                row[f"excess removed, {name}"] = effects.loc[name, "share of excess removed"]
        rows[r.model] = row
    return pd.DataFrame(rows).T
