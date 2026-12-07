"""Plain reports: Markdown for people, JSON and CSV for programs."""
from __future__ import annotations

import json
import math
import os
from typing import Any, Optional

import pandas as pd


def _cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.0f}" if float(value).is_integer() and abs(value) >= 10 else f"{value:.3f}"
    return str(value)


def _plain(obj: Any) -> Any:
    """Make a nested result safe for strict JSON: no NaN, no numpy scalars."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def table(df: pd.DataFrame, index_label: str = "") -> str:
    """A DataFrame as a Markdown table."""
    head = [index_label] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * len(df.columns)) + "|"]
    whole = [pd.api.types.is_integer_dtype(df[c]) for c in df.columns]                 # count columns print as integers
    for idx, row in zip(df.index, df.itertuples(index=False, name=None)):
        cells = []
        for v, count in zip(row, whole):
            v = v.item() if hasattr(v, "item") else v
            cells.append(f"{int(v):,}" if count and v is not None and not (isinstance(v, float) and math.isnan(v)) else _cell(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def to_markdown(result, high: Optional[str] = None, low: Optional[str] = None) -> str:
    s = result.summary()
    out = [f"# As-of audit: {s['model']}", "",
           f"{s['items']:,} items, {s['recall questions per item']} recall question(s) per item, hit when within "
           f"{s['tolerance (log points)']:.0%} of the truth.", "",
           f"- Recalled: {s['recalled']:,} ({s['recalled share']:.1%})",
           f"- Not recalled: {s['not recalled']:,}",
           f"- Set aside (mixed answers): {s['set aside']:,}"]
    if not math.isnan(s["chance rate"]):
        out.append(f"- Chance rate of a recalled classification: {s['chance rate']:.1%}")
    frame = result.frame
    if frame["group"].notna().any():
        out += ["", "## Recall by group", "", table(result.recall_by_group(), "group")]
    if pd.to_datetime(frame["date"], errors="coerce").notna().any():
        by_year = result.recall_by_period("Y")
        if len(by_year) > 1:
            out += ["", "## Recall by year", "", table(by_year, "year")]
    out += ["", "## Share of answers within the tolerance", "", table(result.hit_shares(), "control"),
            "", "## What each control removes", "", table(result.control_effects(), "control")]
    tests = result.tests(high, low)
    if len(tests):
        out += ["", "## Tests", "", table(tests, "test")]
    if "baseline" in frame:
        out += ["", "## Backtest view", "", table(result.backtest(), "items"),
                "", "## Recall-gated routing", "", table(result.gated(), "policy")]
    out += ["", "Recall is a lower bound on memory: a model can know an outcome and still miss the tolerance band.", ""]
    return "\n".join(out)


def save(result, folder: str, high: Optional[str] = None, low: Optional[str] = None) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(to_markdown(result, high, low))
    payload = {"summary": result.summary(), "hit_shares": result.hit_shares().to_dict("index"),
               "control_effects": result.control_effects().to_dict("index"), "tests": result.tests(high, low).to_dict("index")}
    if pd.to_datetime(result.frame["date"], errors="coerce").notna().any():
        payload["recall_by_year"] = result.recall_by_period("Y").to_dict("index")
    if "baseline" in result.frame:
        payload["backtest"] = result.backtest().to_dict("index")
        payload["gated"] = result.gated().to_dict("index")
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(_plain(payload), fh, indent=2)
    result.frame.drop(columns=[c for c in result.frame.columns if c.startswith("_log_")]).to_csv(os.path.join(folder, "items.csv"))
    result.answers.to_csv(os.path.join(folder, "answers.csv"), index=False)
    return path
