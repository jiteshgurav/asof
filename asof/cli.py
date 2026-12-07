"""Command line.

    asof demo                      run the synthetic demo offline and print the report
    asof audit --items FILE ...    audit a hosted model on your own items (CSV)
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import pandas as pd

from . import __version__


def _demo(args: argparse.Namespace) -> int:
    from .audit import run_audit
    from .cutoff import estimate_cutoff
    from .demo import DEMO_TASK, demo_baseline, demo_items, demo_model

    items = demo_items(args.n, args.seed)
    result = run_audit(items, demo_model(items, args.seed), task=DEMO_TASK, baseline=demo_baseline(items))
    if args.out:
        print("report written to", result.save(args.out, "headline", "no headline"))
    else:
        print(result.to_markdown("headline", "no headline"))
        est = estimate_cutoff(result.frame["date"], result.frame["recalled"], freq="Q", min_side=4)
        if not pd.isna(est.cutoff):
            print(f"Estimated end of the model's knowledge: {est.cutoff.date()} (the recalled share falls by {100 * est.drop:.1f} points after it).\n")
    return 0


def _audit(args: argparse.Namespace) -> int:
    from .audit import run_audit
    from .controls import get_control
    from .items import Task, items_from_frame
    from .models import ChatCompletionsModel

    frame = pd.read_csv(args.items, parse_dates=[args.date] if args.date else None)
    context = [c for c in (args.context or "").split(",") if c]
    amounts = [c for c in (args.amounts or "").split(",") if c]
    identifying = [c for c in (args.identifying or "").split(",") if c]
    items = items_from_frame(frame, id=args.id, entity=args.entity, event=args.event, when=args.when, truth=args.truth,
                             context=context, amounts=amounts, identifying=identifying, cluster=args.cluster,
                             stratum=args.stratum, group=args.group, date=args.date)
    baseline = None
    if args.baseline:
        baseline = dict(zip(frame[args.id].astype(str), frame[args.baseline].astype(float)))
    task = Task(target=args.target, unit=args.unit, unit_scale=args.unit_scale)
    model = ChatCompletionsModel(args.model, args.base_url, api_key_env=args.api_key_env, max_tokens=args.max_tokens)
    controls = [get_control(n) for n in args.controls.split(",")]
    result = run_audit(items, model, task=task, controls=controls, baseline=baseline, cache=args.cache, seed=args.seed, workers=args.workers, progress=True)
    print("report written to", result.save(args.out, args.high, args.low))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="asof", description="Test what a model already knows before trusting it on the past.")
    parser.add_argument("--version", action="version", version=f"asof {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the synthetic demo offline")
    demo.add_argument("--n", type=int, default=400)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--out", help="folder for the report; printed when omitted")
    demo.set_defaults(fn=_demo)

    audit = sub.add_parser("audit", help="audit a hosted model on your own items")
    audit.add_argument("--items", required=True, help="CSV file, one row per item")
    audit.add_argument("--id", required=True)
    audit.add_argument("--entity", required=True)
    audit.add_argument("--event", required=True)
    audit.add_argument("--when", required=True)
    audit.add_argument("--truth", required=True)
    audit.add_argument("--context", help="comma-separated columns shown in the estimation prompt")
    audit.add_argument("--amounts", help="comma-separated context columns that are monetary amounts")
    audit.add_argument("--identifying", help="comma-separated context columns dropped when the name is withheld")
    audit.add_argument("--cluster")
    audit.add_argument("--stratum")
    audit.add_argument("--group")
    audit.add_argument("--date", help="date column, for recall by year")
    audit.add_argument("--baseline", help="column with a conventional model's forecast")
    audit.add_argument("--high", help="reporting group to contrast, for example the most publicised")
    audit.add_argument("--low", help="reporting group to contrast it with")
    audit.add_argument("--target", required=True, help='what is asked, for example "the pre-money valuation of this round"')
    audit.add_argument("--unit", default="millions of US dollars")
    audit.add_argument("--unit-scale", default="millions", choices=["units", "thousands", "millions", "billions"])
    audit.add_argument("--model", required=True)
    audit.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, for example https://host/v1")
    audit.add_argument("--api-key-env", default="ASOF_API_KEY", help="environment variable that holds the key")
    audit.add_argument("--max-tokens", type=int, default=64)
    audit.add_argument("--controls", default="named,name_withheld,unit_u,rescaled,denial")
    audit.add_argument("--cache", default="asof_cache.jsonl")
    audit.add_argument("--seed", type=int, default=0)
    audit.add_argument("--workers", type=int, default=4, help="prompts sent at once")
    audit.add_argument("--out", default="asof_report")
    audit.set_defaults(fn=_audit)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
