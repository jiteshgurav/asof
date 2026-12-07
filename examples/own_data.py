"""Audit a real model on your own outcomes.

    export ASOF_API_KEY=...                              # read from the environment, never written to disk
    export ASOF_BASE_URL=https://your-provider.example/v1  # any OpenAI-compatible chat completions endpoint
    export ASOF_MODEL=your-model-name
    python examples/own_data.py outcomes.csv

The CSV needs one row per past outcome. Column names below are examples; change them to yours.
"""
import os
import sys

import pandas as pd

from asof import ChatCompletionsModel, Task, items_from_frame, run_audit, walk_forward_baseline

frame = pd.read_csv(sys.argv[1], parse_dates=["closed"])

items = items_from_frame(
    frame,
    id="deal_id",                              # unique id of the outcome
    entity="company",                          # the name a model could have read about
    event="round",                             # what happened
    when="month",                              # when, as text shown to the model ("March 2024")
    truth="valuation",                         # the realised outcome, a positive number in the task unit
    context=["sector", "amount_raised", "investors", "lead_investor"],   # what an analyst would have known at the time
    amounts=["amount_raised"],                 # context columns in the task unit (rescaled by the hidden-factor control)
    identifying=["lead_investor"],             # context columns that give the entity away (dropped when the name is withheld)
    cluster="company",                         # standard errors are clustered on this
    stratum="year_stage",                      # the chance rate permutes outcomes within this
    group="publicity",                         # optional: recall is reported by this
    date="closed",                             # optional: recall by year and the cutoff estimate use this
)
task = Task(target="the pre-money valuation of this round", unit="millions of US dollars")

# Optional: a conventional model refit each quarter on earlier rows only, as the benchmark.
frame["baseline"] = walk_forward_baseline(frame, target="valuation", date="closed", numeric=["amount_raised", "investors"],
                                          categorical=["sector"], min_train=300)
baseline = frame.set_index(frame["deal_id"].astype(str))["baseline"].dropna().to_dict()

model = ChatCompletionsModel(os.environ["ASOF_MODEL"], base_url=os.environ["ASOF_BASE_URL"], max_tokens=32, temperature=0)
result = run_audit(items, model, task=task, baseline=baseline, cache="runs/audit.jsonl", workers=8, progress=True)
print(result.save("runs/report"))
