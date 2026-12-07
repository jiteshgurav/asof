"""Quick start: a full audit on synthetic data, offline, in a few seconds.

    python examples/quickstart.py

Swap `demo_model(items)` for a real model (see examples/own_data.py) and `demo_items` for your own outcomes.
"""
from asof import compare, estimate_cutoff, recognition_summary, run_audit, run_recognition
from asof.demo import DEMO_TASK, demo_baseline, demo_items, demo_model

items = demo_items(600)                        # synthetic financing rounds; every name and number is made up
model = demo_model(items)                      # a simulated model that remembers some outcomes before June 2024
baseline = demo_baseline(items)                # a stand-in for a conventional model's forecasts

# 1. The audit: two recall questions, then the estimate under each precaution.
result = run_audit(items, model, task=DEMO_TASK, baseline=baseline)
print(result.to_markdown(high="headline", low="no headline"))

# 2. Where does the model's knowledge end? Break in the recalled share over time.
cut = estimate_cutoff(result.frame["date"], result.frame["recalled"], freq="Q", min_side=4)
print(f"Estimated end of knowledge: {cut.cutoff.date()}, drop {100 * cut.drop:.1f} points, p = {cut.p_value:.1e}\n")

# 3. A second memory test for models that refuse the open question: pick the true figure out of four.
print(recognition_summary(run_recognition(items, model, task=DEMO_TASK)).round(3).to_string(), "\n")

# 4. Line models up on the same items.
other = run_audit(items, demo_model(items, seed=5), task=DEMO_TASK, baseline=baseline)
other.model = "second simulated model"
print(compare([result, other]).round(3).T.to_string())
