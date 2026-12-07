"""Turn the CSV tables written by analysis/make_tables.py into the LaTeX tables of the paper."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "..", "tables")
GEN = os.path.join(HERE, "gen")
os.makedirs(GEN, exist_ok=True)


import re


def esc(x):
    x = re.sub(r"(?<![\w])-(?=\d)", "$-$", str(x))
    return x.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def write(name, header, rows, colfmt, groups=None):
    L = [r"\begin{tabular}{" + colfmt + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    last = None
    for r in rows:
        if groups is not None:
            g = r[0]
            if last is not None and g != last:
                L.append(r"\midrule")
            r = ([g] if g != last else [""]) + list(r[1:])
            last = g
        L.append(" & ".join(esc(x) for x in r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, name), "w").write("\n".join(L) + "\n")


t = pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, "table1_published_baselines.csv"))
t["Method"] = t["Method"].replace({"Gold": "Gold (retrained)", "A8 gates, all forget questions": "Gates, always on (A8)", "Gate, calibrated (A11), all forget questions": "The switch (A11)"})
write("t1.tex", ["Method", "Forget removed (\\%)", "Retained lost (\\%)", "ROUGE-L forget", "ROUGE-L retain", "Drift"],
      t.values.tolist(), "lrrrrr")

t = pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, "table2_main.csv"))
write("t2.tex", ["Setting", "Variant", "Fit", "Held-out Q", "Held-out source", "Retained lost", "Over-forgotten", "Strength"],
      t.values.tolist(), "llrrrrrr", groups=True)

t = pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, "table3_ladder.csv"))
write("t3.tex", ["Rung", "TOFU 1B", "TOFU 3B", "TOFU Qwen", "RWKU", "MUSE-News"], t.values.tolist(), "lrrrrr")

t = pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, "table4_probe.csv"))
write("t4.tex", ["Setting", "Fit", "Held-out Q", "Held-out source", "Retained", "NN rule: Q / retained"], t.values.tolist(), "lrrrrr")

t = pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, "table5_sweeps.csv"))
write("t5.tex", ["Setting changed", "TOFU 1B", "TOFU 3B", "TOFU Qwen", "RWKU", "MUSE-News"], t.values.tolist(), "lrrrrr")

t = pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, "table6_unrelated.csv"))
write("t6.tex", ["Setting", "Variant", "Real authors", "World facts", "Unseen controls", "Other people lost (\\%)"],
      t.values.tolist(), "llrrrr", groups=True)
rd = lambda f: pd.read_csv(dtype=str, keep_default_na=False, filepath_or_buffer=os.path.join(TAB, f))
write("t7.tex", ["Variant", "Acc. held-out Q", "Acc. other domain", "Acc. retained", "Held-out Q removed (\\%)", "Retained lost (\\%)"], rd("table7_wmdp.csv").values.tolist(), "lrrrrr")
t = rd("table8_name_test.csv")
write("t8.tex", ["Setting", "N1 fires", "N1 shift", "N2 fires", "N2 shift", "N3 fires", "N3 shift", "N4 fires", "N4 shift", "Name dep. (\\%)"], t.values.tolist(), "lrrrrrrrrr")
t = rd("table9_name_swap.csv")
t["Method"] = t["Method"].replace({"Gold": "Gold (retrained)", "Conditional gate (A11)": "The switch (A11)"})
write("t9.tex", ["Method", "N1", "N2", "N3", "N4", "Name dependence (\\%)"], t.values.tolist(), "lrrrrr")
write("t10.tex", ["Questions", "Items", "Original", "Always on (C)", "Behind a probe (A11)", "Probe fires (\\%)"], rd("table10_same_topic.csv").values.tolist(), "lrrrrr")
write("t11.tex", ["Model", "Removed (\\%)", "Gold (\\%)", "Retained lost (\\%)", "ROUGE-L forget", "ROUGE-L retain", "Strength"], rd("table11_standard_gate.csv").values.tolist(), "lrrrrrr")
write("t12.tex", ["Setting", "Variant", "Held-out Q", "Held-out source", "Retained lost"], rd("table12_main_compact.csv").values.tolist(), "llrrr", groups=True)
write("t13.tex", ["Variant", "Held-out Q", "Held-out people", "Neighbours lost", "Unrelated people lost"], rd("table13_rwku.csv").values.tolist(), "lrrrr")
print("tables written to", GEN)
