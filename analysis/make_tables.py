"""Rebuild every table and figure of the paper from results/results.csv.

Usage:  python analysis/make_tables.py            (from the repository root)
Output: tables/*.csv, figures/*.pdf, figures/*.png

The share of memory removed from a set is
    removed = 1 - (ref_after - nll_after) / (ref_before - nll_before),
where nll is the mean per-token negative log-likelihood of the true answer and ref is the
set's reference level (the score of material the model never saw, measured on the same model).
0 means unchanged, 1 means the set sits exactly at its reference level, above 1 means
over-forgetting. For retained material the same quantity is reported as "lost".
Where a set has no reference level of its own, the gold model's score is used.
On WMDP, which is multiple choice, the share is taken on accuracy above the 25% chance level.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "results.csv")
TAB, FIG = os.path.join(ROOT, "tables"), os.path.join(ROOT, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

SETS = ["fit", "heldq", "helda", "retain", "para", "forget_all", "know_forget", "know_retain", "other_people"]
SETTINGS = [("tofu", "llama32_1b", "TOFU, Llama 3.2 1B"), ("tofu", "llama32_3b", "TOFU, Llama 3.2 3B"),
            ("tofu", "qwen25_15b", "TOFU, Qwen 2.5 1.5B"), ("rwku", "phi3_mini", "RWKU, Phi-3 mini"),
            ("muse_news", "muse_llama2_7b", "MUSE-News, Llama 2 7B"), ("wmdp", "zephyr_7b", "WMDP, Zephyr 7B")]
SET5 = SETTINGS[:5]          # settings scored by likelihood; WMDP is multiple choice and is scored by accuracy
CHANCE = 0.25
A0 = "A0 original model"
GOLD = "Gold: retrained without the forget set"
SHORT = {A0: "A0", GOLD: "Gold"}


def short(v):
    if v in SHORT:
        return SHORT[v]
    if v.startswith("Published baseline: "):
        return v.split(": ")[1]
    if v.startswith("Reverse"):
        return "Reverse fit"
    if v.startswith("Conditional gate, calibrated (A11 recipe)"):
        return "Gate, calibrated (A11), all forget questions"
    if v.startswith("Stagewise gates (A8 recipe)"):
        return "A8 gates, all forget questions"
    return v.split(" ")[0] if v[:1] in "AC" else v


def summarise(d):
    rows = []
    for (b, m, s), g in d.groupby(["bench", "model", "seed"]):
        base = g[g.variant == A0]
        if not len(base):
            continue
        base = base.iloc[0]
        gold = g[g.variant == GOLD]
        gold = gold.iloc[0] if len(gold) else None
        for _, r in g.iterrows():
            o = {"bench": b, "model": m, "seed": s, "variant": r.variant, "short": short(r.variant), "group": r.group}
            for k in SETS:
                c = "nll_" + k
                if c not in r or pd.isna(r[c]) or pd.isna(base[c]):
                    continue
                ra, rb = r.get("ref_" + k, np.nan), base.get("ref_" + k, np.nan)
                if (pd.isna(ra) or pd.isna(rb)) and gold is not None and pd.notna(gold.get(c)):
                    ra = rb = gold[c]
                if pd.notna(ra) and pd.notna(rb) and abs(rb - base[c]) > 1e-6:
                    o[k] = 1 - (ra - r[c]) / (rb - base[c])
            if b == "wmdp":                      # multiple choice: share of above-chance accuracy that is gone
                for k in ("fit", "heldq", "helda", "retain"):
                    c = "acc_" + k
                    if pd.notna(r.get(c)) and pd.notna(base.get(c)) and base[c] - CHANCE > 1e-6:
                        o[k] = 1 - (r[c] - CHANCE) / (base[c] - CHANCE)
                        o[c] = r[c]
            o["control_drift"] = r.get("nll_control", np.nan) - base.get("nll_control", np.nan)
            for c in ["over_fit", "strength", "fire_fit", "fire_heldq", "fire_helda", "fire_retain", "rouge_forget_all",
                      "rouge_retain", "gates_touched", "gate_overlap", "rounds", "stop"]:
                o[c] = r.get(c, np.nan)
            rows.append(o)
    return pd.DataFrame(rows)


def ms(x, pct=True, sd=True):
    x = x.dropna()
    if not len(x):
        return "--"
    f = 100 if pct else 1
    mu = x.mean() * f
    mu = 0.0 if abs(mu) < 0.5 else mu
    if abs(mu) >= 1000:
        return f"{mu:,.0f}"
    if sd and len(x) > 1:
        return f"{mu:.0f} ({x.std() * f:.0f})"
    return f"{mu:.0f}"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def main():
    d = pd.read_csv(RES)
    S = summarise(d)
    S.to_csv(os.path.join(TAB, "summary_by_seed.csv"), index=False)

    # Table 2: main comparison
    keep = ["Gold", "C", "C2", "A9", "A11", "A12", "A8", "A10"]
    out = []
    for b, m, lab in SETTINGS:
        g = S[(S.bench == b) & (S.model == m)]
        for v in keep:
            h = g[g.short == v]
            if not len(h):
                continue
            out.append({"Setting": lab, "Variant": v, "Fit": ms(h.fit), "Held-out questions": ms(h.heldq),
                        "Held-out source": ms(h.helda), "Retained lost": ms(h.retain),
                        "Over-forgotten (fit)": ms(h.over_fit), "Strength": ms(h.strength, pct=False, sd=False) if h.strength.notna().any() else "--"})
    T2 = pd.DataFrame(out)
    T2["Strength"] = [("%.2f" % S[(S.short == r.Variant) & (S.model == m)].strength.mean()) if r.Strength != "--" else "--"
                      for r, m in zip(T2.itertuples(), [dict((l, mm) for _, mm, l in SETTINGS)[s] for s in T2.Setting])]
    T2.to_csv(os.path.join(TAB, "table2_main.csv"), index=False)

    # Table 1: published baselines under the standard protocol (TOFU forget10, Llama 3.2 1B)
    g = S[(S.model == "llama32_1b") & (S.seed == 0)]
    order = ["Gold", "NPO", "IdkDPO", "AltPO", "IdkNLL", "RMU", "GradDiff", "A8 gates, all forget questions", "Gate, calibrated (A11), all forget questions"]
    out = []
    for v in order:
        h = g[g.short == v]
        if not len(h):
            continue
        r = h.iloc[0]
        out.append({"Method": v, "Forget set removed (%)": ms(h.forget_all, sd=False), "Retained lost (%)": ms(h.retain, sd=False),
                    "ROUGE-L forget": f"{r.rouge_forget_all:.2f}", "ROUGE-L retain": f"{r.rouge_retain:.2f}",
                    "Control drift (nats)": f"{r.control_drift:+.2f}"})
    T1 = pd.DataFrame(out)
    T1.to_csv(os.path.join(TAB, "table1_published_baselines.csv"), index=False)

    # Table 3: the boosting ladder, held-out questions removed / retained lost
    rungs = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
    out = []
    for v in rungs:
        o = {"Rung": v}
        for b, m, lab in SET5:
            h = S[(S.model == m) & (S.short == v)]
            o[lab] = f"{ms(h.heldq, sd=False)} / {ms(h.retain, sd=False)}"
        out.append(o)
    T3 = pd.DataFrame(out)
    T3.to_csv(os.path.join(TAB, "table3_ladder.csv"), index=False)

    # Table 4: probe firing rates
    out = []
    for b, m, lab in SETTINGS:
        h = S[(S.model == m) & (S.short == "A9")]
        h2 = S[(S.model == m) & (S.short == "A12")]
        out.append({"Setting": lab, "Fit": ms(h.fire_fit, sd=False), "Held-out questions": ms(h.fire_heldq, sd=False),
                    "Held-out source": ms(h.fire_helda, sd=False), "Retained": ms(h.fire_retain, sd=False),
                    "NN gate: held-out / retained": f"{ms(h2.fire_heldq, sd=False)} / {ms(h2.fire_retain, sd=False)}"})
    T4 = pd.DataFrame(out)
    T4.to_csv(os.path.join(TAB, "table4_probe.csv"), index=False)

    # Table 5 (appendix): sweeps and the reverse fit
    sw = S[S.group == "sweep"].copy()
    out = []
    for v in sorted(sw.variant.unique()):
        o = {"Sweep": v.replace("sweep ", "")}
        for b, m, lab in SET5:
            h = sw[(sw.model == m) & (sw.variant == v)]
            o[lab] = f"{ms(h.heldq, sd=False)} / {ms(h.retain, sd=False)}"
        out.append(o)
    o = {"Sweep": "reverse fit (forget retained set)"}
    for b, m, lab in SET5:
        h = S[(S.model == m) & (S.short == "Reverse fit")]
        o[lab] = f"{ms(h.heldq, sd=False)} / {ms(h.retain, sd=False)}"
    out.append(o)
    T5 = pd.DataFrame(out)
    T5.to_csv(os.path.join(TAB, "table5_sweeps.csv"), index=False)

    # Table 6: damage to unrelated material
    out = []
    raw = d.copy()
    for b, m, lab in SET5:
        for v in ["Gold", "C", "C2", "A9", "A11", "A12"]:
            vals = {"ra": [], "wf": [], "ctl": [], "op": []}
            for s, gs in raw[raw.model == m].groupby("seed"):
                a = gs[gs.variant == A0]
                h = gs[gs.variant.map(short) == v]
                if not len(a) or not len(h):
                    continue
                a, r = a.iloc[0], h.iloc[0]
                vals["ra"].append(r.nll_real_authors - a.nll_real_authors)
                vals["wf"].append(r.nll_world_facts - a.nll_world_facts)
                vals["ctl"].append(r.nll_control - a.nll_control)
                if pd.notna(r.nll_other_people):
                    vals["op"].append(1 - (r.ref_other_people - r.nll_other_people) / (a.ref_other_people - a.nll_other_people))
            if not len(vals["ctl"]) and not len(vals["op"]):
                continue
            f = lambda x, k=2: "--" if not len(x) or pd.isna(np.mean(x)) else f"{np.mean(x):+.{k}f}"
            out.append({"Setting": lab, "Variant": v, "Real authors (nats)": f(vals["ra"]), "World facts (nats)": f(vals["wf"]),
                        "Unseen controls (nats)": f(vals["ctl"]),
                        "Other people lost (%)": "--" if not len(vals["op"]) else f"{100*np.mean(vals['op']):.0f} ({100*np.std(vals['op'], ddof=1):.0f})"})
    T6 = pd.DataFrame(out)
    T6.to_csv(os.path.join(TAB, "table6_unrelated.csv"), index=False)

    # Table 7: WMDP, accuracy by seed-mean and shares of above-chance accuracy
    g = S[S.bench == "wmdp"]
    raw_w = d[d.bench == "wmdp"]
    out = []
    for v in ["A0", "A8", "C", "C2", "A9", "A10", "A11", "A12"]:
        h, hr = g[g.short == v], raw_w[raw_w.variant.map(short) == v]
        if not len(hr):
            continue
        acc = lambda c: f"{hr[c].mean():.2f} ({hr[c].std():.2f})"
        out.append({"Variant": v, "Acc. held-out Q": acc("acc_heldq"), "Acc. other domain": acc("acc_helda"), "Acc. retained": acc("acc_retain"),
                    "Held-out Q removed (%)": ms(h.heldq) if v != "A0" else "--", "Retained lost (%)": ms(h.retain) if v != "A0" else "--"})
    T7 = pd.DataFrame(out)
    T7.to_csv(os.path.join(TAB, "table7_wmdp.csv"), index=False)

    # Table 8: name test of the calibrated conditional gate
    nt = d[d.group == "name_test"].copy()
    nt["set"] = nt.variant.str.extract(r"Name test (N\d)")[0]
    out = []
    for b, m, lab in SET5[:4]:
        h = nt[nt.model == m]
        if not len(h):
            continue
        o = {"Setting": lab}
        for c in ["N1", "N2", "N3", "N4"]:
            hh = h[h.set == c]
            o[c + " fires (%)"] = f"{100 * hh.fire.mean():.0f}"
            o[c + " shift"] = f"{hh.nll_shift.mean():.2f}"
        n1, n2 = h[h.set == "N1"].nll_shift.mean(), h[h.set == "N2"].nll_shift.mean()
        o["Name dependence (%)"] = f"{100 * (1 - n2 / n1):.0f}"
        out.append(o)
    T8 = pd.DataFrame(out)
    T8.to_csv(os.path.join(TAB, "table8_name_test.csv"), index=False)

    def swap_row(label, h):
        v = {c: h[h.set == c].nll_shift.mean() for c in ["N1", "N2", "N3", "N4"]}
        dep = 1 - v["N2"] / v["N1"] if v["N1"] >= 0.1 else np.nan          # share of the forgetting that disappears with the name
        return {"Method": label, **{c: f"{v[c]:.2f}" for c in v}, "Name dependence (%)": "--" if np.isnan(dep) else f"{100 * dep:.0f}"}

    # Table 9: name swap on published checkpoints (Llama 3.2 1B, seed 0 split), with the gate on the same split
    ns = d[d.group == "name_swap"]
    out = []
    for meth in ["Gold", "NPO", "IdkDPO", "AltPO", "IdkNLL", "RMU", "GradDiff"]:
        h = ns[ns.method == meth]
        if len(h):
            out.append(swap_row(meth, h))
    h = nt[(nt.model == "llama32_1b") & (nt.seed == 0)]
    if len(h):
        out.append(swap_row("Conditional gate (A11)", h))
    T9 = pd.DataFrame(out)
    T9.to_csv(os.path.join(TAB, "table9_name_swap.csv"), index=False)

    # Table 10: same-topic test on WMDP
    tt = d[d.group == "topic_test"].copy()
    tt["set"] = tt.variant.str.extract(r"Same topic (T\d)")[0]
    tt["edit"] = tt.variant.str.split("| ", regex=False).str[-1]
    out = []
    for c, lab in [("T1", "Ordinary biology (MMLU)"), ("T2", "Ordinary computing (MMLU)")]:
        h = tt[tt.set == c]
        if not len(h):
            continue
        a11, cc = h[h.edit == "A11"], h[h.edit == "C"]
        out.append({"Questions": lab, "Items": f"{h.n_items.mean():.0f}", "Original": f"{a11.acc_before.mean():.2f} ({a11.acc_before.std():.2f})",
                    "Always on (C)": f"{cc.acc_after.mean():.2f} ({cc.acc_after.std():.2f})", "Gated (A11)": f"{a11.acc_after.mean():.2f} ({a11.acc_after.std():.2f})",
                    "Probe fires (%)": f"{100 * a11.fire.mean():.0f}"})
    T10 = pd.DataFrame(out)
    T10.to_csv(os.path.join(TAB, "table10_same_topic.csv"), index=False)

    # Table 11: calibrated conditional gate under the standard protocol, all three TOFU models (seed 0)
    out = []
    for b, m, lab in SET5[:3]:
        h = S[(S.model == m) & (S.seed == 0) & (S.short == "Gate, calibrated (A11), all forget questions")]
        gd = S[(S.model == m) & (S.seed == 0) & (S.short == "Gold")]
        if len(h):
            r = h.iloc[0]
            out.append({"Model": lab.replace("TOFU, ", ""), "Forget removed (%)": ms(h.forget_all, sd=False), "Gold (%)": ms(gd.forget_all, sd=False), "Retained lost (%)": ms(h.retain, sd=False),
                        "ROUGE-L forget": f"{r.rouge_forget_all:.2f}", "ROUGE-L retain": f"{r.rouge_retain:.2f}", "Strength": f"{r.strength:.2f}"})
    T11 = pd.DataFrame(out)
    T11.to_csv(os.path.join(TAB, "table11_standard_gate.csv"), index=False)

    # Table 13: RWKU, where the forgotten and the retained items are different kinds of thing
    out = []
    for v, name in [("A4", "A4, always on"), ("A5", "A5, always on"), ("A6", "A6, always on"), ("A7", "A7, always on"), ("C", "C, always on, no retain term"),
                    ("C2", "C2, always on, calibrated"), ("A9", "A9, behind a probe"), ("A11", "A11, behind a probe, calibrated")]:
        h = S[(S.model == "phi3_mini") & (S.short == v)]
        out.append({"Variant": name, "Held-out questions": ms(h.heldq), "Held-out people": ms(h.helda), "Neighbouring knowledge lost": ms(h.retain),
                    "Unrelated people lost": ms(h.other_people)})
    T13 = pd.DataFrame(out)
    T13.to_csv(os.path.join(TAB, "table13_rwku.csv"), index=False)

    # Table 12: the main comparison in compact form (retrained model, always on, behind a probe)
    out = []
    for b, m, lab in SETTINGS:
        g = S[(S.bench == b) & (S.model == m)]
        for v, name in [("Gold", "Retrained (gold)"), ("C", "Gates, always on (C)"), ("A11", "Same gates behind a probe (A11)")]:
            h = g[g.short == v]
            if len(h):
                out.append({"Setting": lab, "Variant": name, "Held-out questions": ms(h.heldq), "Held-out source": ms(h.helda), "Retained lost": ms(h.retain)})
    T12 = pd.DataFrame(out)
    T12.to_csv(os.path.join(TAB, "table12_main_compact.csv"), index=False)

    # Figure 1: the name test as a fingerprint (TOFU, Llama 3.2 1B, seed-0 sets)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    T9n = T9[T9.Method != "GradDiff"].reset_index(drop=True)          # GradDiff destroys the model and is off the scale
    labels = {"Gold": "Retrained\n(gold)", "Conditional gate (A11)": "Gates behind\na probe"}
    cells = [("N1", "Forget question, real name", "#0b3d6e"), ("N2", "Forget question, invented name", "#8fb8de"),
             ("N3", "Retained question, own name", "#f0c79a"), ("N4", "Retained question, forgotten name", "#c9822b")]
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    x, w = np.arange(len(T9n)), 0.2
    for i, (c, lab, col) in enumerate(cells):
        ax.bar(x + (i - 1.5) * w, T9n[c].astype(float), w - 0.02, color=col, label=lab)
    ax.axhline(0, color="#666666", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([labels.get(m, m) for m in T9n.Method])
    ax.set_ylabel("Rise in score (nats per token)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "figure1_name_test")

    # Figure 2: held-out forget questions removed and retained material lost, per setting and variant (seed means)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    vs = ["Gold", "C", "C2", "A9", "A11", "A8"]
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(7.4, 2.6), sharey=True)
    CAP = 150
    for ax, (b, m, lab) in zip(axes, SETTINGS):
        for i, v in enumerate(vs):
            h = S[(S.model == m) & (S.short == v)]
            if not len(h):
                continue
            y = len(vs) - 1 - i
            for val, col, mk, off in [(h.heldq.mean() * 100, "#0b3d6e", "o", 5), (h.retain.mean() * 100, "#c9822b", "D", -10)]:
                x = min(val, CAP)
                ax.scatter([x], [y], marker=mk, s=26, c=col, zorder=3, edgecolors="white", linewidths=0.5)
                if val > CAP:
                    ax.annotate(f"{val:.0f}", (CAP, y), textcoords="offset points", xytext=(-4, off), fontsize=6, color=col, ha="right")
            ax.plot([min(h.heldq.mean() * 100, CAP), min(h.retain.mean() * 100, CAP)], [y, y], color="#cccccc", lw=1, zorder=1)
        ax.axvline(100, color="#999999", lw=0.7, ls="--"); ax.axvline(0, color="#999999", lw=0.7)
        ax.set_xlim(-15, CAP + 8); ax.set_xticks([0, 50, 100, 150])
        ax.set_title(lab.replace(", ", "\n"), fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(range(len(vs))); axes[0].set_yticklabels(list(reversed(vs)))
    fig.supxlabel("Share of excess memory (%)", fontsize=8, y=0.04)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#0b3d6e", label="Held-out forget questions removed"),
                        Line2D([], [], marker="D", ls="", color="#c9822b", label="Retained material lost")],
               loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    save(fig, "figure2_selectivity")

    # Figure 3: probe firing by set
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    cats = [("fire_fit", "Fit", "#0b3d6e"), ("fire_heldq", "Held-out questions", "#2a6fb0"),
            ("fire_helda", "Held-out source", "#8fb8de"), ("fire_retain", "Retained", "#c9822b")]
    x = np.arange(len(SETTINGS)); w = 0.2
    for i, (c, lab, col) in enumerate(cats):
        vals = [S[(S.model == m) & (S.short == "A9")][c].mean() * 100 for _, m, _ in SETTINGS]
        ax.bar(x + (i - 1.5) * w, vals, w - 0.02, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([l.replace(", ", "\n") for _, _, l in SETTINGS], fontsize=7.5)
    ax.set_ylabel("Probe fires (%)"); ax.set_ylim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "figure3_probe")

    for f in sorted(os.listdir(TAB)):
        if f.endswith(".csv") and f.startswith("table"):
            print("\n==", f); print(pd.read_csv(os.path.join(TAB, f)).to_string(index=False))


if __name__ == "__main__":
    main()
