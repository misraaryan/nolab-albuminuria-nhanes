"""Round 5: forest plot of the frozen model's gain over each rule in ten NHANES cycles (from 16c twenty_years.json).
Usage: python 16d_forest_figure.py <results_dir> <figures_dir>"""
import sys, os, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES, FIG = sys.argv[1:3]; o = json.load(open(os.path.join(RES, "twenty_years.json")))
# One set of CIs in the paper: for 2021-2023 and 2009-2010 use the CIs of the main analyses (scripts 13 and 11b,
# same frozen model and thresholds, B = 1,000 and 500) instead of the re-run in 16c, which differs only by bootstrap error.
E = json.load(open(os.path.join(RES, "expanded_rule_missing.json")))["design_bootstrap_95ci"]
C = json.load(open(os.path.join(RES, "confirmed_mortality.json")))["confirmed_2009_2010"]["single_sample_all"]["ci95"]
o["per_cycle"]["valid_2021_2023"]["gain_ci"] = E["gain_rule"]; o["per_cycle"]["valid_2021_2023"]["gain_r2_ci"] = E["gain_R2_age65"]
o["per_cycle"]["old_2009_2010"]["gain_ci"] = C["gain_model"]
cyc = list(o["per_cycle"]); lab = [c.split("_", 1)[1].replace("_", "–") for c in cyc]
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.0), sharey=True)
for ax, key, title in [(axes[0], "gain", "vs DM/HTN rule"), (axes[1], "gain_r2", "vs rule + age ≥65")]:
    for i, c in enumerate(cyc):
        v = o["per_cycle"][c]; lo, hi = v[key + "_ci"]; y = len(cyc) - i + 1
        ax.plot([lo, hi], [y, y], color="#3b6ea5", lw=1.2); ax.plot(v[key], y, "s", color="#3b6ea5", ms=4.5)
    m = o["meta_random_effects"]["gain_vs_rule" if key == "gain" else "gain_vs_R2"]; p = o["pooled_10_cycles"]
    lo, hi = m["ci"]; ax.fill([lo, m["re"], hi, m["re"]], [0.5, 0.85, 0.5, 0.15], color="#c0504d")
    ax.axvline(0, color="grey", lw=0.8, ls=":"); ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.text(m["re"], -0.35, f"pooled {m['re']:.1f} ({lo:.1f} to {hi:.1f})", ha="center", va="center", fontsize=7.8, color="#c0504d"); ax.set_ylim(-0.9, len(cyc) + 1.6)
axes[0].set_yticks(list(range(len(cyc) + 1, 1, -1)) + [0.5]); axes[0].set_yticklabels(lab + ["Random-effects"], fontsize=7.2)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.text(0.6, 0.01, "Extra cases found (percentage points)", ha="center", fontsize=8.5); os.makedirs(FIG, exist_ok=True)
for ext in ["pdf", "png"]: fig.savefig(os.path.join(FIG, f"fig4_twenty_years.{ext}"), dpi=300, bbox_inches="tight")
print("saved")
