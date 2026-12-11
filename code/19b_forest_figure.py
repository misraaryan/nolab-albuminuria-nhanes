"""Step 19b (11 Dec 2026): Fig. 2 of the paper, redrawn for LNCS page width. Forest plot of the frozen model's gain over
three rules in ten NHANES cycles: the diabetes-or-hypertension rule and the rule plus age >= 65 (script 16c, CIs for
2009-2010 and 2021-2023 from the main analyses as in 16d), and the best alternative 3-item rule chosen on 2017-2020
(diabetes OR age >= 65 OR measured BP >= 140/90; script 19).
Usage: python 19b_forest_figure.py <results_dir> <figures_dir>"""
import sys, os, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES, FIG = sys.argv[1:3]
o = json.load(open(os.path.join(RES, "twenty_years.json")))
E = json.load(open(os.path.join(RES, "expanded_rule_missing.json")))["design_bootstrap_95ci"]
C = json.load(open(os.path.join(RES, "confirmed_mortality.json")))["confirmed_2009_2010"]["single_sample_all"]["ci95"]
o["per_cycle"]["valid_2021_2023"]["gain_ci"] = E["gain_rule"]; o["per_cycle"]["valid_2021_2023"]["gain_r2_ci"] = E["gain_R2_age65"]
o["per_cycle"]["old_2009_2010"]["gain_ci"] = C["gain_model"]
S = json.load(open(os.path.join(RES, "simple_rule_racefree_weights.json")))
cyc = list(o["per_cycle"]); lab = [c.split("_", 1)[1].replace("_", "–") for c in cyc]
panels = [("A. vs DM/HTN rule", lambda c: (o["per_cycle"][c]["gain"], o["per_cycle"][c]["gain_ci"]), o["meta_random_effects"]["gain_vs_rule"]),
          ("B. vs DM/HTN + age ≥65", lambda c: (o["per_cycle"][c]["gain_r2"], o["per_cycle"][c]["gain_r2_ci"]), o["meta_random_effects"]["gain_vs_R2"]),
          ("C. vs best 3-item rule*", lambda c: (S["per_cycle"][c]["gains"]["model_vs_best_k3"]["est"], S["per_cycle"][c]["gains"]["model_vs_best_k3"]["ci"]),
           S["random_effects"]["model_vs_best_k3"])]
plt.rcParams.update({"font.size": 9})
fig, axes = plt.subplots(1, 3, figsize=(6.8, 3.0), sharey=True)
for ax, (title, get, m) in zip(axes, panels):
    for i, c in enumerate(cyc):
        est, (lo, hi) = get(c); y = len(cyc) - i + 1
        ax.plot([lo, hi], [y, y], color="#3b6ea5", lw=1.3); ax.plot(est, y, "s", color="#3b6ea5", ms=4.5)
    lo, hi = m["ci"]; ax.fill([lo, m["re"], hi, m["re"]], [0.5, 0.9, 0.5, 0.1], color="#c0504d")
    ax.axvline(0, color="grey", lw=0.8, ls=":"); ax.set_title(title, fontsize=9)
    ax.set_xlim(-6, 18); ax.set_xticks([-5, 0, 5, 10, 15]); ax.tick_params(labelsize=8.5)
    ax.text(5.5, -0.5, f"pooled {m['re']:.1f} ({lo:.1f} to {hi:.1f})", ha="center", va="center", fontsize=8.5, color="#c0504d")
    ax.set_ylim(-1.1, len(cyc) + 1.6)
axes[0].set_yticks(list(range(len(cyc) + 1, 1, -1)) + [0.5]); axes[0].set_yticklabels(lab + ["Random effects"], fontsize=8.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.text(0.58, 0.015, "Extra cases found by the model at the same testing share (percentage points)", ha="center", fontsize=9)
os.makedirs(FIG, exist_ok=True)
for ext in ["pdf", "png"]: fig.savefig(os.path.join(FIG, f"fig2_forest_three_rules.{ext}"), dpi=300, bbox_inches="tight")
print("saved")
