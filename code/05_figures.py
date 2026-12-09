"""Paper figures rebuilt from results/plotdata_validation.json and decision_curve_validation.csv.
Usage: python -I 05_figures.py <results_dir> <fig_dir>"""
import sys, os, json, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES, FIG = sys.argv[1:3]; os.makedirs(FIG, exist_ok=True)
pdat = json.load(open(os.path.join(RES, "plotdata_validation.json")))
summ = json.load(open(os.path.join(RES, "summary_validation.json")))["discrimination_validation"]
dca = pd.read_csv(os.path.join(RES, "decision_curve_validation.csv"))
C = {"logistic": "#257de0", "xgboost": "#f47230", "muntner": "#00b894"}
LAB = {"logistic": "No-lab logistic", "xgboost": "No-lab XGBoost", "muntner": "Muntner 2011 tool"}
SHORT = {"logistic": "Logistic", "xgboost": "XGBoost", "muntner": "Muntner"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
def style(ax):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.6))
for k in C:
    ax[0].plot(pdat["fpr_grid"], pdat[f"tpr_{k}"], color=C[k], lw=2, label=f"{SHORT[k]} ({summ[k]['auc_weighted']:.3f})")
fx, fy = pdat["rule_point"]
ax[0].plot([fx], [fy], marker="s", ms=8, color=INK, mec="white", mew=1.5, ls="none", label="DM-or-HTN rule", zorder=5)
ax[0].annotate("Guideline rule", (fx, fy), xytext=(fx + 0.08, fy - 0.12), color=INK, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax[0].plot([0, 1], [0, 1], ls=":", color=INK2, lw=1)
ax[0].set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01)); ax[0].set_title("A. ROC, 2021–2023", loc="left", fontsize=10, color=INK)
ax[0].legend(fontsize=7, loc="lower right", frameon=False, handlelength=1.0, borderaxespad=0.1, labelspacing=0.25); style(ax[0])
for k in C:
    pts = pdat[f"cal_{k}"]
    ax[1].plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[k], lw=2, ms=4.5, mec="white", mew=1, label=LAB[k])
ax[1].plot([0, 0.5], [0, 0.5], ls=":", color=INK2, lw=1)
ax[1].set(xlabel="Mean predicted risk", ylabel="Observed prevalence", xlim=(0, 0.5), ylim=(0, 0.5))
ax[1].set_title("B. Calibration (deciles)", loc="left", fontsize=10, color=INK); ax[1].legend(fontsize=7.5, loc="upper left", frameon=False, handlelength=1.2); style(ax[1])
plt.tight_layout(); [plt.savefig(os.path.join(FIG, f"fig2_roc_calibration.{e}"), dpi=300) for e in ("pdf", "png")]; plt.close()

fig, ax = plt.subplots(figsize=(4.6, 1.95))
for k in C: ax.plot(dca.threshold, dca[k], color=C[k], lw=2, label=LAB[k])
ax.plot(dca.threshold, dca.rule_dm_or_htn, color=INK, lw=2, ls="--", label="DM-or-HTN rule")
ax.plot(dca.threshold, dca.test_all, color=INK2, lw=1, ls=":", label="Test everyone")
ax.axhline(0, color=INK2, lw=0.8, label="Test no one")
ax.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0.02, 0.40), ylim=(-0.02, 0.09))
ax.set_title("Decision curves, 2021–2023", loc="left", fontsize=10, color=INK); ax.legend(fontsize=8.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.5, labelspacing=0.3); style(ax)
plt.tight_layout(); [plt.savefig(os.path.join(FIG, f"fig3_decision_curve.{e}"), dpi=300) for e in ("pdf", "png")]; plt.close()
print("figures written")
