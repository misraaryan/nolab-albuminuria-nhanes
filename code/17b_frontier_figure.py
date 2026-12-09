"""Step 17b: Fig. 1 of the paper. (A) budget-yield frontier: share of albuminuria cases found against share of adults
tested in NHANES 2021-2023, for each model, with every comparator rule as a point; (B) decile calibration.
Reads results/benchmark_reclass_asian.json (script 17) and results/plotdata_validation.json (script 02).
Usage: python 17b_frontier_figure.py <results_dir> <fig_dir>"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES, FIG = sys.argv[1:3]; os.makedirs(FIG, exist_ok=True)
J = json.load(open(os.path.join(RES, "benchmark_reclass_asian.json")))
fr, bench = J["D_frontier_2021_2023"], J["C_benchmark_2021_2023"]
pdv = json.load(open(os.path.join(RES, "plotdata_validation.json")))
plt.rcParams.update({"font.size": 9.5})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
calx = J.get("calibration_deciles_2021_2023", {})
lab = {"logistic": "Logistic", "xgboost": "XGBoost", "ebm": "EBM", "muntner": "Muntner 2011"}
lab = {k: v for k, v in lab.items() if k in fr}
col = {"logistic": "#1f77b4", "xgboost": "#ff7f0e", "ebm": "#9467bd", "muntner": "#2ca02c"}
ls_ = {"logistic": "-", "xgboost": "--", "ebm": "-.", "muntner": ":"}
for k in lab:
    ax[0].plot(fr["share_grid_pct"], fr[k], c=col[k], ls=ls_[k], lw=1.8 if k == "logistic" else 1.3, label=f"{lab[k]} ({bench[k]['auc_w']:.3f})")
mk = {"DM/HTN rule": "s", "+ BP>=140/90": "^", "+ HbA1c>=6.5%": "o", "+ CVD/stroke": "v", "+ age>=65": "D", "+ CVD/stroke/age>=65": "*"}
mfc = {"DM/HTN rule": "k", "+ BP>=140/90": "w", "+ HbA1c>=6.5%": "w", "+ CVD/stroke": "k", "+ age>=65": "w", "+ CVD/stroke/age>=65": "k"}
lab_r = {"DM/HTN rule": "DM/HTN rule", "+ BP>=140/90": "+ BP$\\geq$140/90", "+ HbA1c>=6.5%": "+ HbA1c$\\geq$6.5%",
         "+ CVD/stroke": "+ CVD/stroke", "+ age>=65": "+ age$\\geq$65", "+ CVD/stroke/age>=65": "+ CVD/stroke/age$\\geq$65"}
for r, (x, y) in fr["rules"].items():
    ax[0].scatter(x, y, marker=mk[r], facecolors=mfc[r], edgecolors="k", linewidths=1.0, s=70 if mk[r] == "*" else 30, zorder=5, label=lab_r[r])
ax[0].set_xlim(25, 55); ax[0].set_ylim(55, 90)
ax[0].set_xlabel("Adults tested (%)"); ax[0].set_ylabel("Albuminuria cases found (%)")
ax[0].set_title("A. Cases found vs budget"); h, l = ax[0].get_legend_handles_labels(); nm = len(lab)
fig.legend(h[:nm], l[:nm], fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, handletextpad=0.4, title="Model (AUC), panels A and B", title_fontsize=8, handlelength=2.0, columnspacing=0.8, frameon=False)
fig.legend(h[nm:], l[nm:], fontsize=8, loc="lower right", bbox_to_anchor=(0.995, 0.0), ncol=3, title="Rules (panel A)", title_fontsize=8, handlelength=1.0, columnspacing=0.6, handletextpad=0.3, frameon=False)
for k in lab:
    c_ = np.array(pdv[f"cal_{k}"] if f"cal_{k}" in pdv else calx[k]); ax[1].plot(c_[:, 0], c_[:, 1], marker="o", ls=ls_[k], c=col[k], ms=3.5, label=lab[k])
ax[1].plot([0, 0.6], [0, 0.6], ls=":", c="grey"); ax[1].set_xlabel("Predicted risk"); ax[1].set_ylabel("Observed prevalence")
ax[1].set_title("B. Calibration (deciles)")
plt.tight_layout(rect=(0, 0.185, 1, 1))
plt.savefig(os.path.join(FIG, "fig2_frontier_calibration.pdf")); plt.savefig(os.path.join(FIG, "fig2_frontier_calibration.png"), dpi=300)
