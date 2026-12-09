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
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(9, 3.9))
lab = {"logistic": "No-lab logistic", "xgboost": "No-lab XGBoost", "muntner": "Muntner 2011 tool"}
col = {"logistic": "#1f77b4", "xgboost": "#ff7f0e", "muntner": "#2ca02c"}
for k in lab:
    ax[0].plot(fr["share_grid_pct"], fr[k], c=col[k], lw=1.8 if k == "logistic" else 1.2, label=f"{lab[k]} ({bench[k]['auc_w']:.3f})")
mk = {"DM/HTN rule": "s", "+ BP>=140/90": "^", "+ HbA1c>=6.5%": "D", "+ CVD/stroke": "v", "+ age>=65": "P", "+ CVD/stroke/age>=65": "X"}
lab_r = {"DM/HTN rule": "DM/HTN rule", "+ BP>=140/90": "+ BP $\\geq$140/90", "+ HbA1c>=6.5%": "+ HbA1c $\\geq$6.5%",
         "+ CVD/stroke": "+ CVD/stroke", "+ age>=65": "+ age $\\geq$65", "+ CVD/stroke/age>=65": "+ CVD/stroke/age $\\geq$65"}
for r, (x, y) in fr["rules"].items():
    ax[0].scatter(x, y, marker=mk[r], c="k", s=36, zorder=5, label=lab_r[r])
ax[0].set_xlim(25, 55); ax[0].set_ylim(55, 90)
ax[0].set_xlabel("Adults tested (%)"); ax[0].set_ylabel("Albuminuria cases found (%)")
ax[0].set_title("A. Cases found vs testing budget"); ax[0].legend(fontsize=7.5, loc="lower right", ncol=2, columnspacing=0.8, handlelength=1.6)
for k in lab:
    c_ = np.array(pdv[f"cal_{k}"]); ax[1].plot(c_[:, 0], c_[:, 1], "o-", c=col[k], ms=3.5, label=lab[k])
ax[1].plot([0, 0.6], [0, 0.6], ls=":", c="grey"); ax[1].set_xlabel("Predicted risk"); ax[1].set_ylabel("Observed prevalence")
ax[1].set_title("B. Calibration (deciles)"); ax[1].legend(fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_frontier_calibration.pdf")); plt.savefig(os.path.join(FIG, "fig2_frontier_calibration.png"), dpi=300)
