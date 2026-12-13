"""Fig. 1 of the paper: (A) cases found vs adults tested, (B) decile calibration, (C) decision curves, NHANES 2021-2023.
Reads benchmark_reclass_asian.json (script 17), plotdata_validation.json (script 02) and decision_curve_validation.csv.
Usage: python fig1_three_panel.py <results_dir> <out_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES, OUT = sys.argv[1:3]
J = json.load(open(os.path.join(RES, "benchmark_reclass_asian.json")))
fr, bench = J["D_frontier_2021_2023"], J["C_benchmark_2021_2023"]
pdv = json.load(open(os.path.join(RES, "plotdata_validation.json")))
dca = pd.read_csv(os.path.join(RES, "decision_curve_validation.csv"))
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig, ax = plt.subplots(1, 3, figsize=(4.8, 2.75))
lab = {"logistic": "Logistic", "xgboost": "XGBoost", "muntner": "Muntner"}
col = {"logistic": "#1f77b4", "xgboost": "#ff7f0e", "muntner": "#2ca02c"}
ls_ = {"logistic": "-", "xgboost": "--", "muntner": ":"}
for k in lab:
    ax[0].plot(fr["share_grid_pct"], fr[k], c=col[k], ls=ls_[k], lw=1.5 if k == "logistic" else 1.1, label=f"{lab[k]} ({bench[k]['auc_w']:.3f})")
mk = {"DM/HTN rule": "s", "+ BP>=140/90": "^", "+ HbA1c>=6.5%": "o", "+ CVD/stroke": "v", "+ age>=65": "D", "+ CVD/stroke/age>=65": "*"}
mfc = {"DM/HTN rule": "k", "+ BP>=140/90": "w", "+ HbA1c>=6.5%": "w", "+ CVD/stroke": "k", "+ age>=65": "w", "+ CVD/stroke/age>=65": "k"}
lab_r = {"DM/HTN rule": "DM/HTN rule", "+ BP>=140/90": "+BP$\\geq$140/90", "+ HbA1c>=6.5%": "+HbA1c$\\geq$6.5%", "+ CVD/stroke": "+CVD/stroke",
         "+ age>=65": "+age$\\geq$65", "+ CVD/stroke/age>=65": "+CVD/stroke/age$\\geq$65"}
for r, (x, y) in fr["rules"].items():
    ax[0].scatter(x, y, marker=mk[r], facecolors=mfc[r], edgecolors="k", linewidths=0.8, s=55 if mk[r] == "*" else 20, zorder=5, label=lab_r[r])
ax[0].set_xlim(25, 55); ax[0].set_ylim(55, 90); ax[0].set_xlabel("Adults tested (%)"); ax[0].set_ylabel("Cases found (%)"); ax[0].set_title("A. Cases found")
for k in lab:
    c_ = np.array(pdv[f"cal_{k}"]); ax[1].plot(c_[:, 0], c_[:, 1], marker="o", ls=ls_[k], c=col[k], ms=2.5, lw=1.0)
ax[1].plot([0, 0.6], [0, 0.6], ls=":", c="grey"); ax[1].set_xlabel("Predicted risk"); ax[1].set_ylabel("Observed prevalence"); ax[1].set_title("B. Calibration")
t = dca.threshold * 100
ax[2].plot(t, dca.test_all, c="grey", lw=0.9, ls="-.", label="Test all")
ax[2].plot(t, dca.rule_dm_or_htn, c="k", lw=1.1, label="DM/HTN rule")
for k in ("logistic", "xgboost"): ax[2].plot(t, dca[k], c=col[k], ls=ls_[k], lw=1.3 if k == "logistic" else 1.0)
ax[2].axhline(0, c="grey", lw=0.5); ax[2].set_xlabel("Threshold probability (%)"); ax[2].set_ylabel("Net benefit"); ax[2].set_title("C. Decision curve"); ax[2].set_xlim(2, 40); ax[2].set_ylim(-0.005, 0.09)
h, l = ax[0].get_legend_handles_labels(); nm = len(lab)
fig.legend(h[:nm], l[:nm], fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1, title="Model (AUC); panel C shows logistic and XGBoost", title_fontsize=6.5, frameon=False, handlelength=1.8)
fig.legend(h[nm:], l[nm:], fontsize=6.5, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=3, title="Rules (panel A)", title_fontsize=6.5, frameon=False, handlelength=1.0, columnspacing=0.5, handletextpad=0.3)
plt.tight_layout(rect=(0, 0.26, 1, 1), w_pad=0.6)
plt.savefig(os.path.join(OUT, "fig1_frontier_calibration_dca.pdf")); plt.savefig(os.path.join(OUT, "fig1_frontier_calibration_dca.png"), dpi=250)
