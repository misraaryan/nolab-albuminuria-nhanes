"""Steps 5-6: train no-lab models on 2017-2020, validate on 2021-2023, compare with the
'test if diabetes or hypertension' rule and with the Muntner 2011 self-assessment tool.
Usage: python -I 02_model_and_compare.py <data_dir> <results_dir> <fig_dir>
All thresholds are chosen on TRAINING data only, then applied unchanged to validation."""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from xgboost import XGBClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DATA, RES, FIG = sys.argv[1:4]
for p in (RES, FIG): os.makedirs(p, exist_ok=True)
SEED = 2026; rng = np.random.default_rng(SEED)

tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))
va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))

for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int)
    d["rule_bp"] = ((d.rule == 1) | (d.sbp >= 140) | (d.dbp >= 90)).astype(int)
    # Muntner 2011 AJKD self-assessment tool, published equation (Appendix 1)
    sh = d.self_health
    m = (-5.1062 + 0.0318 * d.age + 0.000994 * (d.age - 65) ** 2
         + 0.3476 * (d.eth == "nh_black") + 0.2515 * d.male
         + 0.4383 * d.current_smoker.fillna(0)
         + 0.2615 * (sh == 3) + 0.5043 * (sh == 4) + 0.4545 * (sh == 5)
         + 0.8515 * d.sr_dm0 + 0.4755 * d.sr_htn0 + 0.3536 * d.stroke.fillna(0))
    d["p_muntner"] = 1 / (1 + np.exp(-m))

NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]
FEATS = NUM + BIN + CAT
y_tr, y_va = tr.albuminuria.values, va.albuminuria.values
w_tr, w_va = tr.weight.values, va.weight.values

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
    ("bin", SimpleImputer(strategy="most_frequent"), BIN),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT),
])
models = {
    "logistic": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))]),
    "xgboost": Pipeline([("pre", pre), ("clf", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=SEED, n_jobs=4))]),
}
Xtr = tr[FEATS].astype({"educ": "float", "self_health": "float"}); Xva = va[FEATS].astype({"educ": "float", "self_health": "float"})
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
p_tr, p_va, cv_auc = {}, {}, {}
for name, mdl in models.items():
    oof = cross_val_predict(mdl, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
    cv_auc[name] = roc_auc_score(y_tr, oof)
    mdl.fit(Xtr, y_tr)
    p_tr[name] = oof            # out-of-fold, used for choosing thresholds honestly
    p_va[name] = mdl.predict_proba(Xva)[:, 1]
p_tr["muntner"] = tr.p_muntner.values; p_va["muntner"] = va.p_muntner.values

# logistic coefficients
lr = models["logistic"]
names = lr.named_steps["pre"].get_feature_names_out()
coef = pd.DataFrame({"feature": names, "coef": lr.named_steps["clf"].coef_[0], "odds_ratio_per_unit_or_SD": np.exp(lr.named_steps["clf"].coef_[0])})
coef.to_csv(os.path.join(RES, "logistic_coefficients.csv"), index=False)

def wmetrics(y, t, w):
    tp = np.sum(w * (t == 1) * (y == 1)); fp = np.sum(w * (t == 1) * (y == 0))
    fn = np.sum(w * (t == 0) * (y == 1)); tn = np.sum(w * (t == 0) * (y == 0))
    return dict(pct_tested=100 * (tp + fp) / w.sum(), sensitivity=100 * tp / (tp + fn), specificity=100 * tn / (tn + fp),
                ppv=100 * tp / (tp + fp), npv=100 * tn / (tn + fn), tested_per_case=(tp + fp) / tp,
                pct_cases_missed=100 * fn / (tp + fn))

def wauc(y, p, w):
    return roc_auc_score(y, p, sample_weight=w)

def boot(fn, n=1000):
    vals = []
    idx = np.arange(len(va))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        vals.append(fn(b))
    return np.percentile(vals, [2.5, 97.5]).tolist()

def thr_matching_share(p, w, share):
    order = np.argsort(-p); cw = np.cumsum(w[order]) / w.sum()
    return p[order][np.searchsorted(cw, share)]

def thr_matching_sens(p, y, w, sens):
    pc, wc = p[y == 1], w[y == 1]
    order = np.argsort(-pc); cw = np.cumsum(wc[order]) / wc.sum()
    return pc[order][np.searchsorted(cw, sens)]

out = {"n_train": len(tr), "n_valid": len(va), "cv_auc_train": cv_auc}
# discrimination
disc = {}
for k in ["logistic", "xgboost", "muntner"]:
    disc[k] = dict(auc_weighted=wauc(y_va, p_va[k], w_va), auc_unweighted=roc_auc_score(y_va, p_va[k]),
                   auc_ci_weighted=boot(lambda b: wauc(y_va[b], p_va[k][b], w_va[b])),
                   brier=brier_score_loss(y_va, p_va[k]),
                   mean_pred=float(np.average(p_va[k], weights=w_va)), observed=float(np.average(y_va, weights=w_va)))
    # calibration intercept/slope (unweighted logistic recalibration)
    lp = np.log(np.clip(p_va[k], 1e-6, 1 - 1e-6) / (1 - np.clip(p_va[k], 1e-6, 1 - 1e-6)))
    cal = LogisticRegression(C=1e9, max_iter=1000).fit(lp.reshape(-1, 1), y_va)
    disc[k]["calibration_slope"] = float(cal.coef_[0][0])
    disc[k]["calibration_intercept_unadjusted"] = float(cal.intercept_[0])
disc["auc_diff_logistic_minus_muntner_ci"] = boot(lambda b: wauc(y_va[b], p_va["logistic"][b], w_va[b]) - wauc(y_va[b], p_va["muntner"][b], w_va[b]))
out["discrimination_validation"] = disc

# guideline comparison
rules = {"rule_dm_or_htn": "rule", "rule_dm_or_htn_or_measured_bp": "rule_bp"}
comp = []
for rname, col in rules.items():
    share_tr = np.average(tr[col], weights=w_tr)
    sens_tr = np.average(tr[col][y_tr == 1], weights=w_tr[y_tr == 1])
    r = wmetrics(y_va, va[col].values, w_va); r.update(strategy=rname, threshold=None); comp.append(r)
    for k in ["logistic", "xgboost", "muntner"]:
        for mode, t in [("same_share_tested", thr_matching_share(p_tr[k], w_tr, share_tr)),
                        ("same_sensitivity", thr_matching_sens(p_tr[k], y_tr, w_tr, sens_tr))]:
            r = wmetrics(y_va, (p_va[k] >= t).astype(int), w_va)
            r.update(strategy=f"{k}|{mode}|vs_{rname}", threshold=float(t)); comp.append(r)
    # CI for sensitivity gain at same share tested, logistic vs rule
    t = thr_matching_share(p_tr["logistic"], w_tr, share_tr)
    out[f"sens_gain_logistic_vs_{rname}_ci"] = boot(lambda b: wmetrics(y_va[b], (p_va["logistic"][b] >= t).astype(int), w_va[b])["sensitivity"]
                                                    - wmetrics(y_va[b], va[col].values[b], w_va[b])["sensitivity"])
comp = pd.DataFrame(comp); comp.to_csv(os.path.join(RES, "guideline_comparison_validation.csv"), index=False)

# who does the rule miss?
miss = va[(va.rule == 0)]
out["outside_rule"] = dict(pct_population=100 * np.average(va.rule == 0, weights=w_va),
                           prev_albuminuria=100 * np.average(miss.albuminuria, weights=miss.weight),
                           pct_of_all_cases=100 * np.sum(miss.weight * miss.albuminuria) / np.sum(w_va * y_va))

# decision curve (weighted net benefit)
ths = np.linspace(0.02, 0.40, 39); dca = []
for th in ths:
    row = {"threshold": th, "test_all": np.average(y_va, weights=w_va) - (1 - np.average(y_va, weights=w_va)) * th / (1 - th)}
    for k in ["logistic", "xgboost", "muntner"]:
        t = p_va[k] >= th
        tp = np.sum(w_va * t * y_va) / w_va.sum(); fp = np.sum(w_va * t * (1 - y_va)) / w_va.sum()
        row[k] = tp - fp * th / (1 - th)
    t = va.rule.values == 1
    tp = np.sum(w_va * t * y_va) / w_va.sum(); fp = np.sum(w_va * t * (1 - y_va)) / w_va.sum()
    row["rule_dm_or_htn"] = tp - fp * th / (1 - th); dca.append(row)
pd.DataFrame(dca).to_csv(os.path.join(RES, "decision_curve_validation.csv"), index=False)

json.dump(out, open(os.path.join(RES, "summary_validation.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float)); print(comp.round(2).to_string())

# compact plot data so figures can be rebuilt anywhere
grid = np.linspace(0, 1, 101); plotdata = {"fpr_grid": grid.tolist()}
for k in ["logistic", "xgboost", "muntner"]:
    f, t_, _ = roc_curve(y_va, p_va[k], sample_weight=w_va)
    plotdata[f"tpr_{k}"] = np.interp(grid, f, t_).round(4).tolist()
    q = pd.qcut(p_va[k], 10, labels=False, duplicates="drop")
    plotdata[f"cal_{k}"] = [[float(np.average(p_va[k][q == i], weights=w_va[q == i])), float(np.average(y_va[q == i], weights=w_va[q == i])), int((q == i).sum())] for i in np.unique(q)]
r0 = wmetrics(y_va, va.rule.values, w_va); plotdata["rule_point"] = [1 - r0["specificity"] / 100, r0["sensitivity"] / 100]
json.dump(plotdata, open(os.path.join(RES, "plotdata_validation.json"), "w"))

# figures
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
lab = {"logistic": "No-lab logistic", "xgboost": "No-lab XGBoost", "muntner": "Muntner 2011 tool"}
for k in lab:
    f, t_, _ = roc_curve(y_va, p_va[k], sample_weight=w_va)
    ax[0].plot(f, t_, label=f"{lab[k]} (AUC {disc[k]['auc_weighted']:.3f})")
r = wmetrics(y_va, va.rule.values, w_va)
ax[0].scatter(1 - r["specificity"] / 100, r["sensitivity"] / 100, marker="s", c="k", zorder=5, label="DM-or-HTN rule")
ax[0].plot([0, 1], [0, 1], ls=":", c="grey"); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("Sensitivity")
ax[0].set_title("A. ROC, NHANES 2021-2023"); ax[0].legend(fontsize=8, loc="lower right")
for k in lab:
    q = pd.qcut(p_va[k], 10, duplicates="drop")
    g = pd.DataFrame({"p": p_va[k], "y": y_va, "w": w_va, "q": q}).groupby("q", observed=True)
    ax[1].plot(g.apply(lambda s: np.average(s.p, weights=s.w)), g.apply(lambda s: np.average(s.y, weights=s.w)), "o-", label=lab[k])
mx = 0.6; ax[1].plot([0, mx], [0, mx], ls=":", c="grey"); ax[1].set_xlabel("Predicted risk"); ax[1].set_ylabel("Observed prevalence")
ax[1].set_title("B. Calibration (deciles)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_roc_calibration.png"), dpi=300); plt.savefig(os.path.join(FIG, "fig_roc_calibration.pdf"))
