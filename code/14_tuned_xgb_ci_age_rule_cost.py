"""Step 14 (re-review, 8 Dec 2026):
(a) Design-based 95% CI for tuned XGBoost minus logistic validation AUC (tuned settings = best_params_full from
    results/sensitivity_tuning.json, refitted on 2017-2020 exactly as in 09).
(b) Test cost per extra case if the broadest rule (DM, HTN, CVD, stroke or age >= 65) replaces the model at the
    current 35% budget: extra tests / extra cases, priced at $49 (36-64) per UACR (Cusick 2023, as in 10).
Usage: python 14_tuned_xgb_ci_age_rule_cost.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DATA, RES = sys.argv[1:3]
SEED = 2026; rng = np.random.default_rng(SEED)
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))
va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va): d["age2"] = (d.age - 50) ** 2 / 100
NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]; FEATS = NUM + BIN + CAT
cast = {"educ": "float", "self_health": "float"}
Xtr, Xva = tr[FEATS].astype(cast), va[FEATS].astype(cast)
y_tr, y_va, w_va = tr.albuminuria.values, va.albuminuria.values, va.weight.values
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
    ("bin", SimpleImputer(strategy="most_frequent"), BIN),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])
best = json.load(open(os.path.join(RES, "sensitivity_tuning.json")))["xgboost_tuning"]["best_params_full"]
p_log = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))]).fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
p_xgb = Pipeline([("pre", pre), ("clf", XGBClassifier(random_state=SEED, n_jobs=4, **best))]).fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
out = {"auc_logistic": roc_auc_score(y_va, p_log, sample_weight=w_va), "auc_xgb_tuned": roc_auc_score(y_va, p_xgb, sample_weight=w_va),
       "tuned_params": best}
out["auc_diff_xgb_tuned_minus_logistic"] = out["auc_xgb_tuned"] - out["auc_logistic"]

strata, psu = va.strata.values, va.psu.values
groups = {h: np.unique(psu[strata == h]) for h in np.unique(strata)}
idx_by = {(h, p): np.where((strata == h) & (psu == p))[0] for h, ids in groups.items() for p in ids}
diffs = []
for _ in range(1000):
    mult = np.zeros(len(va))
    for h, ids in groups.items():
        n = len(ids); draw = rng.choice(ids, n - 1, replace=True)
        for p in ids: mult[idx_by[(h, p)]] = np.sum(draw == p) * n / (n - 1)
    w = w_va * mult; m = w > 0
    diffs.append(roc_auc_score(y_va[m], p_xgb[m], sample_weight=w[m]) - roc_auc_score(y_va[m], p_log[m], sample_weight=w[m]))
out["auc_diff_ci95_design"] = np.percentile(diffs, [2.5, 97.5]).round(4).tolist()

e = json.load(open(os.path.join(RES, "expanded_rule_missing.json")))["expanded_rules_point"]
prev = 100 * np.average(y_va, weights=w_va)
m35, r3 = e["rule"], e["R3_cvd_age65"]
extra_tests = r3["rule_pct_tested"] - m35["model_pct_tested"]          # % of adults
extra_cases = prev * (r3["rule_sens"] - m35["model_sens"]) / 100       # % of adults
tpc = extra_tests / extra_cases
out["broad_rule_vs_model_at_35pct"] = dict(extra_tests_pct_adults=extra_tests, extra_sens_points=r3["rule_sens"] - m35["model_sens"],
                                           tests_per_extra_case=tpc, usd_per_extra_case=[tpc * 36, tpc * 49, tpc * 64])
json.dump(out, open(os.path.join(RES, "tuned_xgb_ci_age_rule_cost.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
