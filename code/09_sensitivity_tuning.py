"""Step 9: reviewer-proofing checks.
(A) Survey-weighted vs unweighted fitting of the no-lab logistic model.
(B) Hyperparameter tuning: nested CV for XGBoost (random search) and for the logistic penalty C.
Same cohorts, predictors and preprocessing as 02. Thresholds from training out-of-fold predictions only.
Usage: python 09_sensitivity_tuning.py <data_dir> <results_dir>   -> results/sensitivity_tuning.json"""
import sys, os, json, time
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DATA, RES = sys.argv[1:3]
os.makedirs(RES, exist_ok=True)
SEED = 2026; t0 = time.time()
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))
va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["rule"] = ((d.sr_dm.fillna(0) == 1) | (d.sr_htn.fillna(0) == 1)).astype(int)
NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]
FEATS = NUM + BIN + CAT
Xtr = tr[FEATS].astype({"educ": "float", "self_health": "float"}); Xva = va[FEATS].astype({"educ": "float", "self_health": "float"})
y_tr, y_va = tr.albuminuria.values, va.albuminuria.values
w_tr, w_va = tr.weight.values, va.weight.values
wn_tr = w_tr / w_tr.mean()          # normalised weights for fitting
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
    ("bin", SimpleImputer(strategy="most_frequent"), BIN),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])
LOG = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))])
XGB_FIXED = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
def xgb(**kw): return Pipeline([("pre", pre), ("clf", XGBClassifier(random_state=SEED, n_jobs=4, **kw))])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

def oof(model, sw=None):
    p = np.zeros(len(y_tr))
    for a, b in cv.split(Xtr, y_tr):
        m = clone(model)
        m.fit(Xtr.iloc[a], y_tr[a], **({"clf__sample_weight": sw[a]} if sw is not None else {}))
        p[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
    return p
def thr_share(p, w, share):
    o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, share)]
def wmet(y, t, w):
    tp = np.sum(w * (t == 1) * (y == 1)); fn = np.sum(w * (t == 0) * (y == 1))
    return {"pct_tested": 100 * np.sum(w * (t == 1)) / w.sum(), "sens": 100 * tp / (tp + fn)}
def cal_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return float(LogisticRegression(C=1e9, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0][0])
share_rule = np.average(tr.rule, weights=w_tr)
rule_va = wmet(y_va, va.rule.values, w_va)

def evaluate(model, sw=None):
    p_oof = oof(model, sw)
    m = clone(model).fit(Xtr, y_tr, **({"clf__sample_weight": sw} if sw is not None else {}))
    p = m.predict_proba(Xva)[:, 1]
    t = thr_share(p_oof, w_tr, share_rule); s = wmet(y_va, (p >= t).astype(int), w_va)
    return m, {"cv_auc_unweighted": roc_auc_score(y_tr, p_oof), "cv_auc_weighted": roc_auc_score(y_tr, p_oof, sample_weight=w_tr),
               "valid_auc_w": roc_auc_score(y_va, p, sample_weight=w_va),
               "mean_pred_w": 100 * np.average(p, weights=w_va), "obs_prev_w": 100 * np.average(y_va, weights=w_va),
               "cal_slope": cal_slope(y_va, p), "threshold": float(t),
               "same_share": s, "gain_vs_rule": s["sens"] - rule_va["sens"]}

out = {"rule_valid": rule_va, "share_rule_train": share_rule}
# (A) weighted vs unweighted fitting
_, out["logistic_unweighted"] = evaluate(LOG)
m_w, out["logistic_weighted"] = evaluate(LOG, wn_tr)
out["logistic_weighted"]["intercept_raw_scale_note"] = "standardised-scale intercept"
out["logistic_weighted"]["intercept"] = float(m_w.named_steps["clf"].intercept_[0])
print("A done", round(time.time() - t0), "s", flush=True)

# (B1) logistic penalty C: nested CV
grid_C = {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
inner = StratifiedKFold(3, shuffle=True, random_state=SEED + 1)
p_nest, chosen = np.zeros(len(y_tr)), []
for a, b in cv.split(Xtr, y_tr):
    gs = GridSearchCV(LOG, grid_C, scoring="roc_auc", cv=inner, n_jobs=1).fit(Xtr.iloc[a], y_tr[a])
    p_nest[b] = gs.predict_proba(Xtr.iloc[b])[:, 1]; chosen.append(gs.best_params_["clf__C"])
gs_full = GridSearchCV(LOG, grid_C, scoring="roc_auc", cv=cv, n_jobs=1).fit(Xtr, y_tr)
out["logistic_tuning"] = {"grid": grid_C["clf__C"], "nested_cv_auc_tuned": roc_auc_score(y_tr, p_nest),
                          "cv_auc_fixed_C1": out["logistic_unweighted"]["cv_auc_unweighted"], "C_chosen_per_outer_fold": chosen,
                          "C_chosen_full": gs_full.best_params_["clf__C"],
                          "valid_auc_w_tuned": roc_auc_score(y_va, gs_full.predict_proba(Xva)[:, 1], sample_weight=w_va),
                          "cv_auc_by_C": dict(zip(map(str, grid_C["clf__C"]), gs_full.cv_results_["mean_test_score"].tolist()))}
print("B1 done", round(time.time() - t0), "s", flush=True)

# (B2) XGBoost random search, nested
space = {"clf__n_estimators": [100, 200, 300, 500, 800], "clf__max_depth": [2, 3, 4, 5, 6],
         "clf__learning_rate": [0.01, 0.02, 0.05, 0.1, 0.2], "clf__min_child_weight": [1, 5, 10, 20],
         "clf__subsample": [0.6, 0.8, 1.0], "clf__colsample_bytree": [0.6, 0.8, 1.0], "clf__reg_lambda": [0.1, 1.0, 10.0]}
N_ITER = 30
_, out["xgboost_fixed"] = evaluate(xgb(**XGB_FIXED))
p_nest, chosen = np.zeros(len(y_tr)), []
for a, b in cv.split(Xtr, y_tr):
    rs = RandomizedSearchCV(xgb(), space, n_iter=N_ITER, scoring="roc_auc", cv=inner, random_state=SEED, n_jobs=1).fit(Xtr.iloc[a], y_tr[a])
    p_nest[b] = rs.predict_proba(Xtr.iloc[b])[:, 1]; chosen.append({k.replace("clf__", ""): v for k, v in rs.best_params_.items()})
rs_full = RandomizedSearchCV(xgb(), space, n_iter=N_ITER, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1).fit(Xtr, y_tr)
best = {k.replace("clf__", ""): v for k, v in rs_full.best_params_.items()}
_, tuned_eval = evaluate(xgb(**best))
out["xgboost_tuning"] = {"n_iter": N_ITER, "space": {k.replace("clf__", ""): v for k, v in space.items()},
                         "nested_cv_auc_tuned": roc_auc_score(y_tr, p_nest), "cv_auc_fixed": out["xgboost_fixed"]["cv_auc_unweighted"],
                         "best_params_per_outer_fold": chosen, "best_params_full": best, "best_inner_cv_auc_full": rs_full.best_score_,
                         "tuned_model": tuned_eval}
out["seconds"] = round(time.time() - t0)
json.dump(out, open(os.path.join(RES, "sensitivity_tuning.json"), "w"), indent=1, default=float)
print(json.dumps(out, default=float))
