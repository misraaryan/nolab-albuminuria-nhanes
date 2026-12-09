"""Step 6b: (a) survey-design bootstrap CIs (Rao-Wu rescaling: resample n_h-1 PSUs within each stratum,
rescale weights by n_h/(n_h-1)); (b) hybrid strategy = keep the guideline rule AND add model-high-risk adults
outside it; Refits the same models as 02 (same seed/settings) so predictions match.
Usage: python -I 04_design_bootstrap_hybrid.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DATA, RES = sys.argv[1:3]; os.makedirs(RES, exist_ok=True)
SEED = 2026; rng = np.random.default_rng(SEED)
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))
va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int)
    d["rule_bp"] = ((d.rule == 1) | (d.sbp >= 140) | (d.dbp >= 90)).astype(int)
    sh = d.self_health
    m = (-5.1062 + 0.0318 * d.age + 0.000994 * (d.age - 65) ** 2 + 0.3476 * (d.eth == "nh_black") + 0.2515 * d.male
         + 0.4383 * d.current_smoker.fillna(0) + 0.2615 * (sh == 3) + 0.5043 * (sh == 4) + 0.4545 * (sh == 5)
         + 0.8515 * d.sr_dm0 + 0.4755 * d.sr_htn0 + 0.3536 * d.stroke.fillna(0))
    d["p_muntner"] = 1 / (1 + np.exp(-m))
NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]; FEATS = NUM + BIN + CAT
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
    ("bin", SimpleImputer(strategy="most_frequent"), BIN),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])
models = {"logistic": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))]),
          "xgboost": Pipeline([("pre", pre), ("clf", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, random_state=SEED, n_jobs=4))])}
cast = {"educ": "float", "self_health": "float"}
Xtr, Xva = tr[FEATS].astype(cast), va[FEATS].astype(cast)
y_tr, y_va, w_tr, w_va = tr.albuminuria.values, va.albuminuria.values, tr.weight.values, va.weight.values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
p_tr, p_va = {}, {}
for k, mdl in models.items():
    p_tr[k] = cross_val_predict(mdl, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
    p_va[k] = mdl.fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
p_tr["muntner"], p_va["muntner"] = tr.p_muntner.values, va.p_muntner.values
out = {"check_auc_weighted_matches_02": {k: roc_auc_score(y_va, p_va[k], sample_weight=w_va) for k in p_va}}

def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
def thr_share(p, w, s):
    o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]

# ---- hybrid: rule + model among rule-negative, extra share chosen on training ----
hyb = []
for extra in [0.05, 0.10, 0.15]:
    neg = tr.rule.values == 0
    # threshold among rule-negatives so that extra share of the WHOLE population is added
    t = thr_share(p_tr["logistic"][neg], w_tr[neg], extra * w_tr.sum() / w_tr[neg].sum())
    tv = ((va.rule.values == 1) | (p_va["logistic"] >= t)).astype(int)
    yld_neg = va.rule.values == 0
    hyb.append(dict(extra_share_target=100 * extra, threshold=float(t), pct_tested=share(tv, w_va), sensitivity=sens(y_va, tv, w_va),
                    rule_sensitivity=sens(y_va, va.rule.values, w_va),
                    ppv_among_added=100 * np.sum(w_va * (tv == 1) * yld_neg * y_va) / np.sum(w_va * (tv == 1) * yld_neg),
                    pct_of_missed_cases_recovered=100 * np.sum(w_va * (tv == 1) * yld_neg * y_va) / np.sum(w_va * yld_neg * y_va),
                    _t=t))
out["hybrid_rule_plus_model"] = [{k: v for k, v in h.items() if k != "_t"} for h in hyb]

# ---- Rao-Wu design bootstrap on validation ----
strata = va.strata.values; psu = va.psu.values
groups = {}
for h in np.unique(strata):
    ids = np.unique(psu[strata == h]); groups[h] = ids
out["design"] = {"n_strata": len(groups), "psus_per_stratum": sorted({len(v) for v in groups.values()})}
idx_by = {(h, p): np.where((strata == h) & (psu == p))[0] for h, ids in groups.items() for p in ids}

def rw_weights():
    mult = np.zeros(len(va))
    for h, ids in groups.items():
        n = len(ids)
        if n < 2: mult[strata == h] = 1.0; continue
        draw = rng.choice(ids, n - 1, replace=True)
        for p in ids:
            c = np.sum(draw == p); mult[idx_by[(h, p)]] = c * n / (n - 1)
    return w_va * mult

share_tr = np.average(tr.rule, weights=w_tr); share_tr_bp = np.average(tr.rule_bp, weights=w_tr)
t_l = thr_share(p_tr["logistic"], w_tr, share_tr); t_lbp = thr_share(p_tr["logistic"], w_tr, share_tr_bp)
B = 1000; rec = []
for _ in range(B):
    w = rw_weights(); m = w > 0
    r = {k: roc_auc_score(y_va[m], p_va[k][m], sample_weight=w[m]) for k in ["logistic", "xgboost", "muntner"]}
    r["auc_diff_log_munt"] = r["logistic"] - r["muntner"]
    r["auc_diff_xgb_log"] = r["xgboost"] - r["logistic"]
    r["sens_rule"] = sens(y_va, va.rule.values, w); r["sens_log_same_share"] = sens(y_va, (p_va["logistic"] >= t_l).astype(int), w)
    r["sens_gain_vs_rule"] = r["sens_log_same_share"] - r["sens_rule"]
    r["sens_gain_vs_rule_bp"] = sens(y_va, (p_va["logistic"] >= t_lbp).astype(int), w) - sens(y_va, va.rule_bp.values, w)
    for h in hyb:
        tv = ((va.rule.values == 1) | (p_va["logistic"] >= h["_t"])).astype(int)
        r[f"hybrid_gain_{int(h['extra_share_target'])}"] = sens(y_va, tv, w) - r["sens_rule"]
    r["prev"] = 100 * np.average(y_va, weights=w)
    rec.append(r)
rec = pd.DataFrame(rec)
out["design_bootstrap_95ci"] = {c: np.percentile(rec[c], [2.5, 97.5]).round(4).tolist() for c in rec.columns}
out["design_bootstrap_B"] = B

json.dump(out, open(os.path.join(RES, "design_bootstrap_hybrid.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
