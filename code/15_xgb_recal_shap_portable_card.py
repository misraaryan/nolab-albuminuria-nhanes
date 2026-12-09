"""Step 15 (8+ round, 8 Dec 2026):
(A) Tuned XGBoost (settings from 09) with Platt recalibration fitted on 5-fold out-of-fold DEVELOPMENT predictions,
    applied unchanged to 2021-2023; equal-share comparison with the rule and with the logistic model; design CIs.
(B) SHAP (TreeSHAP via xgboost pred_contribs) on 2021-2023: mean |SHAP| per original variable.
(C) Portable points card: same construction as 08b but without the US poverty-line income item; cut-off matched to the
    rule's development share; performance overall and in non-Hispanic Asian adults.
Usage: python 15_xgb_recal_shap_portable_card.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, DMatrix

DATA, RES = sys.argv[1:3]
SEED = 2026; rng = np.random.default_rng(SEED)
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))
va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["rule"] = ((d.sr_dm.fillna(0) == 1) | (d.sr_htn.fillna(0) == 1)).astype(int)
    sh = d.self_health
    d["age_band"] = pd.cut(d.age, [0, 39, 49, 59, 69, 200], labels=False)
    d["sbp_band"] = pd.cut(d.sbp, [0, 119.99, 139.99, 159.99, 400], labels=False).fillna(0)
    d["obese"] = (d.bmi >= 30).astype(int)
    d["sr_dm0"] = d.sr_dm.fillna(0); d["sr_htn0"] = d.sr_htn.fillna(0)
    d["health_good"] = (sh == 3).astype(int); d["health_fp"] = sh.isin([4, 5]).astype(int)
NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]; FEATS = NUM + BIN + CAT
cast = {"educ": "float", "self_health": "float"}
Xtr, Xva = tr[FEATS].astype(cast), va[FEATS].astype(cast)
y_tr, y_va, w_tr, w_va = tr.albuminuria.values, va.albuminuria.values, tr.weight.values, va.weight.values
def pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
best = json.load(open(os.path.join(RES, "sensitivity_tuning.json")))["xgboost_tuning"]["best_params_full"]
LOG = Pipeline([("pre", pre()), ("clf", LogisticRegression(max_iter=5000, C=1.0))])
XGB = Pipeline([("pre", pre()), ("clf", XGBClassifier(random_state=SEED, n_jobs=4, **best))])
oof_log = cross_val_predict(LOG, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
oof_xgb = cross_val_predict(XGB, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
p_log = LOG.fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
p_xgb_raw = XGB.fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
platt = LogisticRegression(C=1e9, max_iter=1000).fit(lg(oof_xgb).reshape(-1, 1), y_tr)
cal = lambda p: platt.predict_proba(lg(p).reshape(-1, 1))[:, 1]
oof_xgbc, p_xgb = cal(oof_xgb), cal(p_xgb_raw)

def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
def thr_share(p, w, s):
    o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]
def slope(y, p): return float(LogisticRegression(C=1e9, max_iter=1000).fit(lg(p).reshape(-1, 1), y).coef_[0][0])
s_rule = np.average(tr.rule, weights=w_tr)
t_log, t_xgb = thr_share(oof_log, w_tr, s_rule), thr_share(oof_xgbc, w_tr, s_rule)
T = {"rule": va.rule.values, "logistic": (p_log >= t_log).astype(int), "xgb_recal": (p_xgb >= t_xgb).astype(int)}
out = {"A_xgb_recal": dict(platt_a_b=[float(platt.intercept_[0]), float(platt.coef_[0][0])],
        auc_logistic=roc_auc_score(y_va, p_log, sample_weight=w_va), auc_xgb=roc_auc_score(y_va, p_xgb, sample_weight=w_va),
        cal_slope_xgb_raw=slope(y_va, p_xgb_raw), cal_slope_xgb_recal=slope(y_va, p_xgb), cal_slope_logistic=slope(y_va, p_log),
        mean_pred_xgb_recal=100 * np.average(p_xgb, weights=w_va), observed=100 * np.average(y_va, weights=w_va),
        **{f"pct_tested_{k}": share(v, w_va) for k, v in T.items()}, **{f"sens_{k}": sens(y_va, v, w_va) for k, v in T.items()})}
A = out["A_xgb_recal"]; A["gain_xgb_vs_rule"] = A["sens_xgb_recal"] - A["sens_rule"]; A["gain_xgb_vs_logistic"] = A["sens_xgb_recal"] - A["sens_logistic"]

# (B) SHAP on validation, aggregated to original variables
pp = XGB.named_steps["pre"]; Z = pp.transform(Xva); names = pp.get_feature_names_out()
contrib = XGB.named_steps["clf"].get_booster().predict(DMatrix(Z), pred_contribs=True)[:, :-1]
def base(n):
    n = n.split("__", 1)[1]
    for f in FEATS:
        if n == f or n.startswith(f + "_") or n == f"missingindicator_{f}": return "age" if f == "age2" else f
    return n
agg = pd.Series(np.abs(contrib).mean(0), index=[base(n) for n in names]).groupby(level=0).sum().sort_values(ascending=False)
out["B_shap_mean_abs"] = agg.round(4).to_dict()
out["B_shap_share_pct"] = (100 * agg / agg.sum()).round(1).to_dict()

# (C) portable card (no income item)
PV = ["obese", "sr_dm0", "sr_htn0", "cvd", "current_smoker", "health_good", "health_fp"]
def design(d):
    X = pd.get_dummies(d.age_band.astype(int), prefix="age").drop(columns="age_0")
    X = X.join(pd.get_dummies(d.sbp_band.astype(int), prefix="sbp").drop(columns="sbp_0"))
    for c in PV: X[c] = d[c].fillna(0).values
    return X.astype(float)
Xp = design(tr); pl = LogisticRegression(C=1e6, max_iter=5000).fit(Xp, y_tr)
pts = {c: int(round(b * 4)) for c, b in zip(Xp.columns, pl.coef_[0])}
score = lambda d: design(d).reindex(columns=Xp.columns, fill_value=0).values @ np.array([pts[c] for c in Xp.columns])
tr["pcard"], va["pcard"] = score(tr), score(va)
cut = min(sorted(set(tr.pcard)), key=lambda c: abs(np.average(tr.pcard >= c, weights=w_tr) - s_rule))
T["card"] = (va.pcard.values >= cut).astype(int)
C = dict(points=pts, cutoff=int(cut), auc=roc_auc_score(y_va, va.pcard, sample_weight=w_va),
         pct_tested=share(T["card"], w_va), sens=sens(y_va, T["card"], w_va))
C["gain_vs_rule"] = C["sens"] - sens(y_va, T["rule"], w_va)
asn = (va.eth == "nh_asian").values
C["asian"] = dict(n=int(asn.sum()), cases=int(y_va[asn].sum()),
                  auc_card=roc_auc_score(y_va[asn], va.pcard.values[asn], sample_weight=w_va[asn]),
                  auc_logistic=roc_auc_score(y_va[asn], p_log[asn], sample_weight=w_va[asn]),
                  **{f"pct_tested_{k}": share(T[k][asn], w_va[asn]) for k in ["rule", "logistic", "card"]},
                  **{f"sens_{k}": sens(y_va[asn], T[k][asn], w_va[asn]) for k in ["rule", "logistic", "card"]})
C["asian"]["gain_card"] = C["asian"]["sens_card"] - C["asian"]["sens_rule"]
C["asian"]["gain_logistic"] = C["asian"]["sens_logistic"] - C["asian"]["sens_rule"]
out["C_portable_card"] = C

# design bootstrap
strata, psu = va.strata.values, va.psu.values
groups = {h: np.unique(psu[strata == h]) for h in np.unique(strata)}
idx_by = {(h, p): np.where((strata == h) & (psu == p))[0] for h, ids in groups.items() for p in ids}
rec = []
for _ in range(1000):
    mult = np.zeros(len(va))
    for h, ids in groups.items():
        n = len(ids); draw = rng.choice(ids, n - 1, replace=True)
        for p in ids: mult[idx_by[(h, p)]] = np.sum(draw == p) * n / (n - 1)
    w = w_va * mult; sr = sens(y_va, T["rule"], w)
    r = {"gain_xgb_vs_rule": sens(y_va, T["xgb_recal"], w) - sr, "gain_xgb_vs_logistic": sens(y_va, T["xgb_recal"], w) - sens(y_va, T["logistic"], w),
         "gain_card_vs_rule": sens(y_va, T["card"], w) - sr, "auc_card": roc_auc_score(y_va[w > 0], va.pcard.values[w > 0], sample_weight=w[w > 0])}
    wa = w * asn
    if wa[y_va == 1].sum() > 0:
        r["asian_gain_card"] = sens(y_va, T["card"] * asn, wa) - sens(y_va, T["rule"] * asn, wa)
        r["asian_gain_logistic"] = sens(y_va, T["logistic"] * asn, wa) - sens(y_va, T["rule"] * asn, wa)
    rec.append(r)
rec = pd.DataFrame(rec)
out["ci95_design"] = {c: np.percentile(rec[c].dropna(), [2.5, 97.5]).round(4).tolist() for c in rec.columns}
json.dump(out, open(os.path.join(RES, "xgb_recal_shap_portable_card.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
