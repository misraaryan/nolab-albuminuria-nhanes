"""Muntner 2011 tool vs logistic model restricted to adults >=45 (the tool's derivation range).
Models are the same fits as 02/04 (trained on all training ages); only the evaluation is restricted.
Usage: python 20_muntner_age45.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
DATA, RES = sys.argv[1:3]; os.makedirs(RES, exist_ok=True)
SEED = 2026; rng = np.random.default_rng(SEED)
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv")); va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int)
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
mdl = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))])
cast = {"educ": "float", "self_health": "float"}
Xtr, Xva = tr[FEATS].astype(cast), va[FEATS].astype(cast)
y_tr, y_va, w_tr, w_va = tr.albuminuria.values, va.albuminuria.values, tr.weight.values, va.weight.values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(mdl, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
pv = mdl.fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
print("check full-sample AUC (expect 0.76705):", roc_auc_score(y_va, pv, sample_weight=w_va), roc_auc_score(y_va, va.p_muntner, sample_weight=w_va))
def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def thr_share(p, w, s):
    o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]
res = {}
for lo in (45, 20):
    mt, mv = (tr.age >= lo).values, (va.age >= lo).values
    yv, wv, pl, pm, rv = y_va[mv], w_va[mv], pv[mv], va.p_muntner.values[mv], va.rule.values[mv]
    share = np.average(tr.rule[mt], weights=w_tr[mt])
    tl = thr_share(oof[mt], w_tr[mt], share); tm = thr_share(tr.p_muntner.values[mt], w_tr[mt], share)
    st = va.strata.values[mv]; ps = va.psu.values[mv]
    groups = {h: np.unique(ps[st == h]) for h in np.unique(st)}
    idx = {(h, p): np.where((st == h) & (ps == p))[0] for h, ids in groups.items() for p in ids}
    def rw():
        mult = np.zeros(len(yv))
        for h, ids in groups.items():
            n = len(ids)
            if n < 2: mult[st == h] = 1.0; continue
            dr = rng.choice(ids, n - 1, replace=True)
            for p in ids: mult[idx[(h, p)]] = np.sum(dr == p) * n / (n - 1)
        return wv * mult
    def stats(w):
        m = w > 0
        al, am = roc_auc_score(yv[m], pl[m], sample_weight=w[m]), roc_auc_score(yv[m], pm[m], sample_weight=w[m])
        sr, sl, sm = sens(yv, rv, w), sens(yv, (pl >= tl).astype(int), w), sens(yv, (pm >= tm).astype(int), w)
        return dict(auc_logistic=al, auc_muntner=am, auc_diff=al - am, sens_rule=sr, sens_logistic=sl, sens_muntner=sm,
                    gain_logistic=sl - sr, gain_muntner=sm - sr, gain_log_minus_munt=sl - sm,
                    pct_tested_rule=100 * np.sum(wv * rv) / wv.sum(), pct_tested_log=100 * np.sum(wv * (pl >= tl)) / wv.sum(),
                    pct_tested_munt=100 * np.sum(wv * (pm >= tm)) / wv.sum())
    pt = stats(wv); B = 1000; rec = pd.DataFrame([stats(rw()) for _ in range(B)])
    res[f"age_ge_{lo}"] = dict(n=int(mv.sum()), cases=int(yv.sum()), prev_w=float(100 * np.average(yv, weights=wv)),
        point=pt, ci95={c: np.percentile(rec[c], [2.5, 97.5]).round(3).tolist() for c in rec.columns}, B=B,
        strata=len(groups), train_share_rule=float(share))
json.dump(res, open(os.path.join(RES, "muntner_age45.json"), "w"), indent=2, default=float)
for k, v in res.items():
    print(k, v["n"], v["cases"], round(v["prev_w"], 2))
    for c in ("auc_logistic", "auc_muntner", "auc_diff", "sens_rule", "sens_logistic", "sens_muntner", "gain_logistic", "gain_muntner", "gain_log_minus_munt", "pct_tested_rule", "pct_tested_log", "pct_tested_munt"):
        print("  ", c, round(v["point"][c], 3), v["ci95"][c])
