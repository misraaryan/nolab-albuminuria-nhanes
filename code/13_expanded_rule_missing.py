"""Step 13 (reviewer round, 8 Dec 2026):
(a) Stronger comparator rules, each compared with the frozen logistic model at an equal share tested
    (threshold chosen on out-of-fold TRAINING predictions to match the rule's TRAINING share, as in 02/04):
      R1 = DM or HTN or CVD (CHF/CHD/MI) or stroke
      R2 = DM or HTN or age >= 65
      R3 = DM or HTN or CVD or stroke or age >= 65   (KDIGO-style at-risk list without family history)
(b) Missing-UACR check in 2021-2023: adults >=20, not pregnant, with vs without UACR (interview weights),
    and an inverse-probability-weighted (IPW) re-estimate of the main gain.
Rao-Wu design bootstrap, B=1000, as in 04.
Usage: python 13_expanded_rule_missing.py <data_dir> <raw_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

DATA, RAW, RES = sys.argv[1:4]; os.makedirs(RES, exist_ok=True)
SEED = 2026; rng = np.random.default_rng(SEED)
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))
va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    cvd0 = d.cvd.fillna(0); st0 = d.stroke.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int)
    d["R1_cvd"] = ((d.rule == 1) | (cvd0 == 1) | (st0 == 1)).astype(int)
    d["R2_age65"] = ((d.rule == 1) | (d.age >= 65)).astype(int)
    d["R3_cvd_age65"] = ((d.R1_cvd == 1) | (d.age >= 65)).astype(int)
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
p_tr = cross_val_predict(mdl, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
p_va = mdl.fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
out = {"check_auc_weighted_matches_02": roc_auc_score(y_va, p_va, sample_weight=w_va)}

def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
def ppv(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * t)
def thr_share(p, w, s):
    o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]

RULES = ["rule", "R1_cvd", "R2_age65", "R3_cvd_age65"]
thr = {r: thr_share(p_tr, w_tr, np.average(tr[r], weights=w_tr)) for r in RULES}
pt = {}
for r in RULES:
    rv = va[r].values; mv = (p_va >= thr[r]).astype(int)
    pt[r] = dict(train_share_rule=100 * np.average(tr[r], weights=w_tr), threshold=float(thr[r]),
                 rule_pct_tested=share(rv, w_va), rule_sens=sens(y_va, rv, w_va), rule_tests_per_case=100 / ppv(y_va, rv, w_va),
                 model_pct_tested=share(mv, w_va), model_sens=sens(y_va, mv, w_va), model_tests_per_case=100 / ppv(y_va, mv, w_va))
    pt[r]["gain"] = pt[r]["model_sens"] - pt[r]["rule_sens"]
out["expanded_rules_point"] = pt

# ---- missing-UACR check (2021-2023) ----
def rd(n):
    d = pd.read_sas(os.path.join(RAW, f"{n}_L.xpt"), format="xport"); d.columns = [c.upper() for c in d.columns]; return d
demo = rd("DEMO")[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "RIDEXPRG", "INDFMPIR", "WTINT2YR", "WTMEC2YR"]]
a = demo.merge(rd("ALB_CR")[["SEQN", "URDACT"]], on="SEQN", how="left") \
        .merge(rd("DIQ")[["SEQN", "DIQ010"]], on="SEQN", how="left").merge(rd("BPQ")[["SEQN", "BPQ020"]], on="SEQN", how="left") \
        .merge(rd("MCQ")[["SEQN", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]], on="SEQN", how="left") \
        .merge(rd("HUQ")[["SEQN", "HUQ010"]], on="SEQN", how="left")
a = a[(a.RIDAGEYR >= 20) & (a.RIDEXPRG != 1)].copy()
a["has_uacr"] = a.SEQN.isin(va.SEQN).astype(int)
assert a.has_uacr.sum() == len(va), (a.has_uacr.sum(), len(va))
a["examined"] = (a.WTMEC2YR > 1e-6).astype(int)
a["dm"] = (a.DIQ010 == 1).astype(int); a["htn"] = (a.BPQ020 == 1).astype(int)
a["cvd"] = ((a.MCQ160B == 1) | (a.MCQ160C == 1) | (a.MCQ160E == 1) | (a.MCQ160F == 1)).astype(int)
a["rule"] = ((a.dm == 1) | (a.htn == 1)).astype(int)
a["fairpoor"] = a.HUQ010.isin([4, 5]).astype(int)
a["age65"] = (a.RIDAGEYR >= 65).astype(int); a["male"] = (a.RIAGENDR == 1).astype(int)
a["pir_lt13"] = (a.INDFMPIR < 1.3).astype(float).where(a.INDFMPIR.notna())
w = a.WTINT2YR.values
def grp(m):
    g = a[m]; wg = g.WTINT2YR
    return dict(n=int(m.sum()), mean_age=float(np.average(g.RIDAGEYR, weights=wg)),
                **{f"pct_{v}": float(100 * np.average(g[v], weights=wg)) for v in ["male", "dm", "htn", "cvd", "rule", "fairpoor", "age65"]},
                pct_pir_lt13=float(100 * np.average(g.pir_lt13.dropna(), weights=g.WTINT2YR[g.pir_lt13.notna()])))
miss = dict(n_adults=len(a), n_with_uacr=int(a.has_uacr.sum()), n_without=int((a.has_uacr == 0).sum()),
            n_without_not_examined=int(((a.has_uacr == 0) & (a.examined == 0)).sum()),
            n_without_examined=int(((a.has_uacr == 0) & (a.examined == 1)).sum()),
            with_uacr=grp(a.has_uacr == 1), without_uacr=grp(a.has_uacr == 0))
# IPW: P(has UACR | interview covariates), fitted with interview weights; analysed weights multiplied by 1/p
Z = pd.get_dummies(a[["RIDAGEYR", "male", "dm", "htn", "cvd", "fairpoor"]].assign(
        age2=(a.RIDAGEYR - 50) ** 2 / 100, eth=a.RIDRETH3.astype(int).astype(str),
        pir=a.INDFMPIR.fillna(a.INDFMPIR.median()), pir_na=a.INDFMPIR.isna().astype(int)), columns=["eth"], drop_first=True).astype(float)
ipm = LogisticRegression(max_iter=5000, C=1e6).fit((Z - Z.mean()) / Z.std(), a.has_uacr, sample_weight=w / w.mean())
pa = ipm.predict_proba((Z - Z.mean()) / Z.std())[:, 1]
pmap = dict(zip(a.SEQN, pa))
ipw = np.array([1 / pmap[s] for s in va.SEQN])
miss["ipw_model_auc"] = float(roc_auc_score(a.has_uacr, pa, sample_weight=w))
miss["ipw_range"] = [float(ipw.min()), float(ipw.max())]
w_ipw = w_va * ipw
t0 = (p_va >= thr["rule"]).astype(int)
miss["ipw_point"] = dict(prev=100 * np.average(y_va, weights=w_ipw), auc=roc_auc_score(y_va, p_va, sample_weight=w_ipw),
                         rule_pct_tested=share(va.rule.values, w_ipw), rule_sens=sens(y_va, va.rule.values, w_ipw),
                         model_pct_tested=share(t0, w_ipw), model_sens=sens(y_va, t0, w_ipw))
miss["ipw_point"]["gain"] = miss["ipw_point"]["model_sens"] - miss["ipw_point"]["rule_sens"]
out["missing_uacr"] = miss

# ---- Rao-Wu design bootstrap ----
strata, psu = va.strata.values, va.psu.values
groups = {h: np.unique(psu[strata == h]) for h in np.unique(strata)}
idx_by = {(h, p): np.where((strata == h) & (psu == p))[0] for h, ids in groups.items() for p in ids}
def rw_mult():
    mult = np.zeros(len(va))
    for h, ids in groups.items():
        n = len(ids); draw = rng.choice(ids, n - 1, replace=True)
        for p in ids: mult[idx_by[(h, p)]] = np.sum(draw == p) * n / (n - 1)
    return mult
B = 1000; rec = []
for _ in range(B):
    m = rw_mult(); wb = w_va * m; wi = w_ipw * m; r = {}
    for k in RULES:
        r[f"gain_{k}"] = sens(y_va, (p_va >= thr[k]).astype(int), wb) - sens(y_va, va[k].values, wb)
    r["gain_rule_ipw"] = sens(y_va, t0, wi) - sens(y_va, va.rule.values, wi)
    rec.append(r)
rec = pd.DataFrame(rec)
out["design_bootstrap_95ci"] = {c: np.percentile(rec[c], [2.5, 97.5]).round(4).tolist() for c in rec.columns}
out["design_bootstrap_B"] = B
json.dump(out, open(os.path.join(RES, "expanded_rule_missing.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
