"""Extra check: the frozen albuminuria model (models, thresholds and points cut-off rebuilt exactly as in 08b) against a
broader CKD endpoint like Kaysi 2026: eGFR < 60 (CKD-EPI 2021, race-free) OR UACR >= 30, in NHANES 2021-2023.
Usage: python 12_ckd_endpoint.py <data_dir> <results_dir> <raw_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg
DATA, RES = sys.argv[1:3]; SEED = 2026; rng = np.random.default_rng(SEED)

def prep(d):  # identical to 08b
    d = d.copy(); d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int); sh = d.self_health
    m = (-5.1062 + 0.0318 * d.age + 0.000994 * (d.age - 65) ** 2 + 0.3476 * (d.eth == "nh_black") + 0.2515 * d.male
         + 0.4383 * d.current_smoker.fillna(0) + 0.2615 * (sh == 3) + 0.5043 * (sh == 4) + 0.4545 * (sh == 5)
         + 0.8515 * d.sr_dm0 + 0.4755 * d.sr_htn0 + 0.3536 * d.stroke.fillna(0))
    d["p_muntner"] = 1 / (1 + np.exp(-m))
    d["age_band"] = pd.cut(d.age, [0, 39, 49, 59, 69, 200], labels=False)
    d["sbp_band"] = pd.cut(d.sbp, [0, 119.99, 139.99, 159.99, 400], labels=False).fillna(0)
    d["obese"] = (d.bmi >= 30).astype(int); d["low_income"] = (d.pir < 1.3).astype(int)
    d["health_good"] = (sh == 3).astype(int); d["health_fp"] = sh.isin([4, 5]).astype(int)
    return d
tr = prep(pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))); y_tr, w_tr = tr.albuminuria.values, tr.weight.values
cast = {"educ": "float", "self_health": "float"}
def make(num, binv, cat):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
        ("bin", SimpleImputer(strategy="most_frequent"), binv),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))]), num + binv + cat
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]; CAT = ["eth", "educ", "self_health"]
mdl, F = make(["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"], BIN, CAT)
oof = cross_val_predict(mdl, tr[F].astype(cast), y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
mdl.fit(tr[F].astype(cast), y_tr)
share_rule = np.average(tr.rule, weights=w_tr)
def thr_share(p, w, s): o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]
T = thr_share(oof, w_tr, share_rule)
PTS_VARS = ["age_band", "sbp_band", "obese", "sr_dm0", "sr_htn0", "cvd", "current_smoker", "health_good", "health_fp", "low_income"]
def pts_design(d):
    X = pd.get_dummies(d.age_band.astype(int), prefix="age").drop(columns="age_0")
    X = X.join(pd.get_dummies(d.sbp_band.astype(int), prefix="sbp").drop(columns="sbp_0"))
    for c in PTS_VARS[2:]: X[c] = d[c].fillna(0).values
    return X.astype(float)
Xp = pts_design(tr); pl = LogisticRegression(C=1e6, max_iter=5000).fit(Xp, y_tr)
points = {c: int(round(b * 4)) for c, b in zip(Xp.columns, pl.coef_[0])}
def score(d): return pts_design(d).reindex(columns=Xp.columns, fill_value=0).values @ np.array([points[c] for c in Xp.columns])
cands = sorted(set(score(tr))); pts_cut = min(cands, key=lambda c: abs(np.average(score(tr) >= c, weights=w_tr) - share_rule))
# sanity: must reproduce 08b
S = json.load(open(os.path.join(RES, "strengthen.json")))
if not os.environ.get("SYNTHETIC_TEST"):
    assert abs(T - S["thresholds"]["full"]) < 1e-9 and pts_cut == S["points_cutoff_same_share"], (T, S["thresholds"]["full"], pts_cut)

def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
def ppv(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * t)
def rw_draw(d):
    st, ps = d.strata.values, d.psu.values; G = {h: np.unique(ps[st == h]) for h in np.unique(st)}
    idx = {(h, p): np.where((st == h) & (ps == p))[0] for h, ids in G.items() for p in ids}
    def draw():
        mult = np.ones(len(d))
        for h, ids in G.items():
            n = len(ids)
            if n < 2: continue
            dr = rng.choice(ids, n - 1, replace=True)
            for p in ids: mult[idx[(h, p)]] = np.sum(dr == p) * n / (n - 1)
        return d.weight.values * mult
    return draw
def predict(d):
    d = d.copy(); d["p_full"] = mdl.predict_proba(d[F].astype(cast))[:, 1]; d["flag"] = (d.p_full >= T).astype(int)
    d["points"] = score(d); d["flag_pts"] = (d.points >= pts_cut).astype(int); return d
out = {"threshold_check": {"T": T, "points_cut": int(pts_cut)}}


# ---------- CKD composite endpoint (as in Kaysi 2026): eGFR < 60 (CKD-EPI 2021, race-free) OR UACR >= 30 ----------
import sys as _s
RAW = _s.argv[3]
def egfr(scr, age, male):
    k = np.where(male == 1, 0.9, 0.7); a = np.where(male == 1, -0.302, -0.241); r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(male == 1, 1.0, 1.012)
def read(path):
    df = pd.read_sas(path, format="xport"); df.columns = [c.upper() for c in df.columns]; return df[["SEQN", "LBXSCR"]]
res = {}
for lab, f in [("valid_2021_2023", "BIOPRO_L.xpt")]:
    d = prep(pd.read_csv(os.path.join(DATA, f"cohort_{lab}.csv"))).merge(read(os.path.join(RAW, f)), on="SEQN", how="left")
    d = predict(d); d["egfr"] = egfr(d.LBXSCR.values, d.age.values, d.male.values)
    d = d[d.egfr.notna()].reset_index(drop=True)
    d["low_egfr"] = (d.egfr < 60).astype(int); d["ckd"] = ((d.low_egfr == 1) | (d.albuminuria == 1)).astype(int)
    w = d.weight.values; R, Fm, Fp = d.rule.values, d.flag.values, d.flag_pts.values
    r = {"n_with_creatinine": len(d), "pct_low_egfr_w": 100 * np.average(d.low_egfr, weights=w)}
    for yc in ["ckd", "low_egfr"]:
        y = d[yc].values
        r[yc] = {"prev_w": 100 * np.average(y, weights=w), "cases": int(y.sum()),
                 "auc_w": {"full": roc_auc_score(y, d.p_full, sample_weight=w), "muntner": roc_auc_score(y, d.p_muntner, sample_weight=w),
                           "points": roc_auc_score(y, d.points, sample_weight=w)},
                 "rule": dict(pct_tested=share(R, w), sens=sens(y, R, w)), "model": dict(pct_tested=share(Fm, w), sens=sens(y, Fm, w)),
                 "points": dict(pct_tested=share(Fp, w), sens=sens(y, Fp, w))}
        r[yc]["gain_model"] = r[yc]["model"]["sens"] - r[yc]["rule"]["sens"]
        draw = rw_draw(d); g = []
        for _ in range(500): wb = draw(); g.append(sens(y, Fm, wb) - sens(y, R, wb))
        r[yc]["ci95_gain_model"] = np.percentile(g, [2.5, 97.5]).tolist()
    res[lab] = r
out["ckd_endpoint"] = res
json.dump(out, open(os.path.join(RES, "ckd_endpoint.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
