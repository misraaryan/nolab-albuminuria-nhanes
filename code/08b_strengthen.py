"""Strengthening analyses (all thresholds/models fixed on 2017-2020 training data):
 1. extra out-of-period validation on NHANES 2011-12, 2013-14, 2015-16 (different BP device)
 2. questionnaire-only model (no BMI, waist, BP)
 3. stricter comparator: rule that also counts lab HbA1c >= 6.5% (2021-23)
 4. integer points score
 5. US population projection of extra cases found at equal testing (2021-23)
 6. design-based CIs for subgroup sensitivity gains (2021-23)
Usage: python -I 08b_strengthen.py <data_dir> <results_dir>"""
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
LABELS = ["train_2017_2020", "valid_2021_2023", "old_2011_2012", "old_2013_2014", "old_2015_2016"]
D = {}
for lab in LABELS:
    p = os.path.join(DATA, f"cohort_{lab}.csv")
    if not os.path.exists(p): print("skip (no file):", lab); continue
    d = pd.read_csv(p); g = os.path.join(DATA, f"ghb_{lab}.csv")
    d = d.merge(pd.read_csv(g), on="SEQN", how="left") if os.path.exists(g) else d.assign(LBXGH=np.nan)
    d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int)
    d["rule_lab"] = ((d.rule == 1) | (d.LBXGH >= 6.5)).astype(int)
    sh = d.self_health
    m = (-5.1062 + 0.0318 * d.age + 0.000994 * (d.age - 65) ** 2 + 0.3476 * (d.eth == "nh_black") + 0.2515 * d.male
         + 0.4383 * d.current_smoker.fillna(0) + 0.2615 * (sh == 3) + 0.5043 * (sh == 4) + 0.4545 * (sh == 5)
         + 0.8515 * d.sr_dm0 + 0.4755 * d.sr_htn0 + 0.3536 * d.stroke.fillna(0))
    d["p_muntner"] = 1 / (1 + np.exp(-m))
    # points-score categories
    d["age_band"] = pd.cut(d.age, [0, 39, 49, 59, 69, 200], labels=False)
    d["sbp_band"] = pd.cut(d.sbp, [0, 119.99, 139.99, 159.99, 400], labels=False).fillna(0)
    d["obese"] = (d.bmi >= 30).astype(int); d["low_income"] = (d.pir < 1.3).astype(int)
    d["health_good"] = (sh == 3).astype(int); d["health_fp"] = sh.isin([4, 5]).astype(int)
    D[lab] = d
tr = D["train_2017_2020"]; y_tr, w_tr = tr.albuminuria.values, tr.weight.values
cast = {"educ": "float", "self_health": "float"}
def make(num, binv, cat):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
        ("bin", SimpleImputer(strategy="most_frequent"), binv),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))]), num + binv + cat
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]; CAT = ["eth", "educ", "self_health"]
M = {"full": make(["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"], BIN, CAT),
     "questionnaire": make(["age", "age2", "pir"], BIN, CAT)}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof, fitted = {}, {}
for k, (mdl, F) in M.items():
    oof[k] = cross_val_predict(mdl, tr[F].astype(cast), y_tr, cv=cv, method="predict_proba")[:, 1]
    fitted[k] = mdl.fit(tr[F].astype(cast), y_tr)
# points score
PTS_VARS = ["age_band", "sbp_band", "obese", "sr_dm0", "sr_htn0", "cvd", "current_smoker", "health_good", "health_fp", "low_income"]
def pts_design(d):
    X = pd.get_dummies(d.age_band.astype(int), prefix="age").drop(columns="age_0")
    X = X.join(pd.get_dummies(d.sbp_band.astype(int), prefix="sbp").drop(columns="sbp_0"))
    for c in PTS_VARS[2:]: X[c] = d[c].fillna(0).values
    return X.astype(float)
Xp = pts_design(tr); pl = LogisticRegression(C=1e6, max_iter=5000).fit(Xp, y_tr)
points = {c: int(round(b * 4)) for c, b in zip(Xp.columns, pl.coef_[0])}  # 1 point = 0.25 log-odds
def score(d):
    X = pts_design(d).reindex(columns=Xp.columns, fill_value=0); return X.values @ np.array([points[c] for c in Xp.columns])
for lab, d in D.items(): d["points"] = score(d)
share_rule = np.average(tr.rule, weights=w_tr); share_rule_lab = np.average(tr.rule_lab, weights=w_tr)
def thr_share(p, w, s): o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]
cands = sorted(set(tr.points)); pts_cut = min(cands, key=lambda c: abs(np.average(tr.points >= c, weights=w_tr) - share_rule))
T = {"full": thr_share(oof["full"], w_tr, share_rule), "questionnaire": thr_share(oof["questionnaire"], w_tr, share_rule),
     "full_vs_rule_lab": thr_share(oof["full"], w_tr, share_rule_lab)}
out = {"points_table": points, "points_cutoff_same_share": int(pts_cut),
       "points_train_auc_w": roc_auc_score(y_tr, tr.points, sample_weight=w_tr), "thresholds": T,
       "share_rule_train": share_rule, "share_rule_lab_train": share_rule_lab, "test_sets": {}}
def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
def ppv(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * t)
def rw_factory(d):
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
    return draw, {"strata": len(G), "psu_per_stratum": sorted({len(v) for v in G.values()})}
def cal_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return float(LogisticRegression(C=1e9, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0][0])
SUB = {"age_20_44": lambda d: d.age < 45, "age_45_64": lambda d: (d.age >= 45) & (d.age < 65), "age_65plus": lambda d: d.age >= 65,
       "male": lambda d: d.male == 1, "female": lambda d: d.male == 0, "nh_white": lambda d: d.eth == "nh_white",
       "nh_black": lambda d: d.eth == "nh_black", "hispanic": lambda d: d.eth.isin(["mexican", "other_hisp"]), "nh_asian": lambda d: d.eth == "nh_asian"}
for lab in [l for l in LABELS[1:] if l in D]:
    d = D[lab]; y, w = d.albuminuria.values, d.weight.values
    P = {k: fitted[k].predict_proba(d[M[k][1]].astype(cast))[:, 1] for k in M}
    P["muntner"] = d.p_muntner.values; P["points"] = d.points.values.astype(float)
    Tm = {"full": (P["full"] >= T["full"]).astype(int), "questionnaire": (P["questionnaire"] >= T["questionnaire"]).astype(int),
          "points": (P["points"] >= pts_cut).astype(int), "full_vs_rule_lab": (P["full"] >= T["full_vs_rule_lab"]).astype(int)}
    R = d.rule.values; RL = d.rule_lab.values; has_ghb = d.LBXGH.notna().mean()
    res = {"n": len(d), "cases": int(y.sum()), "prev_w": 100 * np.average(y, weights=w), "ghb_available_pct": 100 * has_ghb,
           "auc_w": {k: roc_auc_score(y, P[k], sample_weight=w) for k in P},
           "mean_pred_vs_obs": {k: [100 * float(np.average(P[k], weights=w)), 100 * float(np.average(y, weights=w))] for k in ["full", "questionnaire", "muntner"]},
           "cal_slope": {k: cal_slope(y, P[k]) for k in ["full", "questionnaire", "muntner"]},
           "rule": dict(pct_tested=share(R, w), sens=sens(y, R, w), ppv=ppv(y, R, w)),
           "strategies_same_share_as_rule": {k: dict(pct_tested=share(Tm[k], w), sens=sens(y, Tm[k], w), ppv=ppv(y, Tm[k], w)) for k in ["full", "questionnaire", "points"]}}
    if lab == "valid_2021_2023":
        res["rule_lab"] = dict(pct_tested=share(RL, w), sens=sens(y, RL, w), ppv=ppv(y, RL, w))
        res["full_same_share_as_rule_lab"] = dict(pct_tested=share(Tm["full_vs_rule_lab"], w), sens=sens(y, Tm["full_vs_rule_lab"], w), ppv=ppv(y, Tm["full_vs_rule_lab"], w))
        tot = w.sum(); res["us_projection_millions"] = dict(adults_represented=tot / 1e6, adults_with_albuminuria=np.sum(w * y) / 1e6,
            tests_rule=np.sum(w * R) / 1e6, cases_found_rule=np.sum(w * R * y) / 1e6, tests_model=np.sum(w * Tm["full"]) / 1e6,
            cases_found_model=np.sum(w * Tm["full"] * y) / 1e6, extra_cases_found=(np.sum(w * Tm["full"] * y) - np.sum(w * R * y)) / 1e6)
        res["subgroups"] = {}
        for s, f in SUB.items():
            m_ = f(d).values
            res["subgroups"][s] = dict(n=int(m_.sum()), cases=int(y[m_].sum()), sens_rule=sens(y[m_], R[m_], w[m_]), sens_model=sens(y[m_], Tm["full"][m_], w[m_]),
                                       tested_rule=share(R[m_], w[m_]), tested_model=share(Tm["full"][m_], w[m_]))
    draw, des = rw_factory(d); res["design"] = des
    B = 1000 if lab == "valid_2021_2023" else 500; rec = []
    for _ in range(B):
        wb = draw(); r = {f"auc_{k}": roc_auc_score(y[wb > 0], P[k][wb > 0], sample_weight=wb[wb > 0]) for k in ["full", "questionnaire", "muntner", "points"]}
        sr = sens(y, R, wb)
        for k in ["full", "questionnaire", "points"]: r[f"gain_{k}"] = sens(y, Tm[k], wb) - sr
        r["auc_full_minus_q"] = r["auc_full"] - r["auc_questionnaire"]
        if lab == "valid_2021_2023":
            r["gain_full_vs_rule_lab"] = sens(y, Tm["full_vs_rule_lab"], wb) - sens(y, RL, wb)
            r["extra_cases_millions"] = (np.sum(wb * Tm["full"] * y) - np.sum(wb * R * y)) / 1e6
            for s, f in SUB.items():
                m_ = f(d).values; r[f"sub_gain_{s}"] = sens(y[m_], Tm["full"][m_], wb[m_]) - sens(y[m_], R[m_], wb[m_])
        rec.append(r)
    rec = pd.DataFrame(rec); res["ci95"] = {c: np.percentile(rec[c].dropna(), [2.5, 97.5]).round(4).tolist() for c in rec.columns}; res["B"] = B
    out["test_sets"][lab] = res
json.dump(out, open(os.path.join(RES, "strengthen.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
