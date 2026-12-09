"""Round 5 (16c): the frozen 2017-2020 model (models, thresholds and points cut-off rebuilt exactly as in 08b/11b/13)
checked over 20 years of NHANES (ten cycles it never saw), with mortality to 2019 and an equity breakdown.
Usage: python 16c_twenty_years.py <data_dir> <results_dir>"""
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

# ---------------------------------------------------------------------------------------------------------------
# Round 5 (16c): 20 years of NHANES. Frozen model (above, identical to 08b/11b) applied unchanged to ten survey
# cycles that it never saw: 1999-2000 ... 2015-2016 (nine cycles before training) and 2021-2023.
#  A. per-cycle and pooled gain vs the DM/HTN rule, and vs the DM/HTN/age>=65 rule (R2, threshold as in script 13)
#  B. mortality to 31 Dec 2019 in 1999-2016: share of albuminuria cases who later died that each strategy would test,
#     hazard ratios among adults outside each rule
#  C. equity: sensitivity by sex, age, race-ethnicity and income in the pooled cycles, rule vs model
# ---------------------------------------------------------------------------------------------------------------
from sklearn.metrics import roc_auc_score
def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
tr["R2"] = ((tr.rule == 1) | (tr.age >= 65)).astype(int)
T2 = thr_share(oof, w_tr, np.average(tr.R2, weights=w_tr))
E13 = json.load(open(os.path.join(RES, "expanded_rule_missing.json")))
if not os.environ.get("SYNTHETIC_TEST"):
    assert abs(T2 - E13["expanded_rules_point"]["R2_age65"]["threshold"]) < 1e-9, (T2, E13["expanded_rules_point"]["R2_age65"]["threshold"])
CYCLES = ["old_1999_2000", "old_2001_2002", "old_2003_2004", "old_2005_2006", "old_2007_2008", "old_2009_2010",
          "old_2011_2012", "old_2013_2014", "old_2015_2016", "valid_2021_2023"]
def load(c):
    d = prep(pd.read_csv(os.path.join(DATA, f"cohort_{c}.csv"))); d["cycle"] = c
    d["p_full"] = mdl.predict_proba(d[F].astype(cast))[:, 1]
    d["flag"] = (d.p_full >= T).astype(int); d["flag2"] = (d.p_full >= T2).astype(int)
    d["R2"] = ((d.rule == 1) | (d.age >= 65)).astype(int)
    if "albuminuria_unadj" not in d: d["albuminuria_unadj"] = d.albuminuria
    d["ustrata"] = d.cycle + "_" + d.strata.astype(int).astype(str)
    return d
D = {c: load(c) for c in CYCLES}
if not os.environ.get("SYNTHETIC_TEST"):
    v = D["valid_2021_2023"]; S5 = json.load(open(os.path.join(RES, "summary_validation.json")))
    print("check AUC 2021-23 (unweighted/weighted):", roc_auc_score(v.albuminuria, v.p_full), roc_auc_score(v.albuminuria, v.p_full, sample_weight=v.weight))

def make_draw(d):
    st, ps = d.ustrata.values, d.psu.values
    G = {h: np.unique(ps[st == h]) for h in np.unique(st)}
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
def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

def perf(d, ycol="albuminuria", B=0, auc=True):
    y = d[ycol].values.astype(int); w = d.weight.values
    R, M, R2, M2 = d.rule.values, d.flag.values, d.R2.values, d.flag2.values
    r = dict(n=len(d), cases=int(y.sum()), prev_w=100 * np.average(y, weights=w),
             rule_pct=share(R, w), rule_sens=sens(y, R, w), model_pct=share(M, w), model_sens=sens(y, M, w),
             r2_pct=share(R2, w), r2_sens=sens(y, R2, w), model2_pct=share(M2, w), model2_sens=sens(y, M2, w))
    if auc: r["auc_w"] = roc_auc_score(y, d.p_full, sample_weight=w)
    r["gain"] = r["model_sens"] - r["rule_sens"]; r["gain_r2"] = r["model2_sens"] - r["r2_sens"]
    if B:
        draw = make_draw(d); g, g2 = [], []
        for _ in range(B):
            wb = draw(); g.append(sens(y, M, wb) - sens(y, R, wb)); g2.append(sens(y, M2, wb) - sens(y, R2, wb))
        r["gain_ci"], r["gain_r2_ci"] = ci(g), ci(g2)
        r["gain_se"], r["gain_r2_se"] = float(np.std(g, ddof=1)), float(np.std(g2, ddof=1))
    return r
out = {"threshold_check": {"T": float(T), "T_R2": float(T2), "points_cut": int(pts_cut)}}

# ---------- A. per cycle + pooled ----------
B = int(os.environ.get("B16", "1000"))
out["per_cycle"] = {c: perf(D[c], B=B) for c in CYCLES}
def dl(est, se):  # DerSimonian-Laird random-effects pooling of per-cycle gains
    est, se = np.array(est), np.array(se); wi = 1 / se ** 2; fe = np.sum(wi * est) / wi.sum()
    Q = np.sum(wi * (est - fe) ** 2); k = len(est); tau2 = max(0.0, (Q - (k - 1)) / (wi.sum() - np.sum(wi ** 2) / wi.sum()))
    ws = 1 / (se ** 2 + tau2); re = np.sum(ws * est) / ws.sum(); sre = np.sqrt(1 / ws.sum())
    return dict(re=float(re), ci=[float(re - 1.96 * sre), float(re + 1.96 * sre)], tau2=float(tau2), Q=float(Q),
                I2=float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, k=k)
pc = out["per_cycle"]
out["meta_random_effects"] = {"gain_vs_rule": dl([pc[c]["gain"] for c in CYCLES], [pc[c]["gain_se"] for c in CYCLES]),
                              "gain_vs_R2": dl([pc[c]["gain_r2"] for c in CYCLES], [pc[c]["gain_r2_se"] for c in CYCLES]),
                              "n_cycles_gain_positive": int(sum(pc[c]["gain"] > 0 for c in CYCLES)),
                              "n_cycles_gain_r2_positive": int(sum(pc[c]["gain_r2"] > 0 for c in CYCLES)),
                              "n_cycles_gain_ci_above0": int(sum(pc[c]["gain_ci"][0] > 0 for c in CYCLES)),
                              "n_cycles_gain_r2_ci_above0": int(sum(pc[c]["gain_r2_ci"][0] > 0 for c in CYCLES))}
P10 = pd.concat([D[c] for c in CYCLES], ignore_index=True)
P9 = P10[P10.cycle != "valid_2021_2023"].reset_index(drop=True)
out["pooled_10_cycles"] = perf(P10, B=B)
out["pooled_1999_2016"] = perf(P9, B=B)
pre07 = P10.cycle.isin(CYCLES[:4])
out["sensitivity_unadjusted_creatinine_pooled_10"] = perf(P10.assign(albuminuria=P10.albuminuria_unadj), auc=True)

# ---------- B. mortality, 1999-2016 ----------
mort = pd.concat([pd.read_csv(os.path.join(DATA, "mortality_1999_2008.csv")), pd.read_csv(os.path.join(DATA, "mortality_2009_2016.csv"))])
assert mort.SEQN.is_unique
m = P9.merge(mort, on="SEQN", how="left"); n_all = len(m)
m = m[(m.ELIGSTAT == 1) & m.PERMTH_EXM.notna() & m.MORTSTAT.isin([0, 1])].reset_index(drop=True)
m["t"] = m.PERMTH_EXM.clip(lower=0.5); m["dead"] = m.MORTSTAT.astype(int)
m["cvr_death"] = ((m.dead == 1) & m.UCOD_LEADING.isin([1, 5, 9])).astype(int)  # heart, cerebrovascular, kidney
def rate(s): return 1000 * np.sum(s.weight * s.dead) / np.sum(s.weight * s.t / 12)
def cox(sub, cov):
    X = sub[cov].astype(float).values; f = PHReg(sub.t.values, X, status=sub.dead.values, strata=sub.cycle.values, ties="efron").fit()
    return {c: dict(hr=float(np.exp(f.params[i])), lo=float(np.exp(f.params[i] - 1.96 * f.bse[i])), hi=float(np.exp(f.params[i] + 1.96 * f.bse[i])))
            for i, c in enumerate(cov)}
mo = {"n_linked": len(m), "n_cohort": n_all, "deaths": int(m.dead.sum()), "cvr_deaths": int(m.cvr_death.sum()),
      "median_fu_years": float(m.t.median() / 12)}
# fatal albuminuria: albuminuria at baseline AND died during follow-up -> which strategy would have tested them?
for lab, ycol in [("albuminuria_then_died", None), ("albuminuria_then_cvr_death", "cvr_death")]:
    yy = (m.albuminuria == 1) & ((m.dead == 1) if ycol is None else (m[ycol] == 1))
    mm = m.assign(fatal=yy.astype(int)); r = perf(mm, "fatal", B=B, auc=False)
    mo[lab] = r
grp = {"rule_neg_model_flag": (m.rule == 0) & (m.flag == 1), "rule_neg_model_noflag": (m.rule == 0) & (m.flag == 0),
       "rule_neg_albuminuria": (m.rule == 0) & (m.albuminuria == 1), "rule_neg_no_albuminuria": (m.rule == 0) & (m.albuminuria == 0),
       "r2_neg_model2_flag": (m.R2 == 0) & (m.flag2 == 1), "r2_neg_model2_noflag": (m.R2 == 0) & (m.flag2 == 0),
       "missed_cases_found_by_model": (m.rule == 0) & (m.albuminuria == 1) & (m.flag == 1),
       "missed_cases_not_found_by_model": (m.rule == 0) & (m.albuminuria == 1) & (m.flag == 0)}
mo["groups"] = {k: dict(n=int(v.sum()), deaths=int(m.dead[v].sum()), rate_per_1000py=rate(m[v])) for k, v in grp.items()}
rn, r2n = m[m.rule == 0], m[m.R2 == 0]
mo["hr_model_flag_rule_negative_age_sex"] = cox(rn, ["flag", "age", "male"])["flag"]
mo["hr_albuminuria_rule_negative_age_sex"] = cox(rn, ["albuminuria", "age", "male"])["albuminuria"]
mo["hr_model2_flag_R2_negative_age_sex"] = cox(r2n, ["flag2", "age", "male"])["flag2"]
mo["hr_albuminuria_R2_negative_age_sex"] = cox(r2n, ["albuminuria", "age", "male"])["albuminuria"]
mo["hr_albuminuria_all_age_sex_rule"] = cox(m, ["albuminuria", "age", "male", "rule"])["albuminuria"]
out["mortality_1999_2016"] = mo

# ---------- C. equity (pooled 10 cycles) ----------
P10["age_grp"] = np.where(P10.age >= 65, "65+", "<65"); P10["sex"] = np.where(P10.male == 1, "men", "women")
P10["income"] = np.where(P10.pir < 1.3, "PIR<1.3", np.where(P10.pir.notna(), "PIR>=1.3", "missing"))
eq = {}
for var in ["sex", "age_grp", "eth", "income"]:
    for lev in sorted(P10[var].dropna().unique()):
        s = P10[P10[var] == lev].reset_index(drop=True)
        if s.albuminuria.sum() < 50: continue
        eq[f"{var}={lev}"] = perf(s, B=B, auc=True)
out["equity_pooled_10"] = eq
def gap(keys, k): v = [eq[x][k] for x in keys if x in eq]; return float(max(v) - min(v))
ek = [k for k in eq if k.startswith("eth=") and k != "eth=other"]
out["equity_gaps"] = {"eth_rule_sens_gap": gap(ek, "rule_sens"), "eth_model_sens_gap": gap(ek, "model_sens"),
                      "eth_rule_pct_gap": gap(ek, "rule_pct"), "eth_model_pct_gap": gap(ek, "model_pct"),
                      "income_rule_sens_gap": gap(["income=PIR<1.3", "income=PIR>=1.3"], "rule_sens"),
                      "income_model_sens_gap": gap(["income=PIR<1.3", "income=PIR>=1.3"], "model_sens"),
                      "sex_rule_sens_gap": gap(["sex=men", "sex=women"], "rule_sens"), "sex_model_sens_gap": gap(["sex=men", "sex=women"], "model_sens")}
json.dump(out, open(os.path.join(RES, "twenty_years.json"), "w"), indent=2, default=float)
print(json.dumps({k: out[k] for k in ["threshold_check", "meta_random_effects", "pooled_10_cycles", "pooled_1999_2016"]}, indent=2, default=float))
print(json.dumps({c: {k: round(v, 2) if isinstance(v, float) else v for k, v in pc[c].items() if k in ["n", "cases", "prev_w", "auc_w", "rule_pct", "model_pct", "gain", "gain_ci", "gain_r2", "gain_r2_ci"]} for c in CYCLES}, indent=1, default=float))
print(json.dumps(out["mortality_1999_2016"], indent=1, default=float)[:6000])
print(json.dumps(out["equity_gaps"], indent=1))
