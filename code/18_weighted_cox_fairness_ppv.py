"""Step 18 (second review round, 9 Dec 2026). Same frozen 2017-2020 logistic model and equal-share thresholds as 16c/17.
 A. Survey-weighted Cox models for the mortality hazard ratios (1999-2016 cycles linked to deaths to 2019): weighted partial
    likelihood (Breslow ties), stratified by cycle, adjusted for age and sex; 95% CI from the Rao-Wu design bootstrap
    (PSUs resampled within the strata of each cycle). The unweighted estimates from 16c/17 are recomputed for comparison.
 B. Fairness check: the full model refitted without race-ethnicity and income (poverty-income ratio), same settings and
    equal-share threshold on development out-of-fold predictions; 2021-2023 AUC and gain over the rule with design CI.
 C. Overall PPV of the 'keep the rule and add model-selected adults' strategies (Table 3, bottom rows), so that the PPV
    column has one definition (tests per case = 100 / PPV).
Usage: python 18_weighted_cox_fairness_ppv.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

DATA, RES = sys.argv[1:3]; SEED = 2026; rng = np.random.default_rng(SEED)
B = int(os.environ.get("B18", "1000"))

def prep(d):
    d = d.copy(); d["age2"] = (d.age - 50) ** 2 / 100
    d["sr_htn0"] = d.sr_htn.fillna(0); d["sr_dm0"] = d.sr_dm.fillna(0)
    d["rule"] = ((d.sr_dm0 == 1) | (d.sr_htn0 == 1)).astype(int)
    d["R2"] = ((d.rule == 1) | (d.age >= 65)).astype(int)
    return d
NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]
cast = {"educ": "float", "self_health": "float"}
def make(num, cat):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))]), num + BIN + cat
def thr_share(p, w, s): o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]
def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
def ci(a): a = np.asarray(a, float); a = a[~np.isnan(a)]; return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

tr = prep(pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))); y_tr, w_tr = tr.albuminuria.values, tr.weight.values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
def fit_model(num, cat):
    mdl, F = make(num, cat); X = tr[F].astype(cast)
    oof = cross_val_predict(mdl, X, y_tr, cv=cv, method="predict_proba")[:, 1]; mdl.fit(X, y_tr); return mdl, F, oof
mdl, F, oof = fit_model(NUM, CAT)
s_rule, s_r2 = np.average(tr.rule, weights=w_tr), np.average(tr.R2, weights=w_tr)
T, T2 = thr_share(oof, w_tr, s_rule), thr_share(oof, w_tr, s_r2)
S = json.load(open(os.path.join(RES, "strengthen.json"))); E13 = json.load(open(os.path.join(RES, "expanded_rule_missing.json")))
assert abs(T - S["thresholds"]["full"]) < 1e-9 and abs(T2 - E13["expanded_rules_point"]["R2_age65"]["threshold"]) < 1e-9

CYCLES = ["old_1999_2000", "old_2001_2002", "old_2003_2004", "old_2005_2006", "old_2007_2008", "old_2009_2010",
          "old_2011_2012", "old_2013_2014", "old_2015_2016", "valid_2021_2023"]
def load(c):
    d = prep(pd.read_csv(os.path.join(DATA, f"cohort_{c}.csv"))); d["cycle"] = c
    d["p"] = mdl.predict_proba(d[F].astype(cast))[:, 1]; d["flag"] = (d.p >= T).astype(int); d["flag2"] = (d.p >= T2).astype(int)
    d["ustrata"] = d.cycle + "_" + d.strata.astype(int).astype(str)
    return d
D = {c: load(c) for c in CYCLES}; va = D["valid_2021_2023"]; y_va, w_va = va.albuminuria.values, va.weight.values

def make_draw(d):  # Rao-Wu: resample n_h-1 PSUs within each stratum, rescale by n_h/(n_h-1)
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
        return mult
    return draw
out = {"B": B}

# =============== A. survey-weighted Cox ===============
class Cox:
    """Weighted stratified Cox partial likelihood, Breslow ties, Newton-Raphson."""
    def __init__(self, t, d, X, strata):
        self.parts = []; X = X - X.mean(0)  # centring changes no coefficient, only numerical stability
        for s in np.unique(strata):
            m = strata == s; o = np.argsort(-t[m], kind="stable")
            tt, dd, XX = t[m][o], d[m][o], X[m][o]
            last = np.searchsorted(-tt, -tt, side="right") - 1  # last index sharing each time (risk set = rows 0..last)
            self.parts.append((m, o, dd, XX, last))
    def fit(self, w, b0=None, it=30):
        k = self.parts[0][3].shape[1]; b = np.zeros(k) if b0 is None else b0.copy()
        for _ in range(it):
            g = np.zeros(k); H = np.zeros((k, k))
            for m, o, dd, XX, last in self.parts:
                ww = w[m][o]; r = ww * np.exp(XX @ b)
                S0 = np.cumsum(r)[last]; S1 = np.cumsum(r[:, None] * XX, 0)[last]
                S2 = np.cumsum(r[:, None, None] * XX[:, :, None] * XX[:, None, :], 0)[last]
                e = (ww * dd) > 0; we = (ww * dd)[e]; m1 = S1[e] / S0[e][:, None]
                g += (we[:, None] * (XX[e] - m1)).sum(0)
                H -= (we[:, None, None] * (S2[e] / S0[e][:, None, None] - m1[:, :, None] * m1[:, None, :])).sum(0)
            step = np.linalg.solve(H, g); mx = np.max(np.abs(step))
            if mx > 1: step = step / mx  # damped Newton
            b = b - step
            if np.max(np.abs(step)) < 1e-9: break
        return b, H
P9 = pd.concat([D[c] for c in CYCLES[:-1]], ignore_index=True)
mort = pd.concat([pd.read_csv(os.path.join(DATA, "mortality_1999_2008.csv")), pd.read_csv(os.path.join(DATA, "mortality_2009_2016.csv"))])
m = P9.merge(mort, on="SEQN", how="left")
m = m[(m.ELIGSTAT == 1) & m.PERMTH_EXM.notna() & m.MORTSTAT.isin([0, 1])].reset_index(drop=True)
m["t"] = m.PERMTH_EXM.clip(lower=0.5); m["dead"] = m.MORTSTAT.astype(int)
R, M = m.rule.values == 1, m.flag.values == 1
analyses = {  # name: (subset mask, exposure column), all adjusted for age and sex, stratified by cycle
    "swapped_in_vs_out": ((~R & M) | (R & ~M), "flag"),
    "model_flag_rule_negative": (~R, "flag"),
    "albuminuria_rule_negative": (~R, "albuminuria"),
    "model2_flag_R2_negative": (m.R2.values == 0, "flag2")}
TY = json.load(open(os.path.join(RES, "twenty_years.json")))["mortality_1999_2016"]
BR = json.load(open(os.path.join(RES, "benchmark_reclass_asian.json")))["A_reclassification"]["mortality_hr_swapped_in_vs_out_age_sex"]
stored = {"swapped_in_vs_out": BR, "model_flag_rule_negative": TY["hr_model_flag_rule_negative_age_sex"],
          "albuminuria_rule_negative": TY["hr_albuminuria_rule_negative_age_sex"], "model2_flag_R2_negative": TY["hr_model2_flag_R2_negative_age_sex"]}
draw = make_draw(m); Aout = {}
fits = {}
for nm, (msk, ex) in analyses.items():
    s = m[msk].reset_index(drop=True); X = s[[ex, "age", "male"]].astype(float).values
    c = Cox(s.t.values, s.dead.values, X, s.cycle.values)
    bu, Hu = c.fit(np.ones(len(s))); bw, _ = c.fit(s.weight.values)
    se_u = np.sqrt(np.diag(np.linalg.inv(-Hu)))[0]
    fits[nm] = (msk, c, bw)
    Aout[nm] = dict(n=int(len(s)), deaths=int(s.dead.sum()),
                    unweighted_breslow=dict(hr=float(np.exp(bu[0])), lo=float(np.exp(bu[0] - 1.96 * se_u)), hi=float(np.exp(bu[0] + 1.96 * se_u))),
                    unweighted_efron_stored=stored[nm], weighted=dict(hr=float(np.exp(bw[0]))))
bs = {nm: [] for nm in analyses}
for i in range(B):
    mult = draw()
    for nm, (msk, c, bw) in fits.items():
        w = m.weight.values[msk] * mult[msk]; b, _ = c.fit(w, b0=bw, it=15); bs[nm].append(b[0])
    if (i + 1) % 100 == 0: print("cox boot", i + 1, flush=True)
for nm in analyses:
    lo, hi = ci(bs[nm]); Aout[nm]["weighted"].update(lo=float(np.exp(lo)), hi=float(np.exp(hi)))
out["A_weighted_cox_1999_2016"] = Aout

# =============== B. model without race-ethnicity and income ===============
mdl_f, F_f, oof_f = fit_model([c for c in NUM if c != "pir"], [c for c in CAT if c != "eth"])
T_f = thr_share(oof_f, w_tr, s_rule); p_f = mdl_f.predict_proba(va[F_f].astype(cast))[:, 1]; f_f = (p_f >= T_f).astype(int)
dv = make_draw(va); g, gf, gd = [], [], []
for _ in range(B):
    w = w_va * dv(); sr = sens(y_va, va.rule.values, w); s0 = sens(y_va, va.flag.values, w); s1 = sens(y_va, f_f, w)
    gf.append(s1 - sr); g.append(s0 - sr); gd.append(s1 - s0)
out["B_no_race_income_2021_2023"] = dict(
    predictors_removed=["eth", "pir"], auc_w=float(roc_auc_score(y_va, p_f, sample_weight=w_va)),
    auc_full=float(roc_auc_score(y_va, va.p.values, sample_weight=w_va)), pct_tested=share(f_f, w_va), sens=sens(y_va, f_f, w_va),
    sens_rule=sens(y_va, va.rule.values, w_va), gain_vs_rule=sens(y_va, f_f, w_va) - sens(y_va, va.rule.values, w_va), gain_vs_rule_ci=ci(gf),
    full_model_gain=sens(y_va, va.flag.values, w_va) - sens(y_va, va.rule.values, w_va),
    diff_vs_full=sens(y_va, f_f, w_va) - sens(y_va, va.flag.values, w_va), diff_vs_full_ci=ci(gd))

# =============== C. overall PPV of the additive strategies ===============
H = json.load(open(os.path.join(RES, "design_bootstrap_hybrid.json")))["hybrid_rule_plus_model"]
prev = 100 * np.average(y_va, weights=w_va); C = []
for h in H:
    tv = ((va.rule.values == 1) | (va.p.values >= h["threshold"])).astype(int)
    assert abs(sens(y_va, tv, w_va) - h["sensitivity"]) < 1e-9
    ppv = 100 * np.sum(w_va * tv * y_va) / np.sum(w_va * tv)
    C.append(dict(extra_share_target=h["extra_share_target"], pct_tested=share(tv, w_va), sensitivity=h["sensitivity"],
                  ppv_overall=float(ppv), tests_per_case=float(100 / ppv), prevalence_among_added=h["ppv_among_added"]))
out["C_additive_overall_ppv"] = dict(prevalence=float(prev), strategies=C)

json.dump(out, open(os.path.join(RES, "weighted_cox_fairness_ppv.json"), "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in out.items()}, indent=1, default=lambda v: round(float(v), 3)))
