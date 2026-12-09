"""Step 17 (review round, 9 Dec 2026). Uses the same frozen 2017-2020 logistic model and equal-share threshold as 08b/16c.
 A. Reclassification at the rule's testing share (about 35%): adults the model adds (rule-negative, model-positive,
    'swapped in') and drops (rule-positive, model-negative, 'swapped out'); share of adults, albuminuria prevalence,
    share of all cases and profile in 2021-2023, and death rates (1999-2016 linked to mortality to 2019).
 B. Non-Hispanic Asian adults (2021-2023): why the equal-share threshold under-selects them, and two fixes fitted on
    DEVELOPMENT (2017-2020) Asian adults only and applied unchanged: (i) group-budget threshold matching, (ii)
    intercept-only recalibration. For the full logistic model and for the portable 7-item card (no income item).
 C. Model benchmark: Explainable Boosting Machine (EBM) and LightGBM added to logistic regression and XGBoost on the same
    frozen pipeline (same inputs, imputation, pre-specified settings, out-of-fold equal-share thresholds); 2021-2023
    validation with Rao-Wu design CIs, plus AUC and equal-share gain in all ten unseen cycles (1999-2023).
 D. Budget-yield frontier data (share tested vs share of cases found); the figure is drawn by 17b_frontier_figure.py.
Usage: python 17_benchmark_reclass_asian.py <data_dir> <results_dir>"""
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
from lightgbm import LGBMClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from statsmodels.duration.hazard_regression import PHReg

DATA, RES = sys.argv[1:3]; SEED = 2026; rng = np.random.default_rng(SEED)
B = int(os.environ.get("B17", "1000"))

def prep(d):  # identical to 16c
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
    d["R2"] = ((d.rule == 1) | (d.age >= 65)).astype(int)
    return d

NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]; F = NUM + BIN + CAT
cast = {"educ": "float", "self_health": "float"}
def pre():
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])
MODELS = {  # all settings pre-specified (no tuning on validation data)
    "logistic": LogisticRegression(max_iter=5000, C=1.0),
    "xgboost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5, random_state=SEED, n_jobs=4),
    "lightgbm": LGBMClassifier(n_estimators=300, max_depth=3, num_leaves=8, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, min_child_samples=20, random_state=SEED, n_jobs=4, verbose=-1),
    "ebm": ExplainableBoostingClassifier(random_state=SEED, n_jobs=4),  # package defaults (main effects + pairwise terms)
}
tr = prep(pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))); y_tr, w_tr = tr.albuminuria.values, tr.weight.values
Xtr = tr[F].astype(cast); cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
fit, oof = {}, {}
for k, clf in MODELS.items():
    pl = Pipeline([("pre", pre()), ("clf", clf)])
    oof[k] = cross_val_predict(pl, Xtr, y_tr, cv=cv, method="predict_proba")[:, 1]
    fit[k] = pl.fit(Xtr, y_tr); print("fitted", k, flush=True)
def thr_share(p, w, s): o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); return p[o][np.searchsorted(cw, s)]
def sens(y, t, w): return 100 * np.sum(w * t * y) / np.sum(w * y)
def share(t, w): return 100 * np.sum(w * t) / np.sum(w)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def slope(y, p): return float(LogisticRegression(C=1e9, max_iter=1000).fit(lg(p).reshape(-1, 1), y).coef_[0][0])
s_rule = np.average(tr.rule, weights=w_tr); s_r2 = np.average(tr.R2, weights=w_tr)
T = {k: thr_share(oof[k], w_tr, s_rule) for k in MODELS}
S = json.load(open(os.path.join(RES, "strengthen.json")))
assert abs(T["logistic"] - S["thresholds"]["full"]) < 1e-9, (T["logistic"], S["thresholds"]["full"])
T_R2 = thr_share(oof["logistic"], w_tr, s_r2)

CYCLES = ["old_1999_2000", "old_2001_2002", "old_2003_2004", "old_2005_2006", "old_2007_2008", "old_2009_2010",
          "old_2011_2012", "old_2013_2014", "old_2015_2016", "valid_2021_2023"]
def load(c):
    d = prep(pd.read_csv(os.path.join(DATA, f"cohort_{c}.csv"))); d["cycle"] = c
    X = d[F].astype(cast)
    for k in MODELS:
        d[f"p_{k}"] = fit[k].predict_proba(X)[:, 1]; d[f"f_{k}"] = (d[f"p_{k}"] >= T[k]).astype(int)
    d["flag"] = d.f_logistic; d["flag2"] = (d.p_logistic >= T_R2).astype(int)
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
        return d.weight.values * mult
    return draw
def ci(a): a = np.asarray(a, float); a = a[~np.isnan(a)]; return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
out = {"thresholds_equal_share": {k: float(v) for k, v in T.items()}, "B": B}

# =============== C. benchmark, 2021-2023 ===============
MK = list(MODELS) + ["muntner"]
P = {k: va[f"p_{k}"].values for k in MODELS}; P["muntner"] = va.p_muntner.values
Tm = thr_share(tr.p_muntner.values, w_tr, s_rule)
FL = {k: va[f"f_{k}"].values for k in MODELS}; FL["muntner"] = (P["muntner"] >= Tm).astype(int)
bench = {}
for k in MK:
    bench[k] = dict(cv_auc_dev=float(roc_auc_score(y_tr, oof[k])) if k in oof else float(roc_auc_score(y_tr, tr.p_muntner)),
                    auc_w=float(roc_auc_score(y_va, P[k], sample_weight=w_va)), cal_slope=slope(y_va, P[k]),
                    mean_pred=100 * float(np.average(P[k], weights=w_va)), observed=100 * float(np.average(y_va, weights=w_va)),
                    brier_w=float(np.average((P[k] - y_va) ** 2, weights=w_va)),
                    pct_tested=share(FL[k], w_va), sens=sens(y_va, FL[k], w_va))
    bench[k]["gain_vs_rule"] = bench[k]["sens"] - sens(y_va, va.rule.values, w_va)
    bench[k]["gain_vs_logistic"] = bench[k]["sens"] - bench["logistic"]["sens"] if k != "logistic" else 0.0
draw = make_draw(va); rec = []
for _ in range(B):
    w = draw(); m = w > 0; r = {}
    a = {k: roc_auc_score(y_va[m], P[k][m], sample_weight=w[m]) for k in MK}
    sr = sens(y_va, va.rule.values, w); sl = sens(y_va, FL["logistic"], w)
    for k in MK:
        r[f"auc_{k}"] = a[k]; r[f"gain_{k}"] = sens(y_va, FL[k], w) - sr
        if k != "logistic": r[f"aucdiff_{k}_minus_logistic"] = a[k] - a["logistic"]; r[f"sensdiff_{k}_minus_logistic"] = sens(y_va, FL[k], w) - sl
    rec.append(r)
rec = pd.DataFrame(rec)
for k in MK:
    bench[k]["auc_ci"] = ci(rec[f"auc_{k}"]); bench[k]["gain_vs_rule_ci"] = ci(rec[f"gain_{k}"])
    if k != "logistic":
        bench[k]["auc_diff_vs_logistic"] = bench[k]["auc_w"] - bench["logistic"]["auc_w"]
        bench[k]["auc_diff_vs_logistic_ci"] = ci(rec[f"aucdiff_{k}_minus_logistic"]); bench[k]["sens_diff_vs_logistic_ci"] = ci(rec[f"sensdiff_{k}_minus_logistic"])
out["C_benchmark_2021_2023"] = bench
# EBM: term importances and the learned shapes for age and systolic BP (for the text / supplement)
ebm = fit["ebm"].named_steps["clf"]; fn = fit["ebm"].named_steps["pre"].get_feature_names_out()
imp = ebm.term_importances(); names = [" x ".join(fn[i] for i in t) for t in ebm.term_features_]
out["C_ebm_term_importance_top12"] = dict(sorted(zip(names, map(float, imp)), key=lambda x: -x[1])[:12])
shapes = {}
for lab, col in [("age", "num__age"), ("sbp", "num__sbp")]:
    j = list(fn).index(col); ti = ebm.term_features_.index((j,))
    sc = fit["ebm"].named_steps["pre"].named_transformers_["num"].named_steps["sc"]; jj = NUM.index(lab)
    edges = ebm.bins_[j][0]; edges = np.asarray(edges) * sc.scale_[jj] + sc.mean_[jj]
    shapes[lab] = dict(cut_points_original_units=np.round(edges, 1).tolist(), scores=np.round(ebm.term_scores_[ti][1:-1], 4).tolist())
out["C_ebm_shapes"] = shapes
# ten unseen cycles: AUC per cycle and pooled equal-share gain vs rule for each model
cyc = {}
for c in CYCLES:
    d = D[c]; y, w = d.albuminuria.values, d.weight.values
    cyc[c] = {k: dict(auc=float(roc_auc_score(y, d[f"p_{k}"], sample_weight=w)), pct=share(d[f"f_{k}"].values, w),
                      gain=sens(y, d[f"f_{k}"].values, w) - sens(y, d.rule.values, w)) for k in MODELS}
out["C_cycles"] = cyc
P10 = pd.concat([D[c] for c in CYCLES], ignore_index=True); y10, w10 = P10.albuminuria.values, P10.weight.values
pool = {k: dict(pct=share(P10[f"f_{k}"].values, w10), sens=sens(y10, P10[f"f_{k}"].values, w10),
                gain=sens(y10, P10[f"f_{k}"].values, w10) - sens(y10, P10.rule.values, w10),
                median_cycle_auc=float(np.median([cyc[c][k]["auc"] for c in CYCLES])),
                min_cycle_auc=float(min(cyc[c][k]["auc"] for c in CYCLES)), max_cycle_auc=float(max(cyc[c][k]["auc"] for c in CYCLES)),
                cycles_auc_best=int(sum(cyc[c][k]["auc"] >= max(cyc[c][j]["auc"] for j in MODELS) for c in CYCLES))) for k in MODELS}
dr10 = make_draw(P10); g = {k: [] for k in MODELS}; gd = {k: [] for k in MODELS if k != "logistic"}
for _ in range(min(B, 500)):
    w = dr10(); sr = sens(y10, P10.rule.values, w); sl = sens(y10, P10.f_logistic.values, w)
    for k in MODELS:
        s = sens(y10, P10[f"f_{k}"].values, w); g[k].append(s - sr)
        if k != "logistic": gd[k].append(s - sl)
for k in MODELS:
    pool[k]["gain_ci"] = ci(g[k])
    if k != "logistic": pool[k]["sens_diff_vs_logistic"] = pool[k]["sens"] - pool["logistic"]["sens"]; pool[k]["sens_diff_vs_logistic_ci"] = ci(gd[k])
# descriptive check without threshold drift: each model cut to test exactly the share the logistic model tests in that cycle
def sens_at(p, y, w, s): return sens(y, (p >= thr_share(p, w, s)).astype(int), w)
for k in MODELS:
    num = 0.0; den = 0.0
    for c in CYCLES:
        d = D[c]; y, w = d.albuminuria.values, d.weight.values; s = share(d.f_logistic.values, w) / 100
        st = sens_at(d[f"p_{k}"].values, y, w, s); num += st * np.sum(w * y); den += np.sum(w * y)
        cyc[c][k]["sens_at_logistic_share"] = st
    pool[k]["sens_at_logistic_share_pooled"] = num / den
for k in MODELS:
    bench[k]["sens_at_logistic_share"] = cyc["valid_2021_2023"][k]["sens_at_logistic_share"]
out["C_pooled_10_cycles"] = pool

# =============== A. reclassification at ~35% (logistic vs DM/HTN rule) ===============
def cells(d):
    R, M = d.rule.values == 1, d.flag.values == 1
    return {"both": R & M, "swapped_in": ~R & M, "swapped_out": R & ~M, "neither": ~R & ~M}
def profile(d, msk):
    s = d[msk]; w = s.weight.values; y = s.albuminuria.values; tot = np.sum(d.weight * d.albuminuria)
    return dict(n=int(msk.sum()), cases=int(y.sum()), pct_adults=100 * w.sum() / d.weight.sum(), prev=100 * np.average(y, weights=w),
                pct_of_all_cases=100 * np.sum(w * y) / tot, mean_age=float(np.average(s.age, weights=w)),
                pct_age65=100 * float(np.average(s.age >= 65, weights=w)), pct_dm=100 * float(np.average(s.sr_dm0, weights=w)),
                pct_htn=100 * float(np.average(s.sr_htn0, weights=w)), pct_cvd=100 * float(np.average(s.cvd.fillna(0), weights=w)),
                pct_fair_poor_health=100 * float(np.average(s.health_fp, weights=w)),
                mean_sbp=float(np.average(s.sbp.fillna(s.sbp.median()), weights=w)), pct_sbp140=100 * float(np.average(s.sbp >= 140, weights=w)))
A = {"valid_2021_2023": {k: profile(va, v) for k, v in cells(va).items()}}
cv_ = cells(va); rec = []
for _ in range(B):
    w = draw(); r = {}
    for k in ["swapped_in", "swapped_out"]:
        mk = cv_[k]; r[f"prev_{k}"] = 100 * np.sum(w[mk] * y_va[mk]) / np.sum(w[mk]); r[f"pct_{k}"] = 100 * w[mk].sum() / w.sum()
        r[f"cases_{k}"] = 100 * np.sum(w[mk] * y_va[mk]) / np.sum(w * y_va)
    r["prev_diff_in_minus_out"] = r["prev_swapped_in"] - r["prev_swapped_out"]; r["net_case_gain"] = r["cases_swapped_in"] - r["cases_swapped_out"]
    rec.append(r)
rec = pd.DataFrame(rec); A["valid_2021_2023_ci"] = {c: ci(rec[c]) for c in rec.columns}
A["pooled_10_cycles"] = {k: profile(P10, v) for k, v in cells(P10).items()}
for nm, d in [("valid_2021_2023", va), ("pooled_10_cycles", P10)]:
    c_ = cells(d)
    A[nm + "_swapped_in_by_age"] = {"<65": profile(d, c_["swapped_in"] & (d.age.values < 65)), ">=65": profile(d, c_["swapped_in"] & (d.age.values >= 65))}
# mortality 1999-2016 (as 16c)
P9 = P10[P10.cycle != "valid_2021_2023"].reset_index(drop=True)
mort = pd.concat([pd.read_csv(os.path.join(DATA, "mortality_1999_2008.csv")), pd.read_csv(os.path.join(DATA, "mortality_2009_2016.csv"))])
mm = P9.merge(mort, on="SEQN", how="left")
mm = mm[(mm.ELIGSTAT == 1) & mm.PERMTH_EXM.notna() & mm.MORTSTAT.isin([0, 1])].reset_index(drop=True)
mm["t"] = mm.PERMTH_EXM.clip(lower=0.5); mm["dead"] = mm.MORTSTAT.astype(int)
def rate(s): return 1000 * np.sum(s.weight * s.dead) / np.sum(s.weight * s.t / 12)
cm = cells(mm)
A["mortality_1999_2016"] = {k: dict(n=int(v.sum()), deaths=int(mm.dead[v].sum()), rate_per_1000py=rate(mm[v]),
                                    prev_albuminuria=100 * float(np.average(mm.albuminuria[v], weights=mm.weight[v]))) for k, v in cm.items()}
sub = mm[cm["swapped_in"] | cm["swapped_out"]].copy(); sub["swin"] = (sub.flag == 1).astype(int)
f_ = PHReg(sub.t.values, sub[["swin", "age", "male"]].astype(float).values, status=sub.dead.values, strata=sub.cycle.values, ties="efron").fit()
A["mortality_hr_swapped_in_vs_out_age_sex"] = dict(hr=float(np.exp(f_.params[0])), lo=float(np.exp(f_.params[0] - 1.96 * f_.bse[0])), hi=float(np.exp(f_.params[0] + 1.96 * f_.bse[0])))
out["A_reclassification"] = A

# =============== B. non-Hispanic Asian adults ===============
asn_v = (va.eth == "nh_asian").values; asn_t = (tr.eth == "nh_asian").values
def desc(d, msk, p):
    s = d[msk]; w = s.weight.values
    return dict(n=int(msk.sum()), cases=int(s.albuminuria.sum()), prev=100 * float(np.average(s.albuminuria, weights=w)),
                mean_pred=100 * float(np.average(p[msk], weights=w)), rule_pct=100 * float(np.average(s.rule, weights=w)),
                mean_age=float(np.average(s.age, weights=w)), pct_age65=100 * float(np.average(s.age >= 65, weights=w)),
                mean_bmi=float(np.average(s.bmi.fillna(s.bmi.median()), weights=w)), pct_obese=100 * float(np.average(s.bmi >= 30, weights=w)),
                pct_bmi23_asian_cut=100 * float(np.average(s.bmi >= 23, weights=w)), mean_waist=float(np.average(s.waist.fillna(s.waist.median()), weights=w)),
                mean_sbp=float(np.average(s.sbp.fillna(s.sbp.median()), weights=w)), pct_dm=100 * float(np.average(s.sr_dm0, weights=w)),
                pct_htn=100 * float(np.average(s.sr_htn0, weights=w)), pct_cvd=100 * float(np.average(s.cvd.fillna(0), weights=w)),
                pct_fair_poor_health=100 * float(np.average(s.health_fp, weights=w)), pct_low_income=100 * float(np.average(s.low_income, weights=w)),
                pct_smoker=100 * float(np.average(s.current_smoker.fillna(0), weights=w)))
Bd = {"diagnosis_valid": {"asian": desc(va, asn_v, P["logistic"]), "all": desc(va, np.ones(len(va), bool), P["logistic"])},
      "diagnosis_dev_oof": {"asian": desc(tr, asn_t, oof["logistic"]), "all": desc(tr, np.ones(len(tr), bool), oof["logistic"])}}
# portable card (no income item), exactly as script 15
PV = ["obese", "sr_dm0", "sr_htn0", "cvd", "current_smoker", "health_good", "health_fp"]
def design(d):
    X = pd.get_dummies(d.age_band.astype(int), prefix="age").drop(columns="age_0")
    X = X.join(pd.get_dummies(d.sbp_band.astype(int), prefix="sbp").drop(columns="sbp_0"))
    for c in PV: X[c] = d[c].fillna(0).values
    return X.astype(float)
Xp = design(tr); plc = LogisticRegression(C=1e6, max_iter=5000).fit(Xp, y_tr)
pts = {c: int(round(b * 4)) for c, b in zip(Xp.columns, plc.coef_[0])}
score = lambda d: design(d).reindex(columns=Xp.columns, fill_value=0).values @ np.array([pts[c] for c in Xp.columns])
tr["pcard"], va["pcard"] = score(tr), score(va)
cut = min(sorted(set(tr.pcard)), key=lambda c: abs(np.average(tr.pcard >= c, weights=w_tr) - s_rule))
C15 = json.load(open(os.path.join(RES, "xgb_recal_shap_portable_card.json")))["C_portable_card"]
assert cut == C15["cutoff"] and pts == C15["points"], (cut, pts)
Bd["card_points"] = pts; Bd["card_cut_global"] = int(cut)
Bd["card_mean_score"] = {"asian_valid": float(np.average(va.pcard[asn_v], weights=w_va[asn_v])), "all_valid": float(np.average(va.pcard, weights=w_va)),
                         "asian_dev": float(np.average(tr.pcard[asn_t], weights=w_tr[asn_t])), "all_dev": float(np.average(tr.pcard, weights=w_tr))}
# fixes, fitted on development Asian adults only
wa_t = w_tr[asn_t]; s_rule_asn_dev = np.average(tr.rule[asn_t], weights=wa_t)
t_grp_log = thr_share(oof["logistic"][asn_t], wa_t, s_rule_asn_dev)
cand = sorted(set(tr.pcard[asn_t]))
cut_grp = min(cand, key=lambda c: abs(np.average(tr.pcard[asn_t] >= c, weights=wa_t) - s_rule_asn_dev))
# intercept-only recalibration: shift logit so mean prediction equals observed prevalence among development Asian adults
from scipy.optimize import brentq
ya_t = y_tr[asn_t]; lo_t = lg(oof["logistic"][asn_t])
delta = brentq(lambda a: np.average(1 / (1 + np.exp(-(lo_t + a))), weights=wa_t) - np.average(ya_t, weights=wa_t), -5, 5)
p_recal = 1 / (1 + np.exp(-(lg(P["logistic"]) + delta)))
# card: own score->risk mapping on all development adults, then intercept-only shift among development Asian adults,
# converted to points (rounded); applied by adding those points to every Asian adult's score
cmap = LogisticRegression(C=1e9, max_iter=1000).fit(tr[["pcard"]].values.astype(float), y_tr)
lc_t = cmap.decision_function(tr[["pcard"]].values[asn_t].astype(float))
delta_card = brentq(lambda a: np.average(1 / (1 + np.exp(-(lc_t + a))), weights=wa_t) - np.average(ya_t, weights=wa_t), -5, 5)
add_pts = int(round(delta_card / cmap.coef_[0][0]))
Bd["fit_on_dev_asian"] = dict(n=int(asn_t.sum()), cases=int(ya_t.sum()), rule_share=100 * s_rule_asn_dev, t_group_logistic=float(t_grp_log),
                              t_global_logistic=float(T["logistic"]), card_cut_group=int(cut_grp), intercept_shift_logit=float(delta), card_intercept_shift_logit=float(delta_card),
                              card_logit_per_point=float(cmap.coef_[0][0]), card_points_added=add_pts,
                              card_share_at_global_cut_dev_asian=100 * float(np.average(tr.pcard[asn_t] >= cut, weights=wa_t)),
                              logistic_share_at_global_t_dev_asian=100 * float(np.average(oof["logistic"][asn_t] >= T["logistic"], weights=wa_t)))
ya, wa = y_va[asn_v], w_va[asn_v]
ST = {"rule": va.rule.values, "logistic_global": FL["logistic"], "logistic_group_threshold": (P["logistic"] >= t_grp_log).astype(int),
      "logistic_intercept_recal": (p_recal >= T["logistic"]).astype(int), "card_global": (va.pcard.values >= cut).astype(int),
      "card_group_cut": (va.pcard.values >= cut_grp).astype(int), "card_intercept_recal": (va.pcard.values + add_pts >= cut).astype(int),
      "card_cut3_illustrative": (va.pcard.values >= cut - 1).astype(int)}
res = {k: dict(pct=share(v[asn_v], wa), sens=sens(ya, v[asn_v], wa)) for k, v in ST.items()}
for k in res:
    res[k]["gain_vs_rule"] = res[k]["sens"] - res["rule"]["sens"]
res["calibration_asian_valid"] = dict(observed=100 * float(np.average(ya, weights=wa)), mean_pred_before=100 * float(np.average(P["logistic"][asn_v], weights=wa)),
                                      mean_pred_after_recal=100 * float(np.average(p_recal[asn_v], weights=wa)))
res["auc_asian"] = dict(logistic=float(roc_auc_score(ya, P["logistic"][asn_v], sample_weight=wa)), card=float(roc_auc_score(ya, va.pcard.values[asn_v], sample_weight=wa)),
                        rule=float(roc_auc_score(ya, va.rule.values[asn_v], sample_weight=wa)))
# check: global card reproduces paper numbers (25.2% tested vs 28.7%, gain -9.1)
rec = []
for _ in range(B):
    w = draw() * asn_v
    if np.sum(w * y_va) == 0: continue
    sr = sens(y_va, ST["rule"], w); rec.append({k: sens(y_va, v, w) - sr for k, v in ST.items() if k != "rule"})
rec = pd.DataFrame(rec)
for k in rec.columns: res[k]["gain_ci"] = ci(rec[k])
Bd["results_valid_asian"] = res
out["B_asian"] = Bd

# =============== D. budget-yield frontier (2021-2023) ===============
grid = np.round(np.arange(0.0, 1.0001, 0.005), 3).tolist(); fr = {"share_grid_pct": [100 * g for g in grid]}
for k in ["logistic", "xgboost", "muntner"]:
    o = np.argsort(-P[k]); cw = np.cumsum(w_va[o]) / w_va.sum(); cy = np.cumsum((w_va * y_va)[o]) / np.sum(w_va * y_va)
    fr[k] = (100 * np.interp(grid, np.r_[0, cw], np.r_[0, cy])).round(3).tolist()
va["R_bp"] = ((va.rule == 1) | (va.sbp >= 140) | (va.dbp >= 90)).astype(int)
va["R_cvd"] = ((va.rule == 1) | (va.cvd.fillna(0) == 1) | (va.stroke.fillna(0) == 1)).astype(int)
va["R_cvd65"] = ((va.R_cvd == 1) | (va.age >= 65)).astype(int)
ghb = pd.read_csv(os.path.join(DATA, "ghb_valid_2021_2023.csv")); va2 = va.merge(ghb, on="SEQN", how="left")
hcol = [c for c in ghb.columns if c != "SEQN"][0]; va["R_a1c"] = ((va.rule == 1) | (va2[hcol].values >= 6.5)).astype(int)
pts_rules = {"DM/HTN rule": "rule", "+ BP>=140/90": "R_bp", "+ HbA1c>=6.5%": "R_a1c", "+ CVD/stroke": "R_cvd", "+ age>=65": "R2", "+ CVD/stroke/age>=65": "R_cvd65"}
fr["rules"] = {lab: [share(va[c].values, w_va), sens(y_va, va[c].values, w_va)] for lab, c in pts_rules.items()}
fr["points_card_full"] = None
out["D_frontier_2021_2023"] = fr

json.dump(out, open(os.path.join(RES, "benchmark_reclass_asian.json"), "w"), indent=2, default=float)

def short(o):
    return json.dumps(o, indent=1, default=lambda v: round(float(v), 3))
print(short({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in bench.items()}))
print(short(pool)); print(short(A)); print(short(Bd)); print(short(fr["rules"]))
