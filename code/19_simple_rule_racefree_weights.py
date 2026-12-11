"""Step 19 (external review, 11 Dec 2026). Same frozen 2017-2020 logistic model and settings as 16c/18.
 A. Best simple rule at the same testing budget. Every 'test if ANY of up to 3 items' rule built from a pool of
    no-lab binary items (diagnoses, age cut-offs, SBP cut-offs, self-rated health, smoking, obesity, low income, sex)
    is scored on 2017-2020 ONLY (survey-weighted). The best rule = highest weighted sensitivity among rules that test
    no more adults than the diabetes-or-hypertension rule does in 2017-2020. It is then frozen and compared in
    2021-2023 (and in all ten unseen cycles, and for confirmed albuminuria in 2009-2010) with the logistic model
    thresholded on development out-of-fold predictions to test the SAME share as the chosen rule.
 B. Race-free models: the full model refitted (i) without race-ethnicity and (ii) without race-ethnicity and income;
    2021-2023 AUC, calibration, gain over the guideline rule; ten-cycle per-cycle and pooled gains.
 C. Survey-weight check for the pooled ten cycles: NCHS guidance for combining cycles (divide each cycle's 2-year
    weight by the number of cycles, and use the 4-year weight WTMEC4YR for 1999-2002) versus the raw 2-year weights.
Usage: python 19_simple_rule_racefree_weights.py <data_dir> <results_dir> <raw_dir>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

DATA, RES, RAW = sys.argv[1:4]; SEED = 2026; rng = np.random.default_rng(SEED)
B = int(os.environ.get("B19", "1000"))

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
def cal_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return float(LogisticRegression(C=1e9, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0][0])

tr = prep(pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv"))); y_tr, w_tr = tr.albuminuria.values, tr.weight.values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
def fit_model(num, cat):
    mdl, F = make(num, cat); X = tr[F].astype(cast)
    oof = cross_val_predict(mdl, X, y_tr, cv=cv, method="predict_proba")[:, 1]; mdl.fit(X, y_tr); return mdl, F, oof
MODELS = {"full": fit_model(NUM, CAT),
          "no_race": fit_model(NUM, [c for c in CAT if c != "eth"]),
          "no_race_income": fit_model([c for c in NUM if c != "pir"], [c for c in CAT if c != "eth"])}
s_rule, s_r2 = np.average(tr.rule, weights=w_tr), np.average(tr.R2, weights=w_tr)
S = json.load(open(os.path.join(RES, "strengthen.json")))
assert abs(thr_share(MODELS["full"][2], w_tr, s_rule) - S["thresholds"]["full"]) < 1e-9   # same model as the paper

# ---------------- item pool (missing -> 0, i.e. item not present) ----------------
def items(d):
    sh = d.self_health; I = {}
    I["diabetes"] = d.sr_dm0; I["hypertension"] = d.sr_htn0
    I["cvd"] = d.cvd.fillna(0); I["stroke"] = d.stroke.fillna(0); I["cvd_or_stroke"] = ((I["cvd"] == 1) | (I["stroke"] == 1)).astype(int)
    for a in [50, 55, 60, 65, 70, 75]: I[f"age>={a}"] = (d.age >= a).astype(int)
    for s in [130, 140, 150, 160]: I[f"sbp>={s}"] = (d.sbp >= s).astype(int)
    I["bp>=140/90"] = ((d.sbp >= 140) | (d.dbp >= 90)).astype(int)
    I["health_fair_poor"] = sh.isin([4, 5]).astype(int)
    I["smoker"] = d.current_smoker.fillna(0); I["bmi>=30"] = (d.bmi >= 30).astype(int); I["bmi>=35"] = (d.bmi >= 35).astype(int)
    I["low_income"] = (d.pir < 1.3).astype(int); I["borderline_dm"] = d.borderline_dm.fillna(0); I["male"] = d.male
    return pd.DataFrame({k: np.asarray(v, int) for k, v in I.items()}, index=d.index)
Itr = items(tr); names = list(Itr.columns); A = Itr.values.astype(bool)
cases_w = w_tr * y_tr
rows = []
for k in (1, 2, 3):
    for combo in itertools.combinations(range(len(names)), k):
        t = A[:, combo].any(axis=1)
        rows.append(dict(items=" OR ".join(names[i] for i in combo), k=k, share_tr=100 * w_tr[t].sum() / w_tr.sum(),
                         sens_tr=100 * cases_w[t].sum() / cases_w.sum(), _combo=combo))
R = pd.DataFrame(rows)
budget = 100 * s_rule
ok = R[R.share_tr <= budget + 1e-9].sort_values(["sens_tr", "share_tr"], ascending=[False, True])
out = {"B": B, "budget_share_train": budget, "n_rules_searched": len(R), "n_rules_within_budget": len(ok)}
out["top10_within_budget_train"] = ok.head(10).drop(columns="_combo").to_dict("records")
best = ok.iloc[0]; out["best_rule"] = best.drop(labels="_combo").to_dict()
best_by_k = {k: ok[ok.k == k].iloc[0] for k in (1, 2, 3)}
out["best_rule_by_k"] = {k: v.drop(labels="_combo").to_dict() for k, v in best_by_k.items()}
guide = R[R["items"] == "diabetes OR hypertension"].iloc[0]; out["guideline_train"] = guide.drop(labels="_combo").to_dict()
reviewer = R[R["items"] == "diabetes OR age>=70 OR sbp>=140"].iloc[0]; out["reviewer_example_train"] = reviewer.drop(labels="_combo").to_dict()
# robustness of the selection to the budget definition: best rule if up to 1 or 2 points more testing were allowed
for tol in (1, 2):
    o2 = R[R.share_tr <= budget + tol].sort_values(["sens_tr", "share_tr"], ascending=[False, True])
    out[f"best_rule_budget_plus{tol}"] = o2.head(3).drop(columns="_combo").to_dict("records")
def rule_col(d, combo): return items(d).values[:, list(combo)].any(axis=1).astype(int)

# ---------------- cycles ----------------
CYCLES = ["old_1999_2000", "old_2001_2002", "old_2003_2004", "old_2005_2006", "old_2007_2008", "old_2009_2010",
          "old_2011_2012", "old_2013_2014", "old_2015_2016", "valid_2021_2023"]
SR = {"best": best._combo, "reviewer": reviewer._combo}
for k in (2, 3): SR[f"best_k{k}"] = best_by_k[k]._combo
TH = {}
for nm, combo in SR.items():
    s = np.average(rule_col(tr, combo), weights=w_tr); TH[nm] = thr_share(MODELS["full"][2], w_tr, s)
TM = {m: thr_share(MODELS[m][2], w_tr, s_rule) for m in MODELS}
TM2 = {m: thr_share(MODELS[m][2], w_tr, s_r2) for m in MODELS}
def load(c):
    d = prep(pd.read_csv(os.path.join(DATA, f"cohort_{c}.csv"))); d["cycle"] = c
    for m, (mdl, F, _) in MODELS.items():
        d[f"p_{m}"] = mdl.predict_proba(d[F].astype(cast))[:, 1]
        d[f"flag_{m}"] = (d[f"p_{m}"] >= TM[m]).astype(int); d[f"flag2_{m}"] = (d[f"p_{m}"] >= TM2[m]).astype(int)
    for nm, combo in SR.items():
        d[f"sr_{nm}"] = rule_col(d, combo); d[f"msr_{nm}"] = (d.p_full >= TH[nm]).astype(int)
    d["ustrata"] = d.cycle + "_" + d.strata.astype(int).astype(str)
    return d
D = {c: load(c) for c in CYCLES}; va = D["valid_2021_2023"]
assert abs(roc_auc_score(va.albuminuria, va.p_full, sample_weight=va.weight) - 0.76705) < 5e-4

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

def contrasts(d):  # (name, model flag column, comparator flag column)
    C = [(f"model_vs_{nm}", f"msr_{nm}", f"sr_{nm}") for nm in SR]
    C += [(f"{m}_vs_rule", f"flag_{m}", "rule") for m in MODELS] + [(f"{m}_vs_R2", f"flag2_{m}", "R2") for m in MODELS]
    C += [("no_race_minus_full", "flag_no_race", "flag_full"), ("no_race_income_minus_full", "flag_no_race_income", "flag_full")]
    return C
def evaluate(d, ycol="albuminuria", Bn=B, extra=True):
    d = d[d[ycol].notna()]; y = d[ycol].values.astype(int); w = d.weight.values; r = {"n": len(d), "cases": int(y.sum())}
    for nm in SR:
        r[nm] = dict(rule_pct=share(d[f"sr_{nm}"].values, w), rule_sens=sens(y, d[f"sr_{nm}"].values, w),
                     model_pct=share(d[f"msr_{nm}"].values, w), model_sens=sens(y, d[f"msr_{nm}"].values, w))
        # sensitivity analysis only: model threshold matched to the rule's share in THIS data (uses the test data)
        to = thr_share(d.p_full.values, w, share(d[f"sr_{nm}"].values, w) / 100)
        r[nm]["model_sens_at_rule_share_here"] = sens(y, (d.p_full.values >= to).astype(int), w)
    r["guideline"] = dict(pct=share(d.rule.values, w), sens=sens(y, d.rule.values, w))
    for m in MODELS:
        r[m] = dict(auc_w=float(roc_auc_score(y, d[f"p_{m}"], sample_weight=w)), pct=share(d[f"flag_{m}"].values, w),
                    sens=sens(y, d[f"flag_{m}"].values, w), pct_vs_R2=share(d[f"flag2_{m}"].values, w), sens_vs_R2=sens(y, d[f"flag2_{m}"].values, w))
        if extra: r[m].update(cal_slope=cal_slope(y, d[f"p_{m}"].values), mean_pred=100 * float(np.average(d[f"p_{m}"], weights=w)),
                              observed=100 * float(np.average(y, weights=w)))
    draw = make_draw(d); C = contrasts(d); bs = {c[0]: [] for c in C}; bs["auc_no_race_minus_full"] = []; bs["auc_no_race_income_minus_full"] = []
    for _ in range(Bn):
        wb = w * draw()
        for nm, a, b in C: bs[nm].append(sens(y, d[a].values, wb) - sens(y, d[b].values, wb))
        if extra:
            m_ = wb > 0
            af = roc_auc_score(y[m_], d.p_full.values[m_], sample_weight=wb[m_])
            for m in ["no_race", "no_race_income"]:
                bs[f"auc_{m}_minus_full"].append(roc_auc_score(y[m_], d[f"p_{m}"].values[m_], sample_weight=wb[m_]) - af)
    r["gains"] = {nm: dict(est=sens(y, d[a].values, w) - sens(y, d[b].values, w), ci=ci(bs[nm]), se=float(np.std(bs[nm], ddof=1)))
                  for nm, a, b in C}
    if extra:
        for m in ["no_race", "no_race_income"]: r["gains"][f"auc_{m}_minus_full"] = dict(est=r[m]["auc_w"] - r["full"]["auc_w"], ci=ci(bs[f"auc_{m}_minus_full"]))
    return r
def dl(est, se):
    est, se = np.array(est), np.array(se); wi = 1 / se ** 2; fe = np.sum(wi * est) / wi.sum()
    Q = np.sum(wi * (est - fe) ** 2); k = len(est); tau2 = max(0.0, (Q - (k - 1)) / (wi.sum() - np.sum(wi ** 2) / wi.sum()))
    ws = 1 / (se ** 2 + tau2); re = np.sum(ws * est) / ws.sum(); sre = np.sqrt(1 / ws.sum())
    return dict(re=float(re), ci=[float(re - 1.96 * sre), float(re + 1.96 * sre)], I2=float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0)

out["validation_2021_2023"] = evaluate(va)
print(json.dumps({k: out[k] for k in ["best_rule", "best_rule_by_k", "guideline_train", "reviewer_example_train"]}, indent=1, default=float), flush=True)
print(json.dumps(out["validation_2021_2023"]["gains"], indent=1, default=float), flush=True)
B_cyc = int(os.environ.get("B19C", "500"))
out["per_cycle"] = {c: evaluate(D[c], Bn=B_cyc, extra=False) for c in CYCLES[:-1]}
out["per_cycle"]["valid_2021_2023"] = out["validation_2021_2023"]
P10 = pd.concat([D[c] for c in CYCLES], ignore_index=True)
out["pooled_10_cycles"] = evaluate(P10, Bn=B_cyc, extra=False)
gnames = list(out["validation_2021_2023"]["gains"].keys())
out["random_effects"] = {g: dl([out["per_cycle"][c]["gains"][g]["est"] for c in CYCLES], [out["per_cycle"][c]["gains"][g]["se"] for c in CYCLES])
                         for g in gnames if not g.startswith("auc_")}
out["n_cycles_positive"] = {g: int(sum(out["per_cycle"][c]["gains"][g]["est"] > 0 for c in CYCLES)) for g in gnames if not g.startswith("auc_")}
out["n_cycles_ci_above0"] = {g: int(sum(out["per_cycle"][c]["gains"][g]["ci"][0] > 0 for c in CYCLES)) for g in gnames if not g.startswith("auc_")}
# confirmed albuminuria, 2009-2010 (two samples)
d09 = D["old_2009_2010"]; d09c = d09[d09.has_second == 1].copy()
out["confirmed_2009_2010"] = evaluate(d09c, ycol="confirmed", Bn=B_cyc, extra=False)

# ---------------- C. pooled weights per NCHS guidance ----------------
def demo_w4(f):
    x = pd.read_sas(os.path.join(RAW, f), format="xport"); x.columns = [c.upper() for c in x.columns]; return x.set_index("SEQN")["WTMEC4YR"]
w4 = pd.concat([demo_w4("DEMO.xpt"), demo_w4("DEMO_B.xpt")])
P = P10.copy(); k = len(CYCLES)
early = P.cycle.isin(["old_1999_2000", "old_2001_2002"])
P.loc[early, "weight"] = P.loc[early, "SEQN"].map(w4).values * 2 / k   # 4-year weight on a 2-year scale, then / k
P.loc[~early, "weight"] = P.loc[~early, "weight"] / k
assert P.weight.notna().all()
y = P.albuminuria.values; w = P.weight.values
out["pooled_weight_check"] = dict(
    note="10 cycles: 2-year MEC weights / 10, and WTMEC4YR*2/10 for 1999-2002, per NCHS guidance; ratios only, so /10 alone changes nothing",
    sum_weights_millions=float(w.sum() / 1e6),
    guidance=dict(rule_pct=share(P.rule.values, w), rule_sens=sens(y, P.rule.values, w), model_pct=share(P.flag_full.values, w),
                  model_sens=sens(y, P.flag_full.values, w), gain=sens(y, P.flag_full.values, w) - sens(y, P.rule.values, w),
                  gain_R2=sens(y, P.flag2_full.values, w) - sens(y, P.R2.values, w),
                  gain_best_rule=sens(y, P.msr_best.values, w) - sens(y, P.sr_best.values, w)),
    raw=dict(gain=out["pooled_10_cycles"]["gains"]["full_vs_rule"]["est"], gain_R2=out["pooled_10_cycles"]["gains"]["full_vs_R2"]["est"],
             gain_best_rule=out["pooled_10_cycles"]["gains"]["model_vs_best"]["est"]))
# US projection: analysed adults vs all adults >= 20 in 2021-2023
dl_ = pd.read_sas(os.path.join(RAW, "DEMO_L.xpt"), format="xport"); dl_.columns = [c.upper() for c in dl_.columns]
out["us_population_check_2021_2023"] = dict(all_adults_20plus_millions=float(dl_[dl_.RIDAGEYR >= 20].WTMEC2YR.sum() / 1e6),
                                            analysed_adults_millions=float(va.weight.sum() / 1e6))

json.dump(out, open(os.path.join(RES, "simple_rule_racefree_weights.json"), "w"), indent=2, default=float)
print(json.dumps({k: out[k] for k in ["random_effects", "n_cycles_positive", "n_cycles_ci_above0", "pooled_weight_check", "us_population_check_2021_2023"]}, indent=1, default=float))
print(json.dumps(out["pooled_10_cycles"]["gains"], indent=1, default=float))
print(json.dumps(out["confirmed_2009_2010"]["gains"], indent=1, default=float))
