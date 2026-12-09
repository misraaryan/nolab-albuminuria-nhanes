"""Step 6c: (a) publishable raw-unit equation: unpenalised logistic on raw units (same predictors, complete-case
imputation by training medians/modes), report intercept + coefficients and its validation AUC;
(b) subgroup performance in validation: weighted AUC of logistic model and sensitivity of rule vs model
(same-share threshold from 02) by age group, sex, ethnicity.
Usage: python -I 06_equation_subgroups.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
DATA, RES = sys.argv[1:3]; os.makedirs(RES, exist_ok=True); SEED = 2026
tr = pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv")); va = pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv"))
for d in (tr, va):
    d["age2"] = (d.age - 50) ** 2 / 100
    d["rule"] = ((d.sr_dm.fillna(0) == 1) | (d.sr_htn.fillna(0) == 1)).astype(int)
NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]; BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]; FEATS = NUM + BIN + CAT; cast = {"educ": "float", "self_health": "float"}
y_tr, y_va, w_tr, w_va = tr.albuminuria.values, va.albuminuria.values, tr.weight.values, va.weight.values
out = {}
# (a) raw-unit equation
med = {c: float(tr[c].median()) for c in NUM}; mode = {c: float(tr[c].mode()[0]) for c in BIN + ["educ", "self_health"]}
mode["eth"] = tr.eth.mode()[0]
def design(d):
    x = pd.DataFrame(index=d.index)
    for c in NUM: x[c] = d[c].fillna(med[c])
    for c in BIN: x[c] = d[c].fillna(mode[c])
    eth = d.eth.fillna(mode["eth"])
    for e in ["mexican", "other_hisp", "nh_black", "nh_asian", "other"]: x[f"eth_{e}"] = (eth == e).astype(float)  # ref nh_white
    ed = d.educ.fillna(mode["educ"]); x["educ_hs"] = (ed == 1).astype(float); x["educ_gt_hs"] = (ed == 2).astype(float)  # ref <HS
    sh = d.self_health.fillna(mode["self_health"])
    x["health_good"] = (sh == 3).astype(float); x["health_fair_poor"] = sh.isin([4, 5]).astype(float)  # ref excellent/very good
    return sm.add_constant(x)
Xr_tr, Xr_va = design(tr), design(va)
fit = sm.Logit(y_tr, Xr_tr).fit(disp=0)
p_eq = fit.predict(Xr_va)
out["equation"] = {"coef": fit.params.round(5).to_dict(), "se": fit.bse.round(5).to_dict(), "impute_medians": med,
                   "note": "age2 = (age-50)^2/100; eth ref = non-Hispanic White; educ ref = < high school; health ref = excellent/very good"}
out["equation_valid_auc_weighted"] = roc_auc_score(y_va, p_eq, sample_weight=w_va)
out["equation_valid_mean_pred_vs_obs"] = [float(np.average(p_eq, weights=w_va)), float(np.average(y_va, weights=w_va))]
# (b) subgroups with the 02 logistic pipeline and same-share threshold
pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
    ("bin", SimpleImputer(strategy="most_frequent"), BIN),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])
lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, C=1.0))])
oof = cross_val_predict(lr, tr[FEATS].astype(cast), y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
pv = lr.fit(tr[FEATS].astype(cast), y_tr).predict_proba(va[FEATS].astype(cast))[:, 1]
out["check_auc_matches_02"] = roc_auc_score(y_va, pv, sample_weight=w_va)
o = np.argsort(-oof); cw = np.cumsum(w_tr[o]) / w_tr.sum(); t = oof[o][np.searchsorted(cw, np.average(tr.rule, weights=w_tr))]
sub = {"age_20_44": va.age < 45, "age_45_64": (va.age >= 45) & (va.age < 65), "age_65plus": va.age >= 65,
       "male": va.male == 1, "female": va.male == 0, "nh_white": va.eth == "nh_white", "nh_black": va.eth == "nh_black",
       "hispanic": va.eth.isin(["mexican", "other_hisp"]), "nh_asian": va.eth == "nh_asian"}
rows = []
for k, m in sub.items():
    m = m.values; y, w = y_va[m], w_va[m]; tm = (pv[m] >= t).astype(int); rr = va.rule.values[m]
    rows.append(dict(subgroup=k, n=int(m.sum()), cases=int(y.sum()), prev=100 * np.average(y, weights=w),
                     auc=roc_auc_score(y, pv[m], sample_weight=w) if 0 < y.sum() < len(y) else np.nan,
                     pct_tested_rule=100 * np.average(rr, weights=w), pct_tested_model=100 * np.average(tm, weights=w),
                     sens_rule=100 * np.sum(w * rr * y) / np.sum(w * y), sens_model=100 * np.sum(w * tm * y) / np.sum(w * y)))
sg = pd.DataFrame(rows); sg.to_csv(os.path.join(RES, "subgroups_validation.csv"), index=False)
json.dump(out, open(os.path.join(RES, "equation.json"), "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float)); print(sg.round(3).to_string())
