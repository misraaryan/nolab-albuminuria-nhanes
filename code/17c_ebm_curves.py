"""Step 17c: EBM curves for Fig. 1. Refits the EBM exactly as in step 17 (same inputs, preprocessing and settings, fitted on
all 2017-2020 development data), checks that its 2021-2023 AUC equals the value stored by step 17, and adds its
budget-yield frontier and decile calibration to results/benchmark_reclass_asian.json (keys D_frontier_2021_2023.ebm and
calibration_deciles_2021_2023). No threshold or reported estimate changes.
Usage: python 17c_ebm_curves.py <data_dir> <results_dir>"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score
from interpret.glassbox import ExplainableBoostingClassifier

DATA, RES = sys.argv[1:3]; SEED = 2026

def prep(d):  # identical to step 17 (only the columns the models use)
    d = d.copy(); d["age2"] = (d.age - 50) ** 2 / 100
    return d

NUM = ["age", "age2", "bmi", "waist", "sbp", "dbp", "pir"]
BIN = ["male", "sr_htn", "sr_dm", "borderline_dm", "cvd", "stroke", "current_smoker"]
CAT = ["eth", "educ", "self_health"]; F = NUM + BIN + CAT
cast = {"educ": "float", "self_health": "float"}
def pre():
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CAT)])

tr = prep(pd.read_csv(os.path.join(DATA, "cohort_train_2017_2020.csv")))
va = prep(pd.read_csv(os.path.join(DATA, "cohort_valid_2021_2023.csv")))
pl = Pipeline([("pre", pre()), ("clf", ExplainableBoostingClassifier(random_state=SEED, n_jobs=4))])
pl.fit(tr[F].astype(cast), tr.albuminuria.values)
p = pl.predict_proba(va[F].astype(cast))[:, 1]; y, w = va.albuminuria.values, va.weight.values

path = os.path.join(RES, "benchmark_reclass_asian.json"); J = json.load(open(path))
auc = float(roc_auc_score(y, p, sample_weight=w)); ref = J["C_benchmark_2021_2023"]["ebm"]["auc_w"]
print("EBM AUC", auc, "stored", ref); assert abs(auc - ref) < 1e-6

grid = np.round(np.arange(0.0, 1.0001, 0.005), 3)
o = np.argsort(-p); cw = np.cumsum(w[o]) / w.sum(); cy = np.cumsum((w * y)[o]) / np.sum(w * y)
J["D_frontier_2021_2023"]["ebm"] = (100 * np.interp(grid, np.r_[0, cw], np.r_[0, cy])).round(3).tolist()
q = pd.qcut(p, 10, labels=False, duplicates="drop")
J["calibration_deciles_2021_2023"] = {"ebm": [[float(np.average(p[q == i], weights=w[q == i])), float(np.average(y[q == i], weights=w[q == i])),
                                               int((q == i).sum())] for i in np.unique(q)]}
json.dump(J, open(path, "w"), indent=2, default=float)
print("added EBM frontier and calibration")
