"""Model vs best three-item rule at the rule's realised testing share (2021-2023).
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

va["r3"]=((va.sr_dm0==1)|(va.age>=65)|(va.sbp>=140)|(va.dbp>=90)).astype(int)
tr["r3"]=((tr.sr_dm0==1)|(tr.age>=65)|(tr.sbp>=140)|(tr.dbp>=90)).astype(int)
r3=va.r3.values
share_dev=np.average(tr.r3,weights=w_tr); tdev=thr_share(oof,w_tr,share_dev)
print("dev share rule",share_dev,"valid share rule",np.average(r3,weights=w_va),"sens rule",sens(y_va,r3,w_va))
print("model at dev-matched t: tested",100*np.sum(w_va*(pv>=tdev))/w_va.sum(),"sens",sens(y_va,(pv>=tdev).astype(int),w_va))
st=va.strata.values; ps=va.psu.values
groups={h:np.unique(ps[st==h]) for h in np.unique(st)}
idx={(h,p):np.where((st==h)&(ps==p))[0] for h,ids in groups.items() for p in ids}
def rw():
    mult=np.zeros(len(y_va))
    for h,ids in groups.items():
        n=len(ids)
        if n<2: mult[st==h]=1.0; continue
        dr=rng.choice(ids,n-1,replace=True)
        for p in ids: mult[idx[(h,p)]]=np.sum(dr==p)*n/(n-1)
    return w_va*mult
def stats(w):
    sh=np.sum(w*r3)/w.sum(); t=thr_share(pv,w,sh)
    sm=sens(y_va,(pv>=t).astype(int),w); sr=sens(y_va,r3,w)
    return dict(share=100*sh,sens_rule=sr,sens_model=sm,gain=sm-sr,tested_model=100*np.sum(w*(pv>=t))/w.sum())
pt=stats(w_va); rec=pd.DataFrame([stats(rw()) for _ in range(1000)])
print(pt); print({c:np.percentile(rec[c],[2.5,97.5]).round(2).tolist() for c in rec})
import json; json.dump(dict(point=pt,ci95={c:np.percentile(rec[c],[2.5,97.5]).round(3).tolist() for c in rec},B=1000),open(os.path.join(RES,"best3_realised_share.json"),"w"),indent=2,default=float)
