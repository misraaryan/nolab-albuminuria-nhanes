"""Strengthening step: build extra temporal-validation cohorts from NHANES 2011-12 (_G), 2013-14 (_H), 2015-16 (_I)
with the same rules as 01, and extract HbA1c (LBXGH) for all five cycles.
Older cycles measured BP by auscultation (BPX: BPXSY1-3 / BPXDI1-3; diastolic 0 = not audible -> missing).
Usage: python -I 08a_build_older_cycles.py <raw_dir> <out_dir>"""
import sys, os, json
import numpy as np, pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
OLD = {"old_2011_2012": "_G", "old_2013_2014": "_H", "old_2015_2016": "_I"}
NEED = {"DEMO": ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "RIDEXPRG", "SDMVPSU", "SDMVSTRA", "WTMEC2YR"],
        "ALB_CR": ["SEQN", "URDACT"], "BPX": ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3"],
        "BMX": ["SEQN", "BMXBMI", "BMXWAIST"], "BPQ": ["SEQN", "BPQ020"], "DIQ": ["SEQN", "DIQ010"],
        "MCQ": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"], "SMQ": ["SEQN", "SMQ020", "SMQ040"], "HUQ": ["SEQN", "HUQ010"]}
def read(path):
    df = pd.read_sas(path, format="xport"); df.columns = [c.upper() for c in df.columns]
    assert df["SEQN"].is_unique, path; return df
def yn(s): return s.map({1: 1.0, 2: 0.0})
report = {}
for label, suf in OLD.items():
    tabs, log, bad = {}, {"files": {}}, False
    for name, cols in NEED.items():
        p = os.path.join(RAW, f"{name}{suf}.xpt"); df = read(p)
        miss = [c for c in cols if c not in df.columns]; log["files"][os.path.basename(p)] = {"rows": len(df), "missing_vars": miss}
        if miss: print(f"[{label}] {name}: MISSING {miss}. Available: {sorted(df.columns)}"); bad = True
        tabs[name] = df[[c for c in cols if c in df.columns]]
    if bad: report[label] = log; continue
    d = tabs["DEMO"]
    for n, df in tabs.items():
        if n != "DEMO": d = d.merge(df, on="SEQN", how="left")
    flow = [("all participants", len(d))]
    d = d[d.RIDAGEYR >= 20]; flow.append(("age >= 20", len(d)))
    d = d[d.RIDEXPRG != 1]; flow.append(("not pregnant", len(d)))
    d = d[d.WTMEC2YR > 1e-6]; flow.append(("examined", len(d)))
    d = d[d.URDACT.notna()]; flow.append(("UACR available", len(d)))
    x = pd.DataFrame({"SEQN": d.SEQN.values})
    x["albuminuria"] = (d.URDACT.values >= 30).astype(int); x["uacr"] = d.URDACT.values
    x["age"] = d.RIDAGEYR.values; x["male"] = (d.RIAGENDR.values == 1).astype(int)
    x["eth"] = d.RIDRETH3.map({1: "mexican", 2: "other_hisp", 3: "nh_white", 4: "nh_black", 6: "nh_asian", 7: "other"}).values
    x["educ"] = d.DMDEDUC2.map({1: 0, 2: 0, 3: 1, 4: 2, 5: 2}).values; x["pir"] = d.INDFMPIR.values
    x["bmi"] = d.BMXBMI.values; x["waist"] = d.BMXWAIST.values
    sy = d[["BPXSY1", "BPXSY2", "BPXSY3"]].where(lambda v: v > 0); di = d[["BPXDI1", "BPXDI2", "BPXDI3"]].where(lambda v: v > 0)
    x["sbp"] = sy.mean(axis=1).values; x["dbp"] = di.mean(axis=1).values
    x["sr_htn"] = yn(d.BPQ020).values; x["sr_dm"] = d.DIQ010.map({1: 1.0, 2: 0.0, 3: 0.0}).values
    x["borderline_dm"] = (d.DIQ010.values == 3).astype(int)
    x["chf"] = yn(d.MCQ160B).values; x["chd"] = yn(d.MCQ160C).values; x["mi"] = yn(d.MCQ160E).values; x["stroke"] = yn(d.MCQ160F).values
    x["cvd"] = x[["chf", "chd", "mi"]].max(axis=1, skipna=True)
    x["current_smoker"] = np.where(d.SMQ020.values == 2, 0.0, np.where(np.isin(d.SMQ040.values, [1, 2]), 1.0, np.where(d.SMQ040.values == 3, 0.0, np.nan)))
    x["self_health"] = d.HUQ010.where(d.HUQ010.isin([1, 2, 3, 4, 5])).values
    x["weight"] = d.WTMEC2YR.values; x["psu"] = d.SDMVPSU.values; x["strata"] = d.SDMVSTRA.values; x["cycle"] = label
    log.update(flow=flow, n=len(x), n_albuminuria=int(x.albuminuria.sum()), prev_weighted=float(np.average(x.albuminuria, weights=x.weight)),
               missing_pct=(x.isna().mean() * 100).round(2).to_dict())
    report[label] = log; x.to_csv(os.path.join(OUT, f"cohort_{label}.csv"), index=False)
# HbA1c for all five cycles
ghb = {"train_2017_2020": "P_GHB.xpt", "valid_2021_2023": "GHB_L.xpt", "old_2011_2012": "GHB_G.xpt", "old_2013_2014": "GHB_H.xpt", "old_2015_2016": "GHB_I.xpt"}
for label, f in ghb.items():
    g = read(os.path.join(RAW, f))
    if "LBXGH" not in g.columns: print(f"[{label}] GHB: MISSING LBXGH. Available: {sorted(g.columns)}"); continue
    g[["SEQN", "LBXGH"]].to_csv(os.path.join(OUT, f"ghb_{label}.csv"), index=False)
    report.setdefault("ghb", {})[label] = {"rows": len(g), "nonmissing": int(g.LBXGH.notna().sum())}
json.dump(report, open(os.path.join(OUT, "older_cycles_report.json"), "w"), indent=2, default=str)
print(json.dumps({k: (v if k == "ghb" else {kk: v.get(kk) for kk in ["flow", "n", "n_albuminuria", "prev_weighted"]}) for k, v in report.items()}, indent=2, default=str))
