"""Step 4: build analytic cohorts from NHANES 2017-Mar2020 (P_) and Aug2021-Aug2023 (_L).
Usage: python -I 01_build_cohort.py <raw_dir> <out_dir>
Fails loudly if any expected variable is missing so nothing is silently dropped."""
import sys, os, json
import numpy as np, pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

CYCLES = {
    "train_2017_2020": dict(sfx=("P_", ""), weight="WTMECPRP"),
    "valid_2021_2023": dict(sfx=("", "_L"), weight="WTMEC2YR"),
}
NEED = {
    "DEMO": ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "RIDEXPRG", "SDMVPSU", "SDMVSTRA"],
    "ALB_CR": ["SEQN", "URDACT"],
    "BPXO": ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
    "BMX": ["SEQN", "BMXBMI", "BMXWAIST"],
    "BPQ": ["SEQN", "BPQ020"],
    "DIQ": ["SEQN", "DIQ010"],
    "MCQ": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"],
    "SMQ": ["SEQN", "SMQ020", "SMQ040"],
    "HUQ": ["SEQN", "HUQ010"],  # self-rated health; HSD010 is not in these cycles
    "KIQ_U": ["SEQN", "KIQ022"],
}

def read(name, pre, suf):
    path = os.path.join(RAW, f"{pre}{name}{suf}.xpt")
    df = pd.read_sas(path, format="xport")
    df.columns = [c.upper() for c in df.columns]
    assert df["SEQN"].is_unique, f"duplicate SEQN in {path}"
    return df, path

def yn(s):  # NHANES 1=yes 2=no, 7/9 refused/don't know -> NaN
    return s.map({1: 1.0, 2: 0.0})

report = {}
for label, cfg in CYCLES.items():
    pre, suf = cfg["sfx"]
    log = {"files": {}}
    tabs = {}
    for name, cols in NEED.items():
        df, path = read(name, pre, suf)
        want = cols + ([cfg["weight"]] if name == "DEMO" else [])
        miss = [c for c in want if c not in df.columns]
        log["files"][os.path.basename(path)] = {"rows": len(df), "missing_vars": miss}
        if miss:
            print(f"[{label}] {name}: MISSING {miss}. Available: {sorted(df.columns)}")
        tabs[name] = df[[c for c in want if c in df.columns]]
    if any(v["missing_vars"] for v in log["files"].values()):
        report[label] = log; continue

    d = tabs["DEMO"]
    for name, df in tabs.items():
        if name != "DEMO":
            d = d.merge(df, on="SEQN", how="left")
    flow = [("all participants", len(d))]
    d = d[d.RIDAGEYR >= 20]; flow.append(("age >= 20", len(d)))
    d = d[d.RIDEXPRG != 1]; flow.append(("not pregnant", len(d)))
    d = d[d[cfg["weight"]] > 1e-6]; flow.append(("examined (MEC weight > 0)", len(d)))  # read_sas stores XPORT zero as ~5.4e-79
    d = d[d.URDACT.notna()]; flow.append(("UACR available", len(d)))

    x = pd.DataFrame({"SEQN": d.SEQN.values})
    x["albuminuria"] = (d.URDACT.values >= 30).astype(int)
    x["uacr"] = d.URDACT.values
    x["age"] = d.RIDAGEYR.values
    x["male"] = (d.RIAGENDR.values == 1).astype(int)
    eth = d.RIDRETH3.map({1: "mexican", 2: "other_hisp", 3: "nh_white", 4: "nh_black", 6: "nh_asian", 7: "other"})
    x["eth"] = eth.values
    x["educ"] = d.DMDEDUC2.map({1: 0, 2: 0, 3: 1, 4: 2, 5: 2}).values  # <HS, HS, >HS
    x["pir"] = d.INDFMPIR.values
    x["bmi"] = d.BMXBMI.values
    x["waist"] = d.BMXWAIST.values
    x["sbp"] = d[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1).values
    x["dbp"] = d[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1).values
    x["sr_htn"] = yn(d.BPQ020).values
    x["sr_dm"] = d.DIQ010.map({1: 1.0, 2: 0.0, 3: 0.0}).values  # borderline counted as no diabetes
    x["borderline_dm"] = (d.DIQ010.values == 3).astype(int)
    x["chf"] = yn(d.MCQ160B).values
    x["chd"] = yn(d.MCQ160C).values
    x["mi"] = yn(d.MCQ160E).values
    x["stroke"] = yn(d.MCQ160F).values
    x["cvd"] = x[["chf", "chd", "mi"]].max(axis=1, skipna=True)
    x["current_smoker"] = np.where(d.SMQ020.values == 2, 0.0,
                           np.where(np.isin(d.SMQ040.values, [1, 2]), 1.0,
                           np.where(d.SMQ040.values == 3, 0.0, np.nan)))
    x["self_health"] = d.HUQ010.where(d.HUQ010.isin([1, 2, 3, 4, 5])).values
    x["sr_kidney"] = yn(d.KIQ022).values
    x["weight"] = d[cfg["weight"]].values
    x["psu"] = d.SDMVPSU.values; x["strata"] = d.SDMVSTRA.values
    x["cycle"] = label

    log["flow"] = flow
    log["n"] = len(x)
    log["n_albuminuria"] = int(x.albuminuria.sum())
    log["prev_unweighted"] = float(x.albuminuria.mean())
    log["prev_weighted"] = float(np.average(x.albuminuria, weights=x.weight))
    log["missing_pct"] = (x.isna().mean() * 100).round(2).to_dict()
    report[label] = log
    x.to_csv(os.path.join(OUT, f"cohort_{label}.csv"), index=False)

json.dump(report, open(os.path.join(OUT, "cohort_report.json"), "w"), indent=2, default=str)
print(json.dumps({k: {kk: v.get(kk) for kk in ["flow", "n", "n_albuminuria", "prev_unweighted", "prev_weighted"]} for k, v in report.items()}, indent=2, default=str))
