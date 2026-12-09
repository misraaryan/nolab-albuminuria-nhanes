"""Build (1) the NHANES 2009-2010 (_F) adult cohort with the same rules as 08a, keeping the second, first-morning
home urine sample (URDACT2), and (2) the public linked mortality file (follow-up to 31 Dec 2019) for 2009-2016.
2009-10 has RIDRETH1 only (no separate Asian group): code 5 ("other race incl. multiracial") -> "other".
Usage: python 11a_build_2009_and_mortality.py <raw_dir> <out_dir>"""
import sys, os, json
import numpy as np, pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
NEED = {"DEMO": ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "INDFMPIR", "RIDEXPRG", "SDMVPSU", "SDMVSTRA", "WTMEC2YR"],
        "ALB_CR": ["SEQN", "URDACT", "URDACT2"], "BPX": ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3"],
        "BMX": ["SEQN", "BMXBMI", "BMXWAIST"], "BPQ": ["SEQN", "BPQ020"], "DIQ": ["SEQN", "DIQ010"],
        "MCQ": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"], "SMQ": ["SEQN", "SMQ020", "SMQ040"], "HUQ": ["SEQN", "HUQ010"]}
def read(path):
    df = pd.read_sas(path, format="xport"); df.columns = [c.upper() for c in df.columns]
    assert df["SEQN"].is_unique, path; return df
def yn(s): return s.map({1: 1.0, 2: 0.0})
rep, tabs = {"files": {}}, {}
for name, cols in NEED.items():
    p = os.path.join(RAW, f"{name}_F.xpt"); df = read(p)
    miss = [c for c in cols if c not in df.columns]; rep["files"][os.path.basename(p)] = {"rows": len(df), "missing_vars": miss}
    if miss: sys.exit(f"{name}_F: MISSING {miss}. Available: {sorted(df.columns)}")
    tabs[name] = df[cols]
d = tabs["DEMO"]
for n, df in tabs.items():
    if n != "DEMO": d = d.merge(df, on="SEQN", how="left")
flow = [("all participants", len(d))]
d = d[d.RIDAGEYR >= 20]; flow.append(("age >= 20", len(d)))
d = d[d.RIDEXPRG != 1]; flow.append(("not pregnant", len(d)))
d = d[d.WTMEC2YR > 1e-6]; flow.append(("examined", len(d)))
d = d[d.URDACT.notna()]; flow.append(("UACR available", len(d)))
flow.append(("second home sample available", int(d.URDACT2.notna().sum())))
x = pd.DataFrame({"SEQN": d.SEQN.values})
x["albuminuria"] = (d.URDACT.values >= 30).astype(int); x["uacr"] = d.URDACT.values; x["uacr2"] = d.URDACT2.values
x["has_second"] = d.URDACT2.notna().astype(int).values
x["confirmed"] = np.where(d.URDACT2.notna(), ((d.URDACT >= 30) & (d.URDACT2 >= 30)).astype(float), np.nan)
x["age"] = d.RIDAGEYR.values; x["male"] = (d.RIAGENDR.values == 1).astype(int)
x["eth"] = d.RIDRETH1.map({1: "mexican", 2: "other_hisp", 3: "nh_white", 4: "nh_black", 5: "other"}).values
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
x["weight"] = d.WTMEC2YR.values; x["psu"] = d.SDMVPSU.values; x["strata"] = d.SDMVSTRA.values; x["cycle"] = "old_2009_2010"
x.to_csv(os.path.join(OUT, "cohort_old_2009_2010.csv"), index=False)
rep.update(flow=flow, n=len(x), n_albuminuria=int(x.albuminuria.sum()), n_confirmed=int(np.nansum(x.confirmed)),
           prev_weighted=float(np.average(x.albuminuria, weights=x.weight)))
# linked mortality (public-use 2019 LMF). SEQN = cols 1-6, ELIGSTAT = col 15, MORTSTAT = col 16, UCOD_LEADING = cols 17-19 (fixed);
# PERMTH_INT = cols 43-45, PERMTH_EXM = cols 46-48 (rows are trimmed of trailing blanks, so short rows are padded).
M = []
for c in ["2009_2010", "2011_2012", "2013_2014", "2015_2016"]:
    rows = []
    for l in open(os.path.join(RAW, f"NHANES_{c}_MORT_2019_PUBLIC.dat")).read().splitlines():
        if not l.strip(): continue
        l = l.ljust(48); el, ms = l[14:15].strip(), l[15:16].strip(); pi, pe = l[42:45].strip(), l[45:48].strip(); uc = l[16:19].strip()
        rows.append({"SEQN": int(l[:6]), "ELIGSTAT": float(el) if el.isdigit() else np.nan, "MORTSTAT": float(ms) if ms.isdigit() else np.nan,
                     "UCOD_LEADING": float(uc) if uc.isdigit() else np.nan,
                     "PERMTH_INT": float(pi) if pi.isdigit() else np.nan, "PERMTH_EXM": float(pe) if pe.isdigit() else np.nan})
    m = pd.DataFrame(rows); m["mort_cycle"] = c
    assert m.SEQN.is_unique and set(m.ELIGSTAT.dropna().unique()) <= {1, 2, 3}, c
    e = m[m.ELIGSTAT == 1]
    assert e.PERMTH_EXM.notna().mean() > 0.95 and e.MORTSTAT.isin([0, 1]).all(), (c, e.PERMTH_EXM.notna().mean())
    assert (e.PERMTH_INT >= e.PERMTH_EXM).mean() > 0.95, (c, "interview follow-up should be >= exam follow-up")
    rep[f"mort_{c}"] = {"rows": len(m), "eligible": len(e), "deaths": int((e.MORTSTAT == 1).sum()),
                        "median_fu_months": float(e.PERMTH_EXM.median()), "max_fu_months": float(e.PERMTH_EXM.max())}
    M.append(m)
pd.concat(M).to_csv(os.path.join(OUT, "mortality_2009_2016.csv"), index=False)
json.dump(rep, open(os.path.join(OUT, "build_2009_mortality_report.json"), "w"), indent=2, default=str)
print(json.dumps(rep, indent=2, default=str))
