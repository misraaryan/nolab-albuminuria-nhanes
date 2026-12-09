"""Round 5, step B: build NHANES 1999-2000 ... 2007-2008 adult cohorts with the same rules as 08a/11a, and read the
public linked mortality files (follow-up to 31 Dec 2019) for 1999-2008.
UACR is computed as albumin (ug/mL) / creatinine (mg/dL) x 100 (mg/g). Urine creatinine changed method in 2007
(Roche ModP enzymatic); following the NHANES 2007-08 ALB_CR_E documentation, pre-2007 creatinine is adjusted:
  X<75: [1.02*sqrt(X)-0.36]^2 ; 75<=X<250: [1.05*sqrt(X)-0.74]^2 ; X>=250: [1.01*sqrt(X)-0.10]^2.
The unadjusted UACR is kept as uacr_unadj for a sensitivity check.
1999-2010 have RIDRETH1 only (no separate Asian group): code 5 -> "other".
Usage: python 16b_build_1999_2008.py <raw_dir> <out_dir>"""
import sys, os, json
import numpy as np, pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
CYC = {"old_1999_2000": ("", "LAB16", "LAB10", True), "old_2001_2002": ("_B", "L16_B", "L10_B", True),
       "old_2003_2004": ("_C", "L16_C", "L10_C", True), "old_2005_2006": ("_D", "ALB_CR_D", "GHB_D", True),
       "old_2007_2008": ("_E", "ALB_CR_E", "GHB_E", False)}
NEED = {"DEMO": ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "INDFMPIR", "RIDEXPRG", "SDMVPSU", "SDMVSTRA", "WTMEC2YR"],
        "BPX": ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3"],
        "BMX": ["SEQN", "BMXBMI", "BMXWAIST"], "BPQ": ["SEQN", "BPQ020"], "DIQ": ["SEQN", "DIQ010"],
        "MCQ": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"], "SMQ": ["SEQN", "SMQ020", "SMQ040"], "HUQ": ["SEQN", "HUQ010"]}
def read(path):
    df = pd.read_sas(path, format="xport", encoding=None); df.columns = [c.upper() for c in df.columns]
    assert df["SEQN"].is_unique, path; return df
def yn(s): return s.map({1: 1.0, 2: 0.0})
def adj_cr(x):
    x = np.asarray(x, float)
    return np.where(x < 75, (1.02 * np.sqrt(x) - 0.36) ** 2, np.where(x < 250, (1.05 * np.sqrt(x) - 0.74) ** 2, (1.01 * np.sqrt(x) - 0.10) ** 2))
rep = {}
for label, (sfx, alb, ghb, pre2007) in CYC.items():
    tabs, log = {}, {"files": {}}
    for name, cols in NEED.items():
        p = os.path.join(RAW, f"{name}{sfx}.xpt"); df = read(p)
        miss = [c for c in cols if c not in df.columns]; log["files"][os.path.basename(p)] = {"rows": len(df), "missing_vars": miss}
        if miss: sys.exit(f"[{label}] {name}{sfx}: MISSING {miss}. Available: {sorted(df.columns)}")
        tabs[name] = df[cols]
    a = read(os.path.join(RAW, f"{alb}.xpt"))
    for c in ["URXUMA", "URXUCR"]:
        if c not in a.columns: sys.exit(f"[{label}] {alb}: MISSING {c}. Available: {sorted(a.columns)}")
    log["albumin_file_vars"] = sorted(a.columns)
    a = a[["SEQN", "URXUMA", "URXUCR"] + (["URDACT"] if "URDACT" in a.columns else [])].copy()
    cr = adj_cr(a.URXUCR) if pre2007 else a.URXUCR.values
    a["uacr"] = np.where((a.URXUCR > 0) & a.URXUMA.notna(), a.URXUMA / cr * 100, np.nan)
    a["uacr_unadj"] = np.where((a.URXUCR > 0) & a.URXUMA.notna(), a.URXUMA / a.URXUCR * 100, np.nan)
    if "URDACT" in a.columns:
        k = a.URDACT.notna() & a.uacr_unadj.notna()
        log["max_abs_diff_vs_URDACT"] = float(np.max(np.abs(a.uacr_unadj[k] - a.URDACT[k]))) if k.any() else None
    d = tabs["DEMO"]
    for n, df in tabs.items():
        if n != "DEMO": d = d.merge(df, on="SEQN", how="left")
    d = d.merge(a[["SEQN", "uacr", "uacr_unadj"]], on="SEQN", how="left")
    g = read(os.path.join(RAW, f"{ghb}.xpt"))
    d = d.merge(g[["SEQN", "LBXGH"]], on="SEQN", how="left") if "LBXGH" in g.columns else d.assign(LBXGH=np.nan)
    flow = [("all participants", len(d))]
    d = d[d.RIDAGEYR >= 20]; flow.append(("age >= 20", len(d)))
    d = d[d.RIDEXPRG != 1]; flow.append(("not pregnant", len(d)))
    d = d[d.WTMEC2YR > 1e-6]; flow.append(("examined", len(d)))
    d = d[d.uacr.notna()]; flow.append(("UACR available", len(d)))
    x = pd.DataFrame({"SEQN": d.SEQN.values})
    x["albuminuria"] = (d.uacr.values >= 30).astype(int); x["uacr"] = d.uacr.values
    x["albuminuria_unadj"] = (d.uacr_unadj.values >= 30).astype(int)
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
    x["hba1c"] = d.LBXGH.values
    x["weight"] = d.WTMEC2YR.values; x["psu"] = d.SDMVPSU.values; x["strata"] = d.SDMVSTRA.values; x["cycle"] = label
    x.to_csv(os.path.join(OUT, f"cohort_{label}.csv"), index=False)
    log.update(flow=flow, n=len(x), n_albuminuria=int(x.albuminuria.sum()), prev_weighted=float(np.average(x.albuminuria, weights=x.weight)),
               prev_weighted_unadj=float(np.average(x.albuminuria_unadj, weights=x.weight)),
               missing_pct=(x.isna().mean() * 100).round(2)[lambda s: s > 0].to_dict())
    rep[label] = log
# linked mortality 1999-2008 (same fixed-column reader as 11a)
M = []
for c in ["1999_2000", "2001_2002", "2003_2004", "2005_2006", "2007_2008"]:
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
    assert e.PERMTH_EXM.notna().mean() > 0.85 and e.MORTSTAT.isin([0, 1]).all(), (c, e.PERMTH_EXM.notna().mean())
    both = e.PERMTH_INT.notna() & e.PERMTH_EXM.notna()  # 1999-2008: 5-9% interviewed but not examined (no exam follow-up)
    assert (e.PERMTH_INT[both] >= e.PERMTH_EXM[both]).mean() > 0.95, (c, "interview follow-up should be >= exam follow-up")
    rep[f"mort_{c}"] = {"rows": len(m), "eligible": len(e), "deaths": int((e.MORTSTAT == 1).sum()),
                        "no_exam_followup": int(e.PERMTH_EXM.isna().sum()), "median_fu_months": float(e.PERMTH_EXM.median()), "max_fu_months": float(e.PERMTH_EXM.max())}
    M.append(m)
pd.concat(M).to_csv(os.path.join(OUT, "mortality_1999_2008.csv"), index=False)
json.dump(rep, open(os.path.join(OUT, "build_1999_2008_report.json"), "w"), indent=2, default=str)
print(json.dumps({k: {kk: v.get(kk) for kk in ["flow", "n", "n_albuminuria", "prev_weighted", "prev_weighted_unadj", "max_abs_diff_vs_URDACT",
                                                "eligible", "deaths", "median_fu_months"] if kk in v} for k, v in rep.items()}, indent=2, default=str))
