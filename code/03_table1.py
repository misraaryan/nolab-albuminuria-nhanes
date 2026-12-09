"""Table 1: survey-weighted characteristics by cycle and albuminuria status.
Usage: python -I 03_table1.py <data_dir> <results_dir>"""
import sys, os, numpy as np, pandas as pd
DATA, RES = sys.argv[1:3]; os.makedirs(RES, exist_ok=True)
rows = []
for lab in ["train_2017_2020", "valid_2021_2023"]:
    d = pd.read_csv(os.path.join(DATA, f"cohort_{lab}.csv"))
    d["rule"] = ((d.sr_dm.fillna(0) == 1) | (d.sr_htn.fillna(0) == 1)).astype(int)
    for grp, g in [("all", d), ("albuminuria", d[d.albuminuria == 1]), ("no_albuminuria", d[d.albuminuria == 0])]:
        w = g.weight
        def wm(c): m = g[c].notna(); return np.average(g[c][m], weights=w[m])
        def wsd(c):
            m = g[c].notna(); mu = wm(c); return np.sqrt(np.average((g[c][m] - mu) ** 2, weights=w[m]))
        r = {"cycle": lab, "group": grp, "n_unweighted": len(g)}
        for c in ["age", "bmi", "waist", "sbp", "dbp", "pir"]:
            r[f"{c}_mean"] = round(wm(c), 1); r[f"{c}_sd"] = round(wsd(c), 1)
        for c in ["male", "sr_dm", "sr_htn", "rule", "cvd", "stroke", "current_smoker", "albuminuria"]:
            r[f"{c}_pct"] = round(100 * wm(c), 1)
        for e in ["mexican", "other_hisp", "nh_white", "nh_black", "nh_asian", "other"]:
            r[f"eth_{e}_pct"] = round(100 * np.average(g.eth == e, weights=w), 1)
        r["self_health_fair_poor_pct"] = round(100 * np.average(g.self_health.isin([4, 5]), weights=w), 1)
        r["uacr_median_unweighted"] = round(g.uacr.median(), 1)
        rows.append(r)
t = pd.DataFrame(rows).set_index(["cycle", "group"]).T
t.to_csv(os.path.join(RES, "table1_weighted.csv")); print(t.to_string())
