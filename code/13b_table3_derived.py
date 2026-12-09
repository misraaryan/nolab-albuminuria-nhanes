"""Fill Table 3 blanks: specificity and tests per case from share tested (T), sensitivity (S) and weighted prevalence (P),
all 2021-2023 survey-weighted: TP = P*S/100, FP = T - TP, spec = 100*(1 - FP/(100-P)), tests/case = T/TP.
Usage: python 13b_table3_derived.py <results_dir>"""
import json, os, sys
R = sys.argv[1]
s = json.load(open(os.path.join(R, "strengthen.json")))["test_sets"]["valid_2021_2023"]
h = json.load(open(os.path.join(R, "design_bootstrap_hybrid.json")))["hybrid_rule_plus_model"]
e = json.load(open(os.path.join(R, "expanded_rule_missing.json")))["expanded_rules_point"]
P = s["prev_w"]
rows = {"rule_lab": s["rule_lab"], "model_vs_rule_lab": s["full_same_share_as_rule_lab"],
        "questionnaire": s["strategies_same_share_as_rule"]["questionnaire"], "points": s["strategies_same_share_as_rule"]["points"]}
rows.update({f"hybrid_{int(x['extra_share_target'])}": dict(pct_tested=x["pct_tested"], sens=x["sensitivity"]) for x in h})
for k, v in e.items():
    rows[f"{k}_rule"] = dict(pct_tested=v["rule_pct_tested"], sens=v["rule_sens"])
    rows[f"{k}_model"] = dict(pct_tested=v["model_pct_tested"], sens=v["model_sens"])
out = {}
for k, v in rows.items():
    T, S = v["pct_tested"], v["sens"]; tp = P * S / 100; fp = T - tp
    out[k] = dict(pct_tested=T, sens=S, spec=100 * (1 - fp / (100 - P)), ppv=100 * tp / T, tests_per_case=T / tp, missed=100 - S)
json.dump(out, open(os.path.join(R, "table3_derived.json"), "w"), indent=2)
for k, v in out.items(): print(k, {a: round(b, 1) for a, b in v.items()})
