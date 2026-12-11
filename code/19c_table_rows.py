"""Step 19c: full Table 2 rows (tested, sensitivity, specificity, PPV, tests per case, missed) for the strategies added
in script 19 (race-free models; best 3-item rule and the model at its development share). Reuses script 19's set-up.
Usage: python 19c_table_rows.py <data_dir> <results_dir> <raw_dir>"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "19_simple_rule_racefree_weights.py"), encoding="utf-8").read()
ns = {"__name__": "setup"}; exec(src[:src.index('out["validation_2021_2023"] = evaluate(va)')], ns)
va = ns["va"]; y = va.albuminuria.values; w = va.weight.values
def m(t):
    tp = np.sum(w * t * y); fp = np.sum(w * t * (1 - y)); fn = np.sum(w * (1 - t) * y); tn = np.sum(w * (1 - t) * (1 - y))
    return dict(pct_tested=100 * (tp + fp) / w.sum(), sensitivity=100 * tp / (tp + fn), specificity=100 * tn / (tn + fp),
                ppv=100 * tp / (tp + fp), tests_per_case=(tp + fp) / tp, pct_missed=100 * fn / (tp + fn))
rows = {k: m(va[c].values) for k, c in [("rule", "rule"), ("full", "flag_full"), ("no_race", "flag_no_race"),
        ("no_race_income", "flag_no_race_income"), ("best3_rule", "sr_best_k3"), ("model_at_best3_share", "msr_best_k3"),
        ("card_rule", "sr_reviewer"), ("model_at_card_rule_share", "msr_reviewer")]}
json.dump(rows, open(os.path.join(sys.argv[2], "table2_added_rows.json"), "w"), indent=2)
print(json.dumps(rows, indent=1))
