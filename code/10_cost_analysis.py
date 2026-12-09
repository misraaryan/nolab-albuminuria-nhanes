"""Testing-stage cost analysis: cost of UACR tests per albuminuria case found, guideline rule vs model.

Uses only published unit costs (no invented figures):
  US: UACR test $49 (range $36-64), 2021 USD, Cusick et al., Ann Intern Med 2023 (Table 1).
  India: urine ACR Rs 129 (non-NABH) / Rs 152 (NABH), CGHS Tier-I rate list, effective 13 Oct 2025.
Only the test itself is costed: visits, confirmation tests and treatment are out of scope.
Reads results/strengthen.json and results/design_bootstrap_hybrid.json; writes results/cost_analysis.json.
"""
import json, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results"
s = json.load(open(os.path.join(R, "strengthen.json")))["test_sets"]["valid_2021_2023"]
h = json.load(open(os.path.join(R, "design_bootstrap_hybrid.json")))["hybrid_rule_plus_model"]
COST = {"us_usd": 49.0, "us_usd_low": 36.0, "us_usd_high": 64.0, "india_inr_nonnabh": 129.0, "india_inr_nabh": 152.0}

def per_case(ppv):
    t = 100.0 / ppv  # tests per case found
    return {"tests_per_case": t, **{f"cost_per_case_{k}": t * v for k, v in COST.items()}}

out = {"unit_costs": COST, "per_strategy": {"rule": {"ppv": s["rule"]["ppv"], **per_case(s["rule"]["ppv"])}}}
for k, m in s["strategies_same_share_as_rule"].items():
    out["per_strategy"][k] = {"ppv": m["ppv"], **per_case(m["ppv"])}
r, f = out["per_strategy"]["rule"], out["per_strategy"]["full"]
out["model_vs_rule_cost_per_case_saving_pct"] = 100 * (1 - f["tests_per_case"] / r["tests_per_case"])

u = s["us_projection_millions"]
tests_saved = u["tests_rule"] - u["tests_model"]
out["us_projection"] = {
    "tests_saved_millions": tests_saved,
    "extra_cases_millions": u["extra_cases_found"],
    "test_cost_rule_billion_usd": u["tests_rule"] * COST["us_usd"] / 1000,
    "test_cost_model_billion_usd": u["tests_model"] * COST["us_usd"] / 1000,
    "test_cost_saved_million_usd": tests_saved * COST["us_usd"],
    "test_cost_saved_million_usd_low": tests_saved * COST["us_usd_low"],
    "test_cost_saved_million_usd_high": tests_saved * COST["us_usd_high"],
    "note": "model dominates the rule at the testing stage: more cases found with fewer tests",
}
out["hybrid_incremental"] = [
    {"extra_share_target": x["extra_share_target"], "ppv_among_added": x["ppv_among_added"],
     **{("incr_" + k): v for k, v in per_case(x["ppv_among_added"]).items()}} for x in h]
json.dump(out, open(os.path.join(R, "cost_analysis.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
