"""Final check: every number with a decimal point in main.tex must match a value in results/ (rounded)."""
import re, json, sys, os, pandas as pd, numpy as np
R, TEX = sys.argv[1], sys.argv[2]
vals = set()
def add(v):
    try: v = float(v)
    except: return
    for x in (v, 100 * v, -v):
        for d in (0, 1, 2, 3, 4): vals.add(round(x, d))
def walk(o):
    if isinstance(o, dict): [walk(v) for v in o.values()]
    elif isinstance(o, list): [walk(v) for v in o]
    else: add(o)
for f in os.listdir(R):
    p = os.path.join(R, f)
    if f.endswith(".json"): walk(json.load(open(p)))
    elif f.endswith(".csv"):
        df = pd.read_csv(p); [add(v) for v in df.select_dtypes("number").values.ravel()]
        [add(v) for c in df.columns for v in pd.to_numeric(df[c], errors="coerce").dropna()]
# derived values used in text
d = json.load(open(os.path.join(R, "design_bootstrap_hybrid.json")))
for h in d["hybrid_rule_plus_model"]: add(100 - h["sensitivity"]); add(h["pct_tested"] - 35.22310556654375)
for x in [73.24501308509208 - 68.04226028459713, 78.38140328093074 - 74.39422700032958, 0.7670500349543987 - 0.7236592074338368,
          84.29916135286065 - 75.68534142919027, 78.56023530068606 - 73.44940290602099, 68.23608617262404 - 62.94670997692743,
          62.230842403154355 - 58.32901051104161, 69.67274493556772 - 65.91737973542821, 0.14124362399805684]: add(x)
# derived values from 08b_strengthen (gains = strategy minus rule sensitivity, per test set and subgroup)
_sp = os.path.join(R, "strengthen.json")
if os.path.exists(_sp):
    _s = json.load(open(_sp))
    for _t in _s["test_sets"].values():
        for _m in _t["strategies_same_share_as_rule"].values(): add(_m["sens"] - _t["rule"]["sens"]); add(100 - _m["sens"])
        add(100 - _t["rule"]["sens"])
        if "rule_lab" in _t:
            add(_t["full_same_share_as_rule_lab"]["sens"] - _t["rule_lab"]["sens"]); add(100 - _t["full_same_share_as_rule_lab"]["sens"]); add(100 - _t["rule_lab"]["sens"])
        for _g in _t.get("subgroups", {}).values(): add(_g["sens_model"] - _g["sens_rule"])
        for _k, _v in _t["auc_w"].items(): add(_t["auc_w"]["full"] - _v)
        u = _t.get("us_projection_millions")
        if u: add(u["tests_rule"] - u["tests_model"])
txt = open(TEX).read()
body = re.sub(r"(?<!\\)%.*", "", txt)  # only unescaped % starts a comment (fixed 11 Dec: \\% was cutting lines short)
nums = re.findall(r"(?<![\w.])-?\d+\.\d+", body)
bad = sorted({n for n in nums if float(n) not in vals and abs(float(n)) not in vals})
print(f"{len(nums)} decimal numbers checked; {len(bad)} not traced:", bad)
