"""Round 5, step A: download the public NHANES 1999-2008 files (5 cycles) and their public linked mortality files
(follow-up to 31 Dec 2019), so that the frozen 2017-2020 model can be checked over 20 years of surveys.
Also lists the variables of every albumin file already on disk, to see which cycles hold a second urine sample.
Usage: python 16a_download_1999_2008.py <raw_dir>
Files: 1999-2000 (no suffix), 2001-02 (_B), 2003-04 (_C), 2005-06 (_D), 2007-08 (_E).
Albumin: LAB16 / L16_B / L16_C / ALB_CR_D / ALB_CR_E.  HbA1c: LAB10 / L10_B / L10_C / GHB_D / GHB_E."""
import os, sys, glob, urllib.request
import pandas as pd

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
MORT = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_{c}_MORT_2019_PUBLIC.dat"
COMMON = ["DEMO", "BPX", "BMX", "BPQ", "DIQ", "MCQ", "SMQ", "HUQ"]
CYCLES = {1999: ("", "LAB16", "LAB10"), 2001: ("_B", "L16_B", "L10_B"), 2003: ("_C", "L16_C", "L10_C"),
          2005: ("_D", "ALB_CR_D", "GHB_D"), 2007: ("_E", "ALB_CR_E", "GHB_E")}

def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "nhanes-research-download"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())

def main():
    raw = sys.argv[1]; os.makedirs(raw, exist_ok=True); bad = 0
    for year, (sfx, alb, ghb) in CYCLES.items():
        for name in [f"{n}{sfx}" for n in COMMON] + [alb, ghb]:
            dest = os.path.join(raw, f"{name}.xpt")
            try:
                if not os.path.exists(dest): fetch(BASE.format(year=year, name=name), dest)
                with open(dest, "rb") as f: ok = f.read(80).startswith(b"HEADER RECORD")
            except Exception as e:
                ok = False; print(f"{name}: download failed: {e}")
            print(f"{year} {name:10s} {os.path.getsize(dest) if os.path.exists(dest) else 0:>10,d} bytes  {'OK' if ok else 'NOT AN XPT FILE'}")
            if not ok:
                bad += 1
                if os.path.exists(dest): os.remove(dest)
    for c in ["1999_2000", "2001_2002", "2003_2004", "2005_2006", "2007_2008"]:
        dest = os.path.join(raw, f"NHANES_{c}_MORT_2019_PUBLIC.dat")
        try:
            if not os.path.exists(dest): fetch(MORT.format(c=c), dest)
            with open(dest) as f: lines = f.read().splitlines()
            ok = len(lines) > 1000 and all(len(l) >= 16 and l[:6].strip().isdigit() and l[14] in "123" for l in lines[:50])
            print(f"MORT {c} {len(lines):>8,d} lines  {'OK' if ok else 'UNEXPECTED FORMAT'}")
        except Exception as e:
            ok = False; print(f"MORT {c}: failed: {e}")
        if not ok: bad += 1
    print("\nAlbumin-file variables (second urine sample check):")
    for p in sorted(glob.glob(os.path.join(raw, "*ALB_CR*.xpt")) + glob.glob(os.path.join(raw, "*L16*.xpt")) + glob.glob(os.path.join(raw, "LAB16.xpt"))):
        cols = list(pd.read_sas(p, format="xport", chunksize=1).__next__().columns)
        print(f"  {os.path.basename(p):14s} {cols}")
    print(f"\nDONE, problems: {bad}")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
