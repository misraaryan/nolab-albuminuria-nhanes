"""Step 0: download the public NHANES XPT files used by this project from the CDC.
Usage: python 00_download_nhanes.py <raw_dir> [--older]
  default : 2017-Mar 2020 (P_ files) and Aug 2021-Aug 2023 (_L files), needed by 01-07 and 09
  --older : also 2011-12 (_G), 2013-14 (_H), 2015-16 (_I) and HbA1c files, needed by 08a/08b
  --extra : also 2009-10 (_F, which has a second home urine sample) and the public linked mortality files
            (follow-up to 31 Dec 2019) for 2009-2016, needed by 11
Each file is checked to start with the SAS transport header. Raw data are NOT stored in this repository."""
import os, sys, urllib.request

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
MAIN = ["DEMO", "ALB_CR", "BPXO", "BMX", "BPQ", "DIQ", "MCQ", "SMQ", "HUQ", "KIQ_U", "GHB"]
OLDER = ["DEMO", "ALB_CR", "BPX", "BMX", "BPQ", "DIQ", "MCQ", "SMQ", "HUQ", "GHB"]

MORT = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_{c}_MORT_2019_PUBLIC.dat"
MORT_CYCLES = ["2009_2010", "2011_2012", "2013_2014", "2015_2016"]

def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "nhanes-research-download"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        f.write(r.read())

def files(older, extra=False):
    out = [(2017, f"P_{n}") for n in MAIN] + [(2021, f"{n}_L") for n in MAIN]
    if older:
        for year, sfx in [(2011, "G"), (2013, "H"), (2015, "I")]:
            out += [(year, f"{n}_{sfx}") for n in OLDER]
    if extra:
        out += [(2009, f"{n}_F") for n in OLDER] + [(2021, "BIOPRO_L")]
    return out

def main():
    raw = sys.argv[1]; extra = "--extra" in sys.argv; older = "--older" in sys.argv or extra
    os.makedirs(raw, exist_ok=True)
    for year, name in files(older, extra):
        dest = os.path.join(raw, f"{name}.xpt")
        if not os.path.exists(dest):
            fetch(BASE.format(year=year, name=name), dest)
        with open(dest, "rb") as f:
            ok = f.read(80).startswith(b"HEADER RECORD")
        print(f"{name:10s} {os.path.getsize(dest):>10,d} bytes  {'OK' if ok else 'NOT AN XPT FILE - check the URL'}")
        if not ok: sys.exit(1)
    if extra:
        for c in MORT_CYCLES:
            dest = os.path.join(raw, f"NHANES_{c}_MORT_2019_PUBLIC.dat")
            if not os.path.exists(dest): fetch(MORT.format(c=c), dest)
            with open(dest) as f: lines = f.read().splitlines()
            ok = len(lines) > 1000 and all(len(l) >= 16 and l[:6].strip().isdigit() and l[14] in "123" for l in lines[:50])
            print(f"MORT {c} {len(lines):>8,d} lines  {'OK' if ok else 'UNEXPECTED FORMAT'}")
            if not ok: sys.exit(1)

if __name__ == "__main__":
    main()
