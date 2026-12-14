"""mergecsv.py <new.csv> <target.csv>: replace target rows that share a dedup key with new rows, then append new rows."""
import csv, sys
KEY_ALL = ["gfx", "cu_num", "M", "N", "K", "q_dtype_w", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]
new = list(csv.DictReader(open(sys.argv[1])))
KEY = [k for k in KEY_ALL if k in csv.DictReader(open(sys.argv[2])).fieldnames]
keys = {tuple(r[k] for k in KEY) for r in new}
rd = csv.DictReader(open(sys.argv[2])); hdr = rd.fieldnames
old = [r for r in rd if tuple(r[k] for k in KEY) not in keys]
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=hdr); w.writeheader(); w.writerows(old); w.writerows({k: r.get(k, "") for k in hdr} for r in new)
print(f"mergecsv: {len(new)} rows, replaced {sum(1 for _ in [])}", file=sys.stderr)
