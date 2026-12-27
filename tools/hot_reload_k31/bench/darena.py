# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""darena.py PORT JSON: decode version of arena.py: stock, candidate, stock again on one live engine. JSON = {"code": [...], "base": [...], "batch": [1, 8, 32], "isl", "osl", "reps"}.
Prints one JSON line. The engines share the GPUs: everything after the dry run holds /tmp/tjt-decode.lock.
Speed: median ms per decode step, same forced real text in every arm. Output: logprobs of that text from the decode steps, against the reference."""

import fcntl
import json
import statistics as st
import sys
import urllib.error
import urllib.request

sys.argv, ARG = [sys.argv[0], sys.argv[1]], json.load(open(sys.argv[2]))
import dbench as db


def put(
    code, dry=False
):  # coverage host: no extra GPU operation per call, unlike the default
    b = json.dumps(
        {"spec": {"code": code}, "coverage": "host", "dry_run": dry}
    ).encode()
    r = urllib.request.Request(
        db.pb.U + "/v1/admin/engine",
        b,
        {"Content-Type": "application/json"},
        method="PUT",
    )
    try:
        return json.loads(urllib.request.urlopen(r, timeout=900).read())
    except urllib.error.HTTPError as e:
        return {"status": f"error {e.code}", "message": e.read().decode()[:3000]}
    except OSError as e:
        return {"status": "engine gone", "message": str(e)}


def merge(old, new):  # a change of the same target replaces the older one
    t = {(c["kind"], c["target"]) for c in new}
    return [c for c in old if (c["kind"], c["target"]) not in t] + new


base, B, reps = ARG.get("base", []), ARG.get("batch", [1, 8, 32]), ARG.get("reps", 3)
kw = {"isl": ARG.get("isl", db.ISL), "osl": ARG.get("osl", db.OSL)}


def lp():  # the first token comes from the prefill step
    return [
        x
        for b, seeds in ((1, (101, 102)), (min(8, max(B)), (103,)))
        for s in seeds
        for _, l in db.load(b, s, lp=True, **kw)[0]
        for x in l[1:]
    ]


def cmp(a, b):
    d = sorted(abs(x - y) for x, y in zip(a, b))
    n = len(d)
    return {
        "mean": round(sum(d) / n, 5),
        "p99": round(d[int(n * 0.99)], 4),
        "max": round(d[-1], 4),
        "nll_shift": round((sum(a) - sum(b)) / n, 5),
    }


bench = lambda: {b: db.measure(b, reps, start=11, **kw) for b in B}
med = lambda x: st.median(m for m, _ in x)


def out(r):
    print(json.dumps(r))
    sys.exit(0)


r = put(merge(base, ARG["code"]), dry=True)
if r["status"] != "prepared":
    out(
        {
            "status": r["status"],
            "error": "dry run: " + str(r.get("message") or r)[:3000],
        }
    )
lock = open("/tmp/tjt-decode.lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
r = put(base)
if r["status"] not in ("applied", "unchanged"):
    out({"status": r["status"], "error": "base: " + str(r)[:3000]})
a1, la, la2 = bench(), lp(), lp()
r = put(merge(base, ARG["code"]))
res = {"status": r["status"]}
if r["status"] != "applied":
    res["error"] = str(r.get("message") or r)[:3000]
    res["restore"] = put(base)["status"]
    out(res)
res["pause_s"] = round(r["timings"]["downtime"], 1)
err = None
try:
    c, lc = bench(), lp()
except Exception as e:
    err = f"candidate: {type(e).__name__}: {e}"[:3000]
res["restore"] = put(base)["status"]
if err or res["restore"] not in ("applied", "unchanged"):
    out({**res, "error": err or "restore failed"})
a2 = bench()
for b in B:
    sa, sc = med(a1[b] + a2[b]), med(c[b])
    d, n = (sc / sa - 1) * 100, abs(med(a1[b]) / med(a2[b]) - 1) * 100
    res[f"b{b}"] = {
        "base_ms": round(sa, 3),
        "cand_ms": round(sc, 3),
        "delta_pct": round(d, 2),
        "noise_pct": round(n, 2),
        "counted": abs(d) > max(2 * n, 0.5),
        "base_al": round(st.mean(a for _, a in a1[b] + a2[b]), 3),
        "cand_al": round(st.mean(a for _, a in c[b]), 3),
    }
g, bb = cmp(lc, la), cmp(la2, la)
res["logprob_vs_base"], res["base_vs_base"] = g, bb
put([])
res["gate"] = (
    "class A"
    if g["mean"] <= 1.2 * bb["mean"] and abs(g["nll_shift"]) <= 0.003
    else "not bit-identical"
)
out(res)
