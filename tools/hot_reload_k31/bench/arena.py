# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""arena.py PORT JSON: stock, candidate, stock again on one live engine. JSON = {"code": [...], "base": [...]}. Prints one JSON line.
Speed: median prefill time of real text, paired against the stock runs around it. Output: prompt logprobs against the reference."""

import importlib.util
import json
import os
import statistics as st
import sys
import time
import urllib.error
import urllib.request

sys.argv, ARG = [sys.argv[0], sys.argv[1]], json.load(open(sys.argv[2]))
s = importlib.util.spec_from_file_location(
    "pbench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pbench.py")
)
pb = importlib.util.module_from_spec(s)
s.loader.exec_module(pb)


def put(code):
    r = urllib.request.Request(
        pb.U + "/v1/admin/engine",
        json.dumps({"spec": {"code": code}, "coverage": "host"}).encode(),
        {"Content-Type": "application/json"},
        method="PUT",
    )
    try:
        return json.loads(urllib.request.urlopen(r, timeout=900).read())
    except urllib.error.HTTPError as e:
        return {"status": f"error {e.code}", "message": e.read().decode()[:3000]}


def lp(isl=3000):
    T = pb.tokens()
    out = []
    for k in range(0, 400000, 50000):
        pb.call("/reset_prefix_cache", {})
        p = T[k : k + isl]
        c = pb.call(
            "/v1/completions",
            {
                "model": pb.M,
                "prompt": p,
                "max_tokens": 1,
                "temperature": 0,
                "prompt_logprobs": 1,
            },
        )["choices"][0]["prompt_logprobs"]
        out += [d[str(t)]["logprob"] for d, t in zip(c[1:], p[1:])]
    return out


def cmp(a, b):
    d = sorted(abs(x - y) for x, y in zip(a, b))
    n = len(d)
    return {
        "mean": round(sum(d) / n, 5),
        "p99": round(d[int(n * 0.99)], 4),
        "max": round(d[-1], 4),
        "nll_shift": round((sum(a) - sum(b)) / n, 5),
    }


def merge(old, new):  # a change of the same target replaces the older one
    t = {(c["kind"], c["target"]) for c in new}
    return [c for c in old if (c["kind"], c["target"]) not in t] + new


base, ISL = ARG.get("base", []), ARG.get("isl", [8192, 32768])
reps = ARG.get("reps", 5)


def queued(k):
    """16 real texts of 24K tokens, 8 at a time: the time per 8K tokens with a full queue, the number that counts for a loaded server."""
    from concurrent.futures import ThreadPoolExecutor as TP

    T = pb.tokens()
    out = []
    for r in range(3):
        P = [
            [1000 + (int(time.time() * 1000) + i) % 90000]
            + T[(k + i * 50021 + r * 911) % 800000 :][:24575]
            for i in range(16)
        ]
        t = time.perf_counter()
        with TP(8) as ex:
            list(
                ex.map(
                    lambda p: pb.call(
                        "/v1/completions",
                        {"model": pb.M, "prompt": p, "max_tokens": 1, "temperature": 0},
                    ),
                    P,
                )
            )
        out.append((time.perf_counter() - t) * 1e3 / 48)
    return out


bench = lambda k: {
    n: queued(k) if n == 393216 else pb.measure(n, reps, start=k) for n in ISL
}
res = {}
r = put(base)
if r["status"] not in ("applied", "unchanged"):
    print(json.dumps({"error": "base: " + str(r)}))
    sys.exit(1)
a1, la = bench(11), lp()
la2 = lp()
r = put(merge(base, ARG["code"]))
res["status"] = r["status"]
if r["status"] != "applied":
    res["error"] = r.get("message") or str(r)[:3000]
    put([])
    print(json.dumps(res))
    sys.exit(0)
res["pause_s"] = round(r["timings"]["downtime"], 1)
try:
    b, lb = bench(11), lp()
finally:
    put(base)
a2 = bench(11)
put([])
for n in ISL:
    sa, sb = st.median(a1[n] + a2[n]), st.median(b[n])
    res[str(n)] = {
        "base_ms": round(sa, 1),
        "cand_ms": round(sb, 1),
        "delta_pct": round((sb / sa - 1) * 100, 2),
        "noise_pct": round(abs(st.median(a1[n]) / st.median(a2[n]) - 1) * 100, 2),
    }
res["logprob_vs_base"], res["base_vs_base"] = cmp(lb, la), cmp(la2, la)
print(json.dumps(res))
