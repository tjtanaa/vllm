#!/usr/bin/env python3
"""ax_metrics.py <agentx-dir> <num_gpus>: AgentX point summary from profile_export.jsonl (profiling phase,
valid requests): E2E normalized interactivity P90/P50 (AgentX North Star: 1 / percentile_q(E2EL / OSL)),
conventional interactivity P90 (1 / P90 ITL), TTFT, and total tok/s per GPU over the profiling window."""
import json
import sys

import numpy as np

d, gpus = sys.argv[1], int(sys.argv[2])
r, itl, ttft, isl, osl, t0, t1, errs = [], [], [], 0, 0, None, None, 0
for line in open(f"{d}/profile_export.jsonl"):
    rec = json.loads(line)
    meta, m = rec["metadata"], rec.get("metrics", {})
    if meta.get("benchmark_phase") != "profiling":
        continue
    if rec.get("error") or meta.get("was_cancelled"):
        errs += 1
        continue
    o = m.get("output_sequence_length", {}).get("value", 0)
    e2e = m.get("request_latency", {}).get("value")
    if not o or not e2e:
        continue
    r.append(e2e / 1000 / o)
    if "inter_token_latency" in m:
        itl.append(m["inter_token_latency"]["value"])
    ttft.append(m["time_to_first_token"]["value"] / 1000)
    isl += m.get("input_sequence_length", {}).get("value", 0)
    osl += o
    s, e = meta["request_start_ns"], meta["request_end_ns"]
    t0 = s if t0 is None else min(t0, s)
    t1 = e if t1 is None else max(t1, e)
dur = (t1 - t0) / 1e9
out = {
    "requests": len(r),
    "errors": errs,
    "e2e_norm_intvty_p90": round(1 / np.percentile(r, 90), 2),
    "e2e_norm_intvty_p50": round(1 / np.percentile(r, 50), 2),
    "intvty_p90": round(1000 / np.percentile(itl, 90), 1) if itl else None,
    "ttft_p50_s": round(float(np.percentile(ttft, 50)), 2),
    "ttft_p90_s": round(float(np.percentile(ttft, 90)), 2),
    "tok_s_per_gpu": round((isl + osl) / dur / gpus, 1),
    "window_s": round(dur),
}
print(json.dumps(out))
