# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""dbench.py PORT `[reps] [batch,...]`: decode time per step on real text (vLLM source files), no cache reuse. Prints ms per step and acceptance length.
The output is forced to the real text (--enable-trace-replay): every arm runs the same tokens through the verify path, a draft counts as accepted if
it equals the text. FREE=1: the model's own greedy output instead (use it on the full model for the real acceptance length; a slice writes garbage).
ms per step = time while the whole batch decodes / (tokens per request in it / acceptance length). A batch above --max-num-seqs is an error."""

import concurrent.futures as cf
import json
import os
import statistics as st
import sys
import threading
import time
import urllib.request

import pbench as pb

REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
BATCH = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 8, 32]
ISL, OSL, FREE = (
    int(os.environ.get("ISL", 4096)),
    int(os.environ.get("OSL", 256)),
    bool(os.environ.get("FREE")),
)


def counters():
    t = (
        urllib.request.urlopen(pb.U + "/metrics", timeout=30)
        .read()
        .decode()
        .splitlines()
    )
    return [
        sum(
            float(l.split()[-1])
            for l in t
            if l.startswith(f"vllm:spec_decode_num_{k}_total")
        )
        for k in ("drafts", "accepted_tokens")
    ]


def one(p, text, lp, go):
    s = {
        "max_tokens": len(text),
        "temperature": 0,
        **(
            {"ignore_eos": True}
            if FREE and not lp
            else {"trace_decode_token_ids": text}
        ),
        **({"logprobs": 0} if lp else {}),
    }
    r = urllib.request.Request(
        pb.U + "/inference/v1/generate",
        json.dumps(
            {"model": pb.M, "token_ids": p, "sampling_params": s, "stream": True}
        ).encode(),
        {"Content-Type": "application/json"},
    )
    ev, l = [], []
    go.wait()
    with urllib.request.urlopen(r, timeout=900) as f:
        for line in f:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise RuntimeError(str(d)[:600])
            for c in d.get("choices") or []:
                if c.get("token_ids"):
                    ev.append((time.perf_counter(), len(c["token_ids"])))
                    l += [x["logprob"] for x in c["logprobs"]["content"]] if lp else []
    if sum(n for _, n in ev) != len(text):
        raise RuntimeError(f"{sum(n for _, n in ev)} of {len(text)} tokens")
    return ev, l


def load(b, seed, isl=ISL, osl=OSL, lp=False):
    """One batch: [(events, logprobs)] per request, and the acceptance length."""
    T = pb.tokens()
    pb.call("/reset_prefix_cache", {})
    a = [(seed * 7919 + i * 20011) % (len(T) - isl - osl) for i in range(b)]
    go = threading.Barrier(b)
    c0 = counters()
    with cf.ThreadPoolExecutor(b) as ex:
        rs = list(
            ex.map(lambda k: one(T[k : k + isl], T[k + isl : k + isl + osl], lp, go), a)
        )
    time.sleep(0.5)
    d, acc = (y - x for x, y in zip(c0, counters()))
    return rs, 1 + acc / d if d else 1.0


def measure(b, reps, start=0, **kw):
    """[(ms per step, acceptance length)] per repetition; the first run is dropped."""
    out = []
    for i in range(reps + 1):
        rs, al = load(b, start + i, **kw)
        t0, t1 = max(e[0][0] for e, _ in rs), min(e[-1][0] for e, _ in rs)
        n = sum(k for e, _ in rs for t, k in e if t0 < t <= t1) / b
        if t1 <= t0 or n < 16:
            raise RuntimeError(
                f"batch {b} never decoded together: above --max-num-seqs, or OSL too short"
            )
        out.append(((t1 - t0) * 1e3 * al / n, al))
    return out[1:]


if __name__ == "__main__":
    for b in BATCH:
        x = measure(b, REPS)
        v = [m for m, _ in x]
        m = st.median(v)
        al = st.mean(a for _, a in x)
        print(
            f"batch {b}: median {m:.2f} ms/step  min {min(v):.2f}  max {max(v):.2f}  spread {(max(v) - min(v)) / m * 100:.1f}%  acceptance length {al:.2f}  {b * al / m * 1e3:.0f} tok/s",
            flush=True,
        )
