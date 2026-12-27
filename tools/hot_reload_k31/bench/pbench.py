# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""pbench.py PORT `[reps] [isl,...]`: prefill time of real text (vLLM source files) in one engine, no cache reuse. Prints ms per request and tok/s."""

import glob
import json
import os
import statistics as st
import sys
import time
import urllib.request

U = f"http://localhost:{sys.argv[1]}"
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ISL = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [8192, 32768]


def call(path, body=None, timeout=900):
    r = urllib.request.Request(
        U + path,
        None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read() or b"{}")


M = call("/v1/models")["data"][0]["id"]
K = os.environ.get("HOT_LAB", ".")


def tokens():
    p = K + "/corpus.json"
    try:
        return json.load(open(p))
    except Exception:
        pass
    text = "\n".join(
        open(f, errors="ignore").read()
        for f in sorted(glob.glob(K + "/src/vllm/v1/**/*.py", recursive=True))[:160]
    )
    t = []
    for i in range(0, len(text), 200000):
        t += call(
            "/tokenize",
            {"model": M, "prompt": text[i : i + 200000], "add_special_tokens": False},
        )["tokens"]
    json.dump(t, open(p, "w"))
    return t


def measure(isl, reps, start=0):
    T = tokens()
    out = []
    for i in range(reps + 1):
        a = (start + i * 7919) % (len(T) - isl)
        p = [1000 + (int(time.time() * 1000) + i) % 90000] + T[a : a + isl - 1]
        t = time.perf_counter()
        call(
            "/v1/completions",
            {"model": M, "prompt": p, "max_tokens": 1, "temperature": 0},
        )
        out.append((time.perf_counter() - t) * 1e3)
    return out[1:]


if __name__ == "__main__":
    for isl in ISL:
        x = measure(isl, REPS)
        m = st.median(x)
        print(
            f"isl {isl}: median {m:.1f} ms  min {min(x):.1f}  max {max(x):.1f}  spread {(max(x) - min(x)) / m * 100:.1f}%  {isl / m * 1e3:.0f} tok/s",
            flush=True,
        )
