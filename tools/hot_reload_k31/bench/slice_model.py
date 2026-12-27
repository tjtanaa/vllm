# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""slice_model.py N OUT SOURCE: a K3.1 Pro checkpoint directory with the first N real layers (links to the shards, one shard per layer)."""

import json
import os
import sys

import regex as re

n, out, S = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
keep = lambda k: (lambda m: m is None or int(m.group(1)) < n)(
    re.match(r"language_model\.(?:model\.)?layers\.(\d+)\.", k)
)
idx = json.load(open(S + "/model.safetensors.index.json"))
idx["weight_map"] = {k: f for k, f in idx["weight_map"].items() if keep(k)}
json.dump(idx, open(out + "/model.safetensors.index.json", "w"))
c = json.load(open(S + "/config.json"))
t = c["text_config"]
t["num_hidden_layers"] = n
for d, ks in (
    (t["dsa_config"], ["dsa_layers"]),
    (t["linear_attn_config"], ["full_attn_layers", "kda_layers"]),
):
    for k in ks:
        d[k] = [x for x in d[k] if x <= n]
json.dump(c, open(out + "/config.json", "w"), indent=1)
files = set(idx["weight_map"].values())
for f in os.listdir(S):
    if f in ("config.json", "model.safetensors.index.json") or (
        f.endswith(".safetensors") and f not in files
    ):
        continue
    if not os.path.lexists(f"{out}/{f}"):
        os.symlink(os.path.realpath(f"{S}/{f}"), f"{out}/{f}")
print(
    n,
    "layers,",
    len(files),
    "shards,",
    sum(os.path.getsize(f"{S}/{f}") for f in files) / 1e9,
    "GB",
    t["dsa_config"]["dsa_layers"],
    t["linear_attn_config"]["full_attn_layers"],
)
