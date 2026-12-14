#!/usr/bin/env bash
# e2e142.sh <variant base|tuned|fp8> : K3.1 PP8xTP1 prefill alone (c48 P config, as pcap142.sh) on the AgentX
# 142K shape (cached 135K prefix + fresh 7.6K suffix per lane), closed loop C=8 and C=16 for 90 s each, then GSM8K 200.
#   tuned: aiter bf16 tuned rows for our shapes appended to kimik3_bf16_tuned_gemm.csv.
#   fp8:   tuned + K3_FP8_LINEAR=1 (k3fp8patch.py), K3_FP8_MIN_M=${MINM:-1} (1 = decode GEMMs too, stricter accuracy test).
set -u
V=$1; W=/vllm-shared/tjt/atomesh-read; BK=${BK:?}
IMG=docker.io/vllm/vllm-openai-rocm:kimi-k31-020490a@sha256:f2cef9ee13f652b8281bcb0687759c6e8f5035d24ee46f2a2dffb3cf3c0b9b14
OUT=$W/runs/e2e142-$V; rm -rf $OUT; mkdir -p $OUT; chmod 777 $OUT
DRAFT='"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"rejection_sample_method":"block","attention_backend":"KIMI_K3_FLYDSL_SWA_GQA","kv_cache_dtype":"fp8"'
SPEC="{\"method\":\"dspark\",$DRAFT,\"prefill_context_kv_only\":true}"
A=/usr/local/lib/python3.14/dist-packages/aiter/configs/model_configs/kimik3_bf16_tuned_gemm.csv
PRE2=""; XV=""
[ $V != base ] && PRE2="python3 /w/k31w/mergecsv.py /w/k31w/k31_bf16_tuned.csv $A && "
[ $V = fp8 ] && { PRE2="$PRE2 python3 /w/k31w/k3fp8patch.py && "; XV="-e K3_FP8_LINEAR=1 -e K3_FP8_MIN_M=${MINM:-1}"; }
BOOKING=$BK IMG=$IMG READ_MODE=false MNS=48 MNBT=8192 GMU=0.85 \
  PARARGS="--pipeline-parallel-size 8 --tensor-parallel-size 1" SPEC="$SPEC" \
  XENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=a4w4 -e VLLM_PP_LAYER_PARTITION=13,13,13,13,13,12,12,4 $XV" \
  XMOUNT="-v /vllm-shared/tjt/k31ak:/k31ak:ro $(cat $W/k31w/kda96_mounts.txt)" UMBPPRE="bash /k31ak/apply.sh && $PRE2" \
  $W/k31w/k31role.sh p on || { docker logs tjt-k31-p > $OUT/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1; exit 3; }
python3 - "$OUT" <<'PY'
import json, random, sys, threading, time, urllib.request, concurrent.futures as cf
out = sys.argv[1]; url = "http://127.0.0.1:26100"; PRE, SUF = 135000, 7600
def toks(seed, n):
    r = random.Random(seed); return [r.randrange(1000, 150000) for _ in range(n)]
pref = {}
def req(ids):
    body = json.dumps({"model": "m", "prompt": ids, "max_tokens": 1}).encode(); t = time.time()
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"}), timeout=3600) as f:
        json.load(f)
    return time.time() - t
def lp(i):
    if i not in pref: pref[i] = toks(f"pre{i}", PRE)
    return pref[i]
log = open(out + "/client.jsonl", "a")
def rec(**k):
    k["t"] = round(time.time(), 3); log.write(json.dumps(k) + "\n"); log.flush(); print(k, flush=True)
for s in range(2): req(toks(f"warm{s}", 8000))
for c in (8, 16):
    t = time.time()
    with cf.ThreadPoolExecutor(8) as ex: list(ex.map(lambda i: req(lp(i)), range(c)))
    rec(phase=f"prime{c}", wall=round(time.time() - t, 1))
    stop = time.time() + 90; done = []; lock = threading.Lock()
    def client(i):
        k = 0
        while time.time() < stop:
            lat = req(lp(i) + toks(f"sw{c}-{i}-{k}", SUF)); k += 1
            with lock: done.append((time.time(), lat))
    t0 = time.time()
    th = [threading.Thread(target=client, args=(i,)) for i in range(c)]
    [x.start() for x in th]; [x.join() for x in th]
    w = [d for d in done if t0 + 20 <= d[0] <= stop]
    rec(conc=c, t0=round(t0, 1), t_stop=round(stop, 1), reqs=len(done), steady_req_s=round(len(w) / 70, 3),
        lat_mean=round(sum(d[1] for d in done) / len(done), 2))
PY
docker exec tjt-k31-p timeout 2400 python3 /w/gsm8k_client.py --base-url http://127.0.0.1:26100 --model m --out /w/runs/e2e142-$V/gsm8k --limit 200 --data /w/gsm8k_frozen.json > $OUT/gsm.log 2>&1
docker logs tjt-k31-p > $OUT/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1
echo "done $OUT"
