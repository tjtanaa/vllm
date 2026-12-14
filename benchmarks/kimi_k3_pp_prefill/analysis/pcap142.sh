#!/usr/bin/env bash
# pcap142.sh <tag> <trace|sweep>: K3.1 PP8xTP1 prefill alone (c48 P config, as pcap.sh) on the AgentX shape:
# each lane owns a cached ~135K-token prefix and sends prefix + fresh 7.6K-token suffix (token-id prompts).
#   trace: rocprofv3 kernel trace; after priming 8 lanes, 3 rounds of 8 concurrent suffix requests (last burst).
#   sweep: no profiler; per C in 1 2 4 8 16: prime C lanes, then closed loop for 90 s; engine-log computed tok/s.
set -u
TAG=$1; MODE=$2; W=/vllm-shared/tjt/atomesh-read; BK=${BK:?}
IMG=docker.io/vllm/vllm-openai-rocm:kimi-k31-020490a@sha256:f2cef9ee13f652b8281bcb0687759c6e8f5035d24ee46f2a2dffb3cf3c0b9b14
OUT=$W/runs/p142-$TAG-$MODE; rm -rf $OUT; mkdir -p $OUT; chmod 777 $OUT
DRAFT='"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"rejection_sample_method":"block","attention_backend":"KIMI_K3_FLYDSL_SWA_GQA","kv_cache_dtype":"fp8"'
SPEC="{\"method\":\"dspark\",$DRAFT,\"prefill_context_kv_only\":true}"
RP=""; [ $MODE != sweep ] && RP="rocprofv3 --kernel-trace --collection-period ${CP:-150}:7200:1 --collection-period-unit sec --output-format csv -d /w/runs/p142-$TAG-$MODE/rp -o %pid% -- "
BOOKING=$BK IMG=$IMG READ_MODE=false MNS=${MNS:-48} MNBT=${MNBT:-8192} GMU=0.85 \
  PARARGS="--pipeline-parallel-size 8 --tensor-parallel-size 1" SPEC="$SPEC" \
  XENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=a4w4 -e VLLM_PP_LAYER_PARTITION=13,13,13,13,13,12,12,4 ${XE:-}" \
  XMOUNT="-v /vllm-shared/tjt/k31ak:/k31ak:ro $(cat $W/k31w/kda96_mounts.txt)" UMBPPRE="bash /k31ak/apply.sh && ${PRE2:-} $RP" \
  $W/k31w/k31role.sh p on || exit 3
CONCS="${CONCS:-1 2 4 8 16}" NPREF=${NPREF:-64} WIN=${WIN:-90} python3 - "$MODE" "$OUT" <<'PY'
import json, os, random, sys, threading, time, urllib.request, concurrent.futures as cf
mode, out = sys.argv[1], sys.argv[2]; NP = int(os.environ["NPREF"]); WIN = int(os.environ["WIN"])
url = "http://127.0.0.1:26100"; PRE, SUF = 135000, 7600
def toks(seed, n):
    r = random.Random(seed); return [r.randrange(1000, 150000) for _ in range(n)]
pref = {}
def req(ids):
    body = json.dumps({"model": "m", "prompt": ids, "max_tokens": 1}).encode(); t = time.time()
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"}), timeout=3600) as f:
        json.load(f)
    return time.time() - t
def lane_prefix(i):
    i %= NP
    if i not in pref: pref[i] = toks(f"pre{i}", PRE)
    return pref[i]
def prime(n):
    with cf.ThreadPoolExecutor(8) as ex: list(ex.map(lambda i: req(lane_prefix(i)), range(n)))
log = open(out + "/client.jsonl", "a")
def rec(**k):
    k["t"] = round(time.time(), 3); log.write(json.dumps(k) + "\n"); log.flush(); print(k, flush=True)
for s in range(2): req(toks(f"warm{s}", 8000))
if mode == "single":
    # slide 4 step 1: one prompt at a time through the pipeline. cold = full 142K prompt (no cache, N ~ 17 chunks);
    # warm = cached 135K prefix + 7.6K new tokens (the AgentX shape, N ~ 1 chunk).
    t = time.time(); prime(1); rec(phase="prime1", wall=round(time.time() - t, 1))
    time.sleep(20)
    t = time.time(); req(toks("cold0", PRE + SUF)); rec(phase="cold142k", wall=round(time.time() - t, 2)); time.sleep(10)
    for k in range(3):
        t = time.time(); req(lane_prefix(0) + toks(f"w{k}", SUF)); rec(phase=f"warm{k}", wall=round(time.time() - t, 2)); time.sleep(5)
    time.sleep(5)
elif mode == "trace":
    t = time.time(); prime(8); rec(phase="prime8", wall=round(time.time() - t, 1))
    time.sleep(20)
    t = time.time()
    for rd in range(3):
        with cf.ThreadPoolExecutor(8) as ex:
            lat = list(ex.map(lambda i: req(lane_prefix(i) + toks(f"s{rd}-{i}", SUF)), range(8)))
        rec(phase=f"round{rd}", lat=[round(x, 2) for x in lat])
    rec(phase="burst", wall=round(time.time() - t, 2), reqs=24)
    time.sleep(5)
else:
    for c in map(int, os.environ["CONCS"].split()):
        t = time.time(); prime(min(c, NP)); rec(phase=f"prime{c}", wall=round(time.time() - t, 1))
        stop = time.time() + WIN; done = []; lock = threading.Lock()
        def client(i):
            k = 0
            while time.time() < stop:
                lat = req(lane_prefix(i) + toks(f"sw{c}-{i}-{k}", SUF)); k += 1
                with lock: done.append((time.time(), lat))
        t0 = time.time()
        th = [threading.Thread(target=client, args=(i,)) for i in range(c)]
        [x.start() for x in th]; [x.join() for x in th]
        w = [d for d in done if t0 + WIN / 3 <= d[0] <= stop]; lats = sorted(d[1] for d in done)
        rec(conc=c, t0=round(t0, 1), t_stop=round(stop, 1), reqs=len(done), req_s=round(len(done) / (time.time() - t0), 3),
            steady_req_s=round(len(w) / (WIN * 2 / 3), 3), lat_mean=round(sum(lats) / len(lats), 2), lat_p50=lats[len(lats) // 2])
PY
if [ $MODE != sweep ]; then
  docker exec tjt-k31-p kill -TERM $(docker top tjt-k31-p -eo pid,args | awk '/VLLM::Worker_PP|VLLM::EngineCore/ {print $1}')
  sleep 90
fi
docker logs tjt-k31-p > $OUT/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1
echo "done $OUT"
