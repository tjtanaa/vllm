# cmpclient.py <out_dir> : closed-loop prefill-only load for two scenarios on the server at :26100.
#  S1 = our shape: 135,000-token cached prefix + 7,600 new tokens (block rounding decides how much is recomputed)
#  S2 = AgentX-like hit 0.979: 138,240-token prefix (= 15 x 9216 = 120 x 1152 = 108 x 1280) + 3,000 new tokens
# Per C: prime the C lanes' prefixes, then closed loop for WIN s. Each request records prompt and cached tokens
# (--enable-prompt-tokens-details) so computed tokens are exact.
import json, os, random, sys, threading, time, urllib.request, concurrent.futures as cf
out = sys.argv[1]; NP = int(os.environ.get("NPREF", "32")); WIN = int(os.environ.get("WIN", "180"))
SCEN = {"S1": (135000, 7600), "S2": (138240, 3000)}
url = "http://127.0.0.1:26100"
def toks(seed, n):
    r = random.Random(seed); return [r.randrange(1000, 150000) for _ in range(n)]
def req(ids):
    body = json.dumps({"model": "m", "prompt": ids, "max_tokens": 1}).encode(); t = time.time()
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"}), timeout=3600) as f:
        u = json.load(f).get("usage") or {}
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return time.time() - t, u.get("prompt_tokens", len(ids)), cached
log = open(out + "/client.jsonl", "a")
def rec(**k):
    k["t"] = round(time.time(), 3); log.write(json.dumps(k) + "\n"); log.flush(); print(k, flush=True)
for s in range(2): req(toks(f"warm{s}", 8000))
for sc in os.environ.get("SCENS", "S1 S2").split():
    PRE, SUF = SCEN[sc]; pref = {}
    def lane_prefix(i):
        i %= NP
        if i not in pref: pref[i] = toks(f"{sc}pre{i}", PRE)
        return pref[i]
    for c in map(int, os.environ.get("CONCS", "16 32 64 128").split()):
        t = time.time()
        with cf.ThreadPoolExecutor(8) as ex: list(ex.map(lambda i: req(lane_prefix(i)), range(min(c, NP))))
        rec(scen=sc, phase=f"prime{c}", wall=round(time.time() - t, 1))
        stop = time.time() + WIN; done = []; lock = threading.Lock()
        def client(i):
            k = 0
            while time.time() < stop:
                lat, pt, ca = req(lane_prefix(i) + toks(f"{sc}sw{c}-{i}-{k}", SUF)); k += 1
                with lock: done.append((time.time(), lat, pt, ca))
        t0 = time.time()
        th = [threading.Thread(target=client, args=(i,)) for i in range(c)]
        [x.start() for x in th]; [x.join() for x in th]
        w = [d for d in done if t0 + WIN / 3 <= d[0] <= stop]; lats = sorted(d[1] for d in done)
        comp = [d[2] - d[3] for d in w] or [0]
        rec(scen=sc, conc=c, reqs=len(done), steady_req_s=round(len(w) / (WIN * 2 / 3), 3),
            steady_computed_tok_s=round(sum(comp) / (WIN * 2 / 3)), computed_per_req=round(sum(comp) / len(comp)),
            hit=round(sum(d[3] for d in w) / max(1, sum(d[2] for d in w)), 4),
            lat_mean=round(sum(lats) / len(lats), 2), lat_p50=round(lats[len(lats) // 2], 2), lat_p90=round(lats[int(len(lats) * .9)], 2))
