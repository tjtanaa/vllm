"""gemmbench.py: K3.1 bf16 linear shapes at prefill M; torch(hipBLASLt) vs aiter tgemm vs aiter fp8 ptpc
bpreshuffle vs aiter mxfp4 a4w4. Prints us, TFLOP/s, rel err vs bf16 reference, and act-quant us."""
import json, sys, torch, aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
torch.manual_seed(0)
M = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
SH = [  # name, N, K, count per 13-layer stage (~9.75 KDA + ~3.25 MLA layers)
    ("kda.in_proj", 49376, 7168, 9.75), ("kda.o_proj", 7168, 12288, 9.75),
    ("mla.qkv_a", 2112, 7168, 3.25), ("mla.q_b", 18432, 1536, 3.25), ("mla.kv_b", 24576, 512, 3.25),
    ("mla.o_proj", 7168, 12288, 3.25), ("mla.g_proj", 12288, 7168, 3.25),
    ("shared.gate_up", 12288, 7168, 13), ("shared.down", 7168, 6144, 13),
    ("latent.up", 3584, 7168, 13), ("latent.down", 7168, 3584, 13), ("idx.wq", 4096, 1536, 3.25),
]
def bench(f, it=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(it): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) * 1e3 / it
def rel(a, b): return ((a.float() - b.float()).norm() / b.float().norm()).item()
from aiter.tuned_gemm import tgemm
out = []
for name, N, K, cnt in SH:
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / K ** 0.5
    ref = torch.nn.functional.linear(x, w)
    fl = 2 * M * N * K / 1e12
    r = dict(name=name, M=M, N=N, K=K, per_stage=cnt)
    r["torch_us"] = bench(lambda: torch.nn.functional.linear(x, w))
    try:
        y = tgemm.mm(x, w); r["tgemm_err"] = rel(y, ref); r["tgemm_us"] = bench(lambda: tgemm.mm(x, w))
    except Exception as ex: r["tgemm_fail"] = repr(ex)[:200]
    try:  # fp8 per-token act x per-channel weight, preshuffled weight
        wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8)
        wsh = shuffle_weight(wq, layout=(16, 16))
        from aiter.ops.quant import per_token_quant_hip
        q = lambda: per_token_quant_hip(x, quant_dtype=dtypes.fp8)
        if N % 64:  # bpreshuffle needs aligned N: pad rows of W
            pad = -N % 256; wq = torch.cat([wq, wq.new_zeros(pad, K)]); ws = torch.cat([ws, ws.new_ones(pad, 1)])
            wsh = shuffle_weight(wq, layout=(16, 16)); r["fp8_padN"] = N + pad
        xq, xs = q()
        y = aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, torch.bfloat16)
        r["fp8_err"] = rel(y[:, :N], ref)
        r["fp8_us"] = bench(lambda: aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, torch.bfloat16))
        r["fp8_quant_us"] = bench(q)
    except Exception as ex: r["fp8_fail"] = repr(ex)[:300]
    try:  # mxfp4 per1x32 act + weight
        qf = aiter.get_triton_quant(aiter.QuantType.per_1x32)
        w4, w4s = qf(w, shuffle=True); w4sh = shuffle_weight(w4, layout=(16, 16))
        q4 = lambda: qf(x, shuffle=True)
        x4, x4s = q4()
        y = aiter.gemm_a4w4(x4, w4sh, x4s, w4s, bpreshuffle=True)
        r["fp4_err"] = rel(y[:M, :N], ref)
        r["fp4_us"] = bench(lambda: aiter.gemm_a4w4(x4, w4sh, x4s, w4s, bpreshuffle=True))
        r["fp4_quant_us"] = bench(q4)
    except Exception as ex: r["fp4_fail"] = repr(ex)[:300]
    for k in ("torch", "tgemm", "fp8", "fp4"):
        if k + "_us" in r: r[k + "_tflops"] = round(fl / (r[k + "_us"] / 1e6), 0)
    out.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
tot = {k: sum(r.get(k + "_us", float("nan")) * r["per_stage"] for r in out) / 1e3 for k in ("torch", "tgemm", "fp8", "fp8_quant", "fp4", "fp4_quant")}
print("per-step ms per 13-layer stage (sum shapes x count):", {k: round(v, 1) for k, v in tot.items()})
