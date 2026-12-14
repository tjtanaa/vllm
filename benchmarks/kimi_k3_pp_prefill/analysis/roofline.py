"""roofline.py: per-token roofline for one 13-layer K3.1-Pro PP8xTP1 prefill stage (9.75 KDA + 3.25 MLA/DSA layers,
the slowest stages s0-s4), new tokens at context L, MNBT tokens per step. MI355X dense peaks: bf16 2.5 PF, fp8 5.0 PF,
mxfp4 10.1 PF, HBM 8 TB/s. Each op's time = max(compute, bytes moved / step tokens / BW); small ops use a measured latency floor. Prints us/token per op."""
import sys
L = int(sys.argv[1]) if len(sys.argv) > 1 else 142_000
T = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
LIN = sys.argv[3] if len(sys.argv) > 3 else "bf16"  # precision of the attention/shared/latent linears
PEAK = {"bf16": 2.5e15, "fp8": 5.0e15, "fp4": 10.1e15}; BW = 8e12
BYTES = {"bf16": 2, "fp8": 1, "fp4": 0.5}
H, E, TOPK, LAT, MI = 7168, 896, 16, 3584, 3072
NKDA, NMLA = 9.75, 3.25
kda_lin = [(H, 49376), (12288, H)]                       # in_proj(qkvgfab), o_proj
mla_lin = [(H, 2112), (1536, 18432), (512, 24576), (12288, H), (H, 12288), (1536, 4096), (H, 128)]
dense = [(H, 12288), (6144, H), (H, LAT), (LAT, H)]      # shared experts gate_up/down, latent up/down (every layer)
def macs(ws): return sum(a * b for a, b in ws)
ops = {}
def add(name, flops, prec, wbytes=0.0):
    c = flops / PEAK[prec]; m = wbytes / T / BW
    ops[name] = (max(c, m) * 1e6, "mem" if m > c else "compute")
lin_macs = NKDA * macs(kda_lin) + NMLA * macs(mla_lin) + (NKDA + NMLA) * macs(dense)
add("bf16-class linears", 2 * lin_macs, LIN, lin_macs * BYTES[LIN])
moe_macs = TOPK * (LAT * 2 * MI + MI * LAT)               # per token per layer, routed experts on the latent dim
moe_wbytes = E * (LAT * 2 * MI + MI * LAT) * 0.5          # all experts touched each step at T=8192 (146 tok/expert)
add("routed MoE (a4w4)", 2 * moe_macs * (NKDA + NMLA), "fp4", moe_wbytes * (NKDA + NMLA))
add("router", 2 * H * E * (NKDA + NMLA), "bf16")
# sparse MLA: each query token gathers its top-2048 latent rows (576 B fp8) -> memory term without cross-row reuse
add("sparse MLA attn (top-2048)", 2 * 2048 * 96 * (576 + 512) * NMLA, "fp8", 2048 * 576 * NMLA * T)
# indexer: IDX_REUSE = rows sharing one key read (1 = every row re-reads all L keys from HBM; T = keys read once per step)
IDX_REUSE = float(sys.argv[4]) if len(sys.argv) > 4 else T
add("DSA indexer (32h x 128d x L)", 2 * 32 * 128 * L * NMLA, "fp8", 128 * L * NMLA * T / IDX_REUSE)
add("KDA recurrence (chunked)", 2 * 96 * (4 * 128 * 128 + 2 * 64 * 128) * NKDA, "bf16")
# latency-bound floor: norms, quant, elementwise, router top-k, copies, launch gaps; measured share of the
# 142K trace (other + copy/elem + norm + quant = ~9% of stage compute), not derivable from peaks
LAT_US = float(sys.argv[5]) if len(sys.argv) > 5 else 2.3
ops["small ops (latency-bound, measured)"] = (LAT_US, "latency")
tot = sum(v[0] for v in ops.values())
print(f"L={L} step tokens={T} linears={LIN}")
for k, (us, b) in ops.items(): print(f"  {k:32s} {us:6.2f} us/token ({b}-bound)")
print(f"  {'total':32s} {tot:6.2f} us/token -> roofline {1e6/tot/1e3:.1f}K tok/s for PP8 (slowest stage)")
