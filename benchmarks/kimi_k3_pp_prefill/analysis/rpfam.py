"""rpfam.py <rp dir> [tokens]: per GPU (PP stage), the last kernel burst after a >=10 s idle gap:
span, GPU busy (union of kernels), idle share, and busy time by kernel family. With tokens, us per token."""
import collections, csv, glob, re, sys
root = sys.argv[1]
toklist = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
nb = len(toklist)
FAM = [  # first match wins
    ("comm", r"nccl|rccl|ncclDevKernel|allreduce|all_reduce|AllGather|SendRecv|cross_device|p2p|mori"),
    ("moe", r"moe|fused_experts|expert|topk_softmax|grouped_topk|align_block|ck_moe|asm_moe|mxfp4_moe|situ"),
    ("indexer", r"indexer|index|mqa_logits|topk(?!_softmax)|fp8_paged_mqa|sparse_topk"),
    ("kda", r"kda|chunk_gated|gated_delta|fused_recurrent|chunk_fwd|chunk_scaled|solve_tril|wy_fast|kkt|causal_conv|conv1d|l2norm"),
    ("attn", r"mla|flash|fmha|attn|attention|sparse_mla|paged|softmax"),
    ("gemm", r"gemm|Cijk|matmul|gemv|wvSplitK|hipblaslt|bf16_gemm|f8_|fp8_gemm|mm_|Gemm|ck_tile|_tn_|blockscale"),
    ("norm", r"norm|rms"),
    ("quant", r"quant|scale|cvt|convert|fp4|fp8"),
    ("copy/elem", r"copy|elementwise|vectorized|fill|index_put|cat|gather|scatter|reduce|unrolled|add|mul|sigmoid|silu|act|rope|rotary"),
]
FAMRE = [(n, re.compile(p, re.I)) for n, p in FAM]
def fam(n):
    for f, r in FAMRE:
        if r.search(n): return f
    return "other"
res = []
for f in sorted(glob.glob(f"{root}/**/*kernel_trace.csv", recursive=True)):
    rows = list(csv.DictReader(open(f)))
    if not rows: continue
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in rows)
    cuts = [0]; hi = ks[0][1]
    for i in range(1, len(ks)):
        if ks[i][0] - hi > 10e9: cuts.append(i)
        hi = max(hi, ks[i][1])
    cuts.append(len(ks))
    bursts = [ks[a:b] for a, b in zip(cuts, cuts[1:])][-nb:]
    for bi, w in enumerate(bursts):
      if len(w) < 100: continue
      tokens = toklist[bi]
      span = max(k[1] for k in w) - w[0][0]; busy = 0; end = w[0][0]
      by = collections.Counter(); byk = collections.Counter()
      cbusy = 0; cend = w[0][0]
      for s, e, n in w:
          if e > end: busy += e - max(s, end); end = e
          if fam(n) != "comm" and e > cend: cbusy += e - max(s, cend); cend = e
          by[fam(n)] += e - s; byk[re.sub(r"\(.*|<.*", "", n)[:70]] += e - s
      res.append((bi, f.split("/")[-1].split("_")[0], span, busy, by, byk, tokens, cbusy))
for bi, pid, span, busy, by, byk, tokens, comp in sorted(res, key=lambda r: (r[0], int(r[1]))):
    tot = sum(by.values())
    line = f"burst {bi} pid {pid}: compute {comp/1e6:.0f} ms span {span/1e6:.0f} ms busy {busy/1e6:.0f} ms idle {100*(1-busy/span):.0f}%"
    if tokens: line += f" compute/token {comp/1e3/tokens:.2f} us"
    print(line)
    print("   " + "  ".join(f"{k} {v/1e6:.0f}ms({100*v/tot:.0f}%)" for k, v in by.most_common()))
    print("   top: " + "; ".join(f"{k} {v/1e6:.0f}" for k, v in byk.most_common(6)))
