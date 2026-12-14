"""rpwin.py <rp dir>: last burst per stage; 0.5 s windows of compute-busy fraction (non-nccl union) per stage,
NCCL kernel stats, and top bf16 hipBLASLt GEMM dispatches by grid."""
import collections, csv, glob, re, sys
root = sys.argv[1]
st = {}
for f in sorted(glob.glob(f"{root}/*kernel_trace.csv")):
    pid = int(f.split("/")[-1].split("_")[0])
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"], int(r["Grid_Size_X"]), int(r["Grid_Size_Y"]), int(r["Grid_Size_Z"]), int(r["Stream_Id"])) for r in csv.DictReader(open(f)))
    cut = 0; hi = ks[0][1]
    for i in range(1, len(ks)):
        if ks[i][0] - hi > 10e9: cut = i
        hi = max(hi, ks[i][1])
    st[pid] = ks[cut:]
pids = sorted(st)
t0 = min(st[p][0][0] for p in pids); t1 = max(max(k[1] for k in st[p]) for p in pids)
W = 500_000_000
nw = (t1 - t0) // W + 1
print("t0..t1 s", (t1 - t0) / 1e9, "windows", nw)
grid = []
for si, p in enumerate(pids):
    comp = [0] * nw; nc = [0] * nw
    end = 0
    for s, e, n, *_ in st[p]:
        isn = "nccl" in n
        # split interval across windows
        a = s
        while a < e:
            wi = (a - t0) // W; b = min(e, t0 + (wi + 1) * W)
            if isn: nc[wi] += b - a
            elif b > end: comp[wi] += b - max(a, end)
            a = b
        if not isn: end = max(end, e)
    grid.append(comp)
    print(f"s{si} comp%", " ".join(f"{100*c/W:3.0f}" for c in comp))
    print(f"s{si} nccl%", " ".join(f"{100*c/W:3.0f}" for c in nc))
# streams of nccl kernels vs compute
for si, p in enumerate(pids[:2]):
    c = collections.Counter((("nccl" in k[2]), k[6]) for k in st[p]); print("streams s%d" % si, dict(c))
# nccl kernel durations stage 0 / 3
for si in (0, 3, 7):
    d = sorted(k[1] - k[0] for k in st[pids[si]] if "nccl" in k[2])
    print(f"s{si} nccl n={len(d)} p10={d[len(d)//10]/1e3:.0f}us p50={d[len(d)//2]/1e3:.0f}us p90={d[9*len(d)//10]/1e3:.0f}us max={d[-1]/1e6:.1f}ms sum={sum(d)/1e6:.0f}ms")
# GEMM by grid on stage 3
g = collections.defaultdict(lambda: [0, 0])
for s, e, n, gx, gy, gz, sid in st[pids[3]]:
    if n.startswith("Cijk") or "gemm" in n.lower():
        key = (re.sub(r"\(.*", "", n)[:60], gx, gy, gz); g[key][0] += 1; g[key][1] += e - s
print("stage3 GEMM dispatch groups (name, grid) count total_ms avg_us")
for k, (c, t) in sorted(g.items(), key=lambda x: -x[1][1])[:20]:
    print(f"  {t/1e6:7.0f}ms n={c:5d} avg={t/c/1e3:7.0f}us {k}")
