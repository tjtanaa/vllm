# Kimi-K3.1 PP8xTP1 prefill on MI355X: tuning tables and benchmark scripts

Tooling behind the Kimi-K3.1-Pro PP8xTP1 prefill work (Dec 2026). The scripts use the
`vllm/vllm-openai-rocm:kimi-k31-020490a` image (pinned by digest in each script) with this branch's changed
`vllm/` files copied over the installed package at container start (an "overlay"). Paths such as
`/vllm-shared/tjt/...` and the booking tool (`gpubook`) are those of the test cluster; adjust them to reuse.

## What changed in vLLM on this branch

- `vllm/model_executor/layers/rocm_fp8_linear.py`: online FP8 for bf16 linears (AITER
  `gemm_a8w8_bpreshuffle`), quantized once in place at load so the bf16 copy is freed before KV sizing.
  Enable with `VLLM_ROCM_FP8_LINEAR=1` (see the module docstring for `_MIN_M` and `_SKIP`).
- Launch flag, no code: `--mamba-ssm-cache-dtype bfloat16` halves the KDA state, which shrinks the packed
  BLHNC block on PP8xTP1 from 9216 to 5120 tokens (finer prefix hits, about 8% lower raw prefill throughput).

## Files

| Path | What |
|---|---|
| `k31_bf16_tuned.csv` | aiter bf16 GEMM tuner rows for the PP8xTP1 shapes (merge into `aiter/configs/model_configs/kimik3_bf16_tuned_gemm.csv`) |
| `fp8_bpreshuffle_tuned.csv` | aiter FP8 bpreshuffle tuner rows, 21 shapes (merge into `aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv`) |
| `mergecsv.py` | merges tuned rows, replacing duplicate keys (aiter raises on duplicates) |
| `cmp/` | single-node saturated prefill A/B: `cmpclient.py` (S1 = 135K cached + 7.6K new, S2 = 138,240 cached + 3K new, closed loop), `runcmp*.sh` drivers, `tp8role.sh` (InferenceX TP8+DCP8 prefill args) |
| `pd/` | 1P1D P/D: `k31ak_pd.sh` (PP8xTP1 P -> TP8/DCP8 DSpark D, MoRIIO WRITE via ATOMesh), `run_1p1d.sh` (before/after AgentX + GSM8K), `k31role.sh` (server launcher), `k31wax.sh` (AgentX client), `ax_metrics.py`, `gsm8k_client.py`, `kda96_mounts.txt` (aiter #8297 backport files mounted over the image) |
| `analysis/` | `rpwin.py` / `rpfam.py` (per-stage trace analysis), `gemmbench.py`, `tune.sh`, `roofline.py`, `pcap142.sh` / `e2e142.sh` (142K-context sweeps) |

## Results (8 MI355X GPUs, PP8xTP1 prefill only, saturated)

| Config | KV pool (tokens) | Block | S1 req/s | S2 req/s | GSM8K 200 |
|---|---|---|---|---|---|
| FP8 linears, dual weights (earlier patch) | 6.56M | 9216 | 2.94 | 12.6 at C16, ~3.1 at C32+ | 0.985 / 0.995 |
| FP8 in place | 9.36M | 9216 | 2.94 | 13.3, flat C32-C128 | 0.995 / 1.0 |
| bf16 KDA state | 7.33M | 5120 | 3.55 | 12.2 | 0.99 / 1.0 |
| FP8 in place + bf16 KDA state | 10.4M | 5120 | 3.55 | 12.2 | 0.995 / 1.0 |
| InferenceX TP8+DCP8 prefill (image 278c367) | 16.3M | 1280 | 2.93 | 5.5 | - |

`--block-size 64 --prefix-match-unit 1024` on top gives finer hits but lowers throughput (S1 3.28 req/s).
GSM8K is short-context; the bf16 KDA state still needs a long-context accuracy check.
