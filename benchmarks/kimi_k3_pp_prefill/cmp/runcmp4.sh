#!/usr/bin/env bash
# runcmp4.sh (variant both = inplace + ssmbf16) (GSM8K first) <booking> <inplace|ssmbf16>: PP8 FP8+tuned with one change, S1+S2 saturated sweep, then GSM8K 200. Releases booking.
#   inplace: FP8 linears quantized once at load, bf16 weights freed (k3fp8inplace.py, K3_FP8_INPLACE=1)
#   ssmbf16: --mamba-ssm-cache-dtype bfloat16 (half-size KDA state -> smaller attention block), dual-weight FP8 patch as before
G=/vllm-shared/tjt/gpu-booking/gpubook; BK=$1; V=$2; K=/vllm-shared/tjt/atomesh-read/k31w; W=/vllm-shared/tjt/atomesh-read
OUT=$W/runs/cmp2-$V; rm -rf $OUT; mkdir -p $OUT; chmod 777 $OUT
$G wait $BK --grace 60; rc=$?; echo "[$(date -u +%FT%TZ)] booking wait rc=$rc"; [ $rc = 0 ] || { echo CMPFAIL wait; exit 1; }
A=/usr/local/lib/python3.14/dist-packages/aiter/configs
PRE2="python3 /w/k31w/mergecsv.py /w/k31w/k31_bf16_tuned.csv $A/model_configs/kimik3_bf16_tuned_gemm.csv && python3 /w/k31w/mergecsv.py /w/k31w/tune2/fp8_tuned.csv $A/a8w8_bpreshuffle_tuned_gemm.csv && python3 /w/k31w/k3fp8patch.py && "
XE="-e K3_FP8_LINEAR=1 -e K3_FP8_MIN_M=1024"; MSSM=float32
[ $V = inplace -o $V = both ] && { PRE2="$PRE2 python3 /w/k31w/k3fp8inplace.py && "; XE="$XE -e K3_FP8_INPLACE=1"; }
[ $V = ssmbf16 -o $V = both ] && MSSM=bfloat16
IMG=docker.io/vllm/vllm-openai-rocm:kimi-k31-020490a@sha256:f2cef9ee13f652b8281bcb0687759c6e8f5035d24ee46f2a2dffb3cf3c0b9b14
DRAFT='"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"rejection_sample_method":"block","attention_backend":"KIMI_K3_FLYDSL_SWA_GQA","kv_cache_dtype":"fp8"'
BOOKING=$BK IMG=$IMG READ_MODE=false MNS=128 MNBT=8192 GMU=0.85 MSSM=$MSSM \
  PARARGS="--pipeline-parallel-size 8 --tensor-parallel-size 1 --enable-prompt-tokens-details" SPEC="{\"method\":\"dspark\",$DRAFT,\"prefill_context_kv_only\":true}" \
  XENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=a4w4 -e VLLM_PP_LAYER_PARTITION=13,13,13,13,13,12,12,4 $XE" \
  XMOUNT="-v /vllm-shared/tjt/k31ak:/k31ak:ro $(cat $K/kda96_mounts.txt)" UMBPPRE="bash /k31ak/apply.sh && $PRE2" \
  bash $K/k31role.sh p on; rc=$?
echo "[$(date -u +%FT%TZ)] server rc=$rc"
docker logs tjt-k31-p 2>&1 | grep -E "K3 FP8 in place|KV cache size|Setting attention block|Model loading took" | head -12 | cut -c1-300
if [ $rc = 0 ]; then
  docker exec tjt-k31-p timeout 2400 python3 /w/gsm8k_client.py --base-url http://127.0.0.1:26100 --model m --out /w/runs/cmp2-$V/gsm8k --limit 200 --data /w/gsm8k_frozen.json > $OUT/gsm.log 2>&1
  echo "[$(date -u +%FT%TZ)] gsm8k rc=$? $(tail -3 $OUT/gsm.log | tr '\n' ' ')"
  NPREF=32 WIN=180 CONCS="16 32 64 128" python3 $K/cmp/cmpclient.py $OUT; echo "[$(date -u +%FT%TZ)] client rc=$?"
fi
docker logs tjt-k31-p > $OUT/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1
$G release $BK; echo "[$(date -u +%FT%TZ)] CMPDONE rc=$rc"
