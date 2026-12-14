#!/usr/bin/env bash
# runcmp.sh <booking> <tp8|pp8> : saturated prefill comparison, scenarios S1 and S2 (cmpclient.py). Releases the booking.
G=/vllm-shared/tjt/gpu-booking/gpubook; BK=$1; CFG=$2; K=/vllm-shared/tjt/atomesh-read/k31w; W=/vllm-shared/tjt/atomesh-read
OUT=$W/runs/cmp-$CFG${SFX:-}; rm -rf $OUT; mkdir -p $OUT
$G wait $BK --grace ${GRACE:-120}; rc=$?; echo "[$(date -u +%FT%TZ)] booking wait rc=$rc"; [ $rc = 0 ] || { echo CMPFAIL wait; exit 1; }
if [ $CFG = tp8 ]; then
  BOOKING=$BK bash $K/cmp/tp8role.sh; rc=$?
else
  A=/usr/local/lib/python3.14/dist-packages/aiter/configs
  PRE2="python3 /w/k31w/mergecsv.py /w/k31w/k31_bf16_tuned.csv $A/model_configs/kimik3_bf16_tuned_gemm.csv && python3 /w/k31w/mergecsv.py /w/k31w/tune2/fp8_tuned.csv $A/a8w8_bpreshuffle_tuned_gemm.csv && python3 /w/k31w/k3fp8patch.py && "
  IMG=docker.io/vllm/vllm-openai-rocm:kimi-k31-020490a@sha256:f2cef9ee13f652b8281bcb0687759c6e8f5035d24ee46f2a2dffb3cf3c0b9b14
  DRAFT='"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"rejection_sample_method":"block","attention_backend":"KIMI_K3_FLYDSL_SWA_GQA","kv_cache_dtype":"fp8"'
  BOOKING=$BK IMG=$IMG READ_MODE=false MNS=128 MNBT=8192 GMU=0.85 \
    PARARGS="--pipeline-parallel-size 8 --tensor-parallel-size 1 --enable-prompt-tokens-details" SPEC="{\"method\":\"dspark\",$DRAFT,\"prefill_context_kv_only\":true}" \
    XENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=a4w4 -e VLLM_PP_LAYER_PARTITION=13,13,13,13,13,12,12,4 -e K3_FP8_LINEAR=1 -e K3_FP8_MIN_M=1024" \
    XMOUNT="-v /vllm-shared/tjt/k31ak:/k31ak:ro $(cat $K/kda96_mounts.txt)" UMBPPRE="bash /k31ak/apply.sh && $PRE2" \
    bash $K/k31role.sh p on; rc=$?
fi
echo "[$(date -u +%FT%TZ)] server rc=$rc"
if [ $rc = 0 ]; then
  NPREF=32 WIN=180 CONCS="${CONCS:-16 32 64 128}" python3 $K/cmp/cmpclient.py $OUT; echo "[$(date -u +%FT%TZ)] client rc=$?"
fi
docker logs tjt-k31-p > $OUT/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1
$G release $BK; echo "[$(date -u +%FT%TZ)] CMPDONE rc=$rc"
