#!/usr/bin/env bash
# run_1p1d.sh <booking>: K3.1 1P1D before/after on PP8xTP1 P (004) -> TP8/DCP8 D (003), MoRIIO WRITE via ATOMesh.
#   before : Dec 10 best 1P1D config (handoff-1210): overlay k31ak (k31ak-pp-dcp 8aa61acdc8), a4w4, split
#            13,13,13,13,13,12,12,4, fp8 FlyDSL draft, P MNBT 8192 MNS 48, D MNS 48, UMBP 1.95 TB hugepages.
#   after  : same + overlay k31ak-fp8 (k31-pp8-prefill-fp8 9e6a644961, VLLM_ROCM_FP8_LINEAR=1),
#            aiter tuned bf16 + FP8 GEMM rows, --mamba-ssm-cache-dtype bfloat16 on P.
# Steps: hugepages up on 004 -> before AgentX -> after GSM8K (real acceptance, no UMBP) -> after AgentX -> restore, release.
cd "$(dirname "$0")"; BK=$1; G=/vllm-shared/tjt/gpu-booking/gpubook; W=/vllm-shared/tjt/atomesh-read
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
PN=${PN:-004}; DN=${DN:-003}; HP0=$(./nodessh.sh $PN "cat /proc/sys/vm/nr_hugepages"); log "P $PN D $DN, $PN nr_hugepages was $HP0"
./nodessh.sh $DN "$G wait $BK --grace 60" || { log "booking wait failed"; exit 9; }
A=/usr/local/lib/python3.14/dist-packages/aiter/configs
AFTER_PRE="python3 /w/k31w/mergecsv.py /w/k31w/k31_bf16_tuned.csv $A/model_configs/kimik3_bf16_tuned_gemm.csv && python3 /w/k31w/mergecsv.py /w/k31w/tune2/fp8_tuned.csv $A/a8w8_bpreshuffle_tuned_gemm.csv && "
export PN DN BK PBK=$BK DBK=$BK PTOPO=pp8 PGMU=0.85 PMNBT=8192 PMNS=48 DMNS=48
export DRAFTATTN='"attention_backend":"KIMI_K3_FLYDSL_SWA_GQA","kv_cache_dtype":"fp8"'
export PXM="$(cat kda96_mounts.txt)" DXM="-v /vllm-shared/tjt/akr-pp-0911:/opt/amd-kernels:ro"
BASEPXE="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=a4w4 -e VLLM_PP_LAYER_PARTITION=13,13,13,13,13,12,12,4"
UMBP() { export PUMBP=1950000000000 UMBPX='"dram_use_hugepages":true,"dram_hugepage_size":2097152'; }
NOUMBP() { unset PUMBP UMBPX; }
AFTER() { export POVL=/vllm-shared/tjt/k31ak-fp8 PMSSM=bfloat16 PPRE="$AFTER_PRE" PXE="$BASEPXE -e VLLM_ROCM_FP8_LINEAR=1 -e VLLM_ROCM_FP8_LINEAR_MIN_M=1024"; }
BEFORE() { unset POVL PMSSM PPRE; export PXE="$BASEPXE"; }
summ() { ./nodessh.sh $DN "cd $W; for d in runs/$1/agentx-c*; do echo \$d; grep EXIT= \$d/agentx.log; python3 k31w/ax_metrics.py \$d 16 2>&1 | tail -1; done; grep -h -m2 -E 'KV cache size|Setting attention block|ROCm FP8 linear' runs/$1/p.log | cut -c1-220"; }
timeout 300 ./nodessh.sh $PN 'sync; echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null; sudo sysctl -w vm.nr_hugepages=968011; grep HugePages_Free /proc/meminfo'
export MODE=ax DUR=900 AXTIMEOUT=9000 CONCS="${CONCS:-16 48}"
if [ -z "${SKIP_BEFORE:-}" ]; then
  log "start before-ax"; BEFORE; UMBP; CASE=k31-1p1d-before ./k31ak_pd.sh; summ k31-1p1d-before
fi
log "start after-gsm"; AFTER; NOUMBP; MODE=gsm CASE=k31-1p1d-after-gsm ./k31ak_pd.sh
./nodessh.sh $DN "cd $W/runs/k31-1p1d-after-gsm; cat gsm8k.json; cat d_metrics.txt; grep -E '^c[0-9]+ ' client.log"
log "start after-ax"; AFTER; UMBP; CASE=k31-1p1d-after ./k31ak_pd.sh; summ k31-1p1d-after
for i in 1 2 3 4 5; do timeout 300 ./nodessh.sh $PN "sudo sysctl -w vm.nr_hugepages=$HP0" && break; sleep 60; done
for i in 1 2 3 4 5; do timeout 60 ./nodessh.sh $DN "docker ps --format '{{.Names}}' | grep tjt-; $G release $BK" && break; sleep 60; done
log "ALL1P1D done"
