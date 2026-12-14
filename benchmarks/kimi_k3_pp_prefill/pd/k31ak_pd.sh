#!/usr/bin/env bash
# k31ak_pd.sh: K3.1 PP8xTP1 prefill (PN) -> TP8/DCP8 DSpark4 decode (DN), MoRIIO WRITE via ATOMesh, both on the
# InferenceX image (kimi-k31-020490a, pinned digest) with branch k31ak-pp-dcp's changed files copied over the
# installed vllm at container start; GSM8K 200 + short bench (k31wppclient.sh).
D=$(cd "$(dirname "$0")" && pwd); N=$D/nodessh.sh
W=/vllm-shared/tjt/atomesh-read; BK=${BK:?}; PBK=${PBK:-$BK}; DBK=${DBK:-$BK}; PN=${PN:-003}; DN=${DN:-004}
IMG=docker.io/vllm/vllm-openai-rocm:kimi-k31-020490a@sha256:f2cef9ee13f652b8281bcb0687759c6e8f5035d24ee46f2a2dffb3cf3c0b9b14
PKG=/usr/local/lib/python3.14/dist-packages
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
XM="-v /vllm-shared/tjt/k31ak:/k31ak:ro"
# POVL: prefill-only vLLM overlay dir (default the decode one); PPRE: extra prefill pre-start commands; PMSSM: prefill KDA state dtype.
XMP="-v ${POVL:-/vllm-shared/tjt/k31ak}:/k31ak:ro"
PRE="bash /k31ak/apply.sh && "
DRAFT='"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"rejection_sample_method":"block","attention_backend":"TRITON_ATTN"'
# DRAFTATTN replaces the draft's attention settings (e.g. the IX recipe's FlyDSL SWA-GQA kernel with an fp8 draft KV).
[ -n "${DRAFTATTN:-}" ] && DRAFT=${DRAFT/'"attention_backend":"TRITON_ATTN"'/$DRAFTATTN}
SPECD="{\"method\":\"dspark\",$DRAFT}"
# AgentX perf runs (MODE=ax): decode verifies at the golden AL, as InferenceX injects it.
[ "${MODE:-gsm}" = ax ] && SPECD="{\"method\":\"dspark\",${DRAFT/\"block\"/\"synthetic\"},\"draft_sample_method\":\"probabilistic\",\"synthetic_acceptance_length\":3.363}"
SPECP="{\"method\":\"dspark\",$DRAFT,\"prefill_context_kv_only\":true}"
# Prefill topology (PTOPO): pp8 = PP8xTP1 (a8w4 MoE, rebalanced layers), dcp8 = TP8/DCP8, tp8 = TP8.
case ${PTOPO:-pp8} in
  pp8)  PPARA="--pipeline-parallel-size 8 --tensor-parallel-size 1"; PTPV=1
        PXENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=a8w4 -e VLLM_PP_LAYER_PARTITION=13,13,13,12,12,12,12,6" ;;
  dcp8) PPARA="--tensor-parallel-size 8 --decode-context-parallel-size 8 --dcp-comm-backend a2a --cp-kv-cache-interleave-size 1"; PTPV=8
        PXENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=1" ;;
  tp8)  PPARA="--tensor-parallel-size 8"; PTPV=8; PXENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=1" ;;
esac
# PXE replaces the topology env (e.g. a4w4 + another layer partition); PXM adds prefill-only mounts.
[ -n "${PXE:-}" ] && PXENV="$PXE"
PXENV="$PXENV ${PAKR:+-e VLLM_KIMI_AKR=$PAKR} ${PEXTRA:-}"
DXENV="-e VLLM_ROCM_USE_AITER_MOE_SITUV2=1 -e THP_MEM_ALLOC_ENABLE=1 ${DXE:-}"
CASE=${CASE:-k31ak-pp8-dcp8-gsm}
log "=== $CASE (P $PN ${PTOPO:-pp8}${PUMBP:+ UMBP $PUMBP}, D $DN TP8/DCP8)"
timeout 30 $N $DN "mkdir -p $W/runs/$CASE"
PIP=$(timeout 30 $N $PN "hostname -I | tr ' ' '\\n' | grep -m1 '^192\\.168\\.'")
timeout 2400 $N $PN "${PMNBT:+MNBT=$PMNBT }${PGMU:+GMU=$PGMU }${PUMBP:+UMBP_BYTES=$PUMBP }${UMBPX:+UMBP_EXTRA='$UMBPX' }${PMSSM:+MSSM=$PMSSM }BOOKING=$PBK IMG=$IMG READ_MODE=false MNS=${PMNS:-32} PARARGS='$PPARA' SPEC='$SPECP' XENV='$PXENV' XMOUNT='$XMP ${PXM:-}' UMBPPRE='$PRE ${PPRE:-}' $W/k31w/k31role.sh p on" & a=$!
timeout 2400 $N $DN "BOOKING=$DBK IMG=$IMG READ_MODE=false MNS=${DMNS:-48} SPEC='$SPECD' XENV='$DXENV' XMOUNT='$XM ${DXM:-}' UMBPPRE='$PRE' $W/k31w/k31role.sh d on" & b=$!
wait $a; ra=$?; wait $b; rb=$?
log "P rc=$ra D rc=$rb"
if [ "${MODE:-gsm}" = ax ]; then
  # Run the AgentX client detached on the decode node so a dropped ssh link cannot kill it; poll for its end marker.
  if [ $ra = 0 ] && [ $rb = 0 ]; then
    timeout 60 $N $DN "setsid nohup bash -c '$W/k31w/k31wax.sh $CASE $IMG $PIP $PTPV ${DUR:-3600} ${CONCS:-16}; echo WAXDONE rc=\$?' > $W/runs/$CASE/wax.out 2>&1 < /dev/null & echo client started"
    t0=$(date +%s)
    while [ $(( $(date +%s) - t0 )) -lt ${AXTIMEOUT:-9000} ]; do
      sleep 60
      timeout 30 $N $DN "grep -q '^WAXDONE' $W/runs/$CASE/wax.out" && break
    done
    timeout 60 $N $DN "tail -40 $W/runs/$CASE/wax.out"
  fi
else
  [ $ra = 0 ] && [ $rb = 0 ] && timeout 7200 $N $DN "PTP=$PTPV $W/k31w/k31wppclient.sh $CASE $IMG $PIP"
fi
timeout 120 $N $PN "docker logs tjt-k31-p > $W/runs/$CASE/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1"
timeout 120 $N $DN "docker logs tjt-k31-d > $W/runs/$CASE/d.log 2>&1; docker rm -f tjt-k31-d tjt-k31w-r >/dev/null 2>&1"
log "done (booking kept)"
