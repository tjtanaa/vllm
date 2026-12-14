#!/usr/bin/env bash
# k31role.sh <p|d> <async on|off> : K3.1-Pro TP8/DCP8 MoRIIO READ worker on all 8 GPUs of this node (static, no proxy).
set -u
ROLE=$1 ASYNC=$2
W=/vllm-shared/tjt/atomesh-read; IMG=${IMG:-moriio/vllm-rocm:k31-712d9eb-ainic196}
/vllm-shared/tjt/gpu-booking/gpubook check ${BOOKING:-1129135904-k31-write3} --gpus 0-7 >/dev/null || { echo "booking check failed"; exit 9; }
IP=$(hostname -I | tr ' ' '\n' | grep -m1 '^192\.168\.')
N=tjt-k31-$ROLE; docker rm -f $N >/dev/null 2>&1
if [ $ROLE = p ]; then HTTP=26100 HS=26300 NT=26320 KR=kv_producer; else HTTP=26200 HS=26340 NT=26360 KR=kv_consumer; fi
KV="{\"kv_connector\":\"MoRIIOConnector\",\"kv_role\":\"$KR\",\"kv_connector_extra_config\":{\"host_ip\":\"$IP\",\"http_port\":\"$HTTP\",\"handshake_port\":\"$HS\",\"notify_port\":\"$NT\",\"backend\":\"rdma\",\"read_mode\":${READ_MODE:-true}}}"
if [ -n "${UMBP_BYTES:-}" ]; then
  if [ "${UMBP_MODE:-embedded}" = standalone ]; then
    UMBPMODE="\"mode\":\"standalone\",\"endpoint\":\"/tmp/umbp/pool.sock\""
    UMBPPRE="bash /w/k31w/umbp_pre.sh && "
    UMBPENV="-e UMBP_DRAM_CAPACITY=$UMBP_BYTES -e UMBP_DRAM_USE_HUGEPAGES=0 -e UMBP_DRAM_PREFAULT=0 -e UMBP_DRAM_HOST_REGISTER=1 -e UMBP_DRAM_NUMA_NODE=0,1 -e UMBP_SSD_ENABLED=0"
  else
    UMBPMODE="\"mode\":\"embedded\",\"total_capacity_bytes\":$UMBP_BYTES,\"timeout_ms\":${UMBP_TIMEOUT_MS:-300000}${UMBP_EXTRA:+,$UMBP_EXTRA}"
  fi
  # UMBP DRAM offload (embedded) beside MoRIIO, via MultiConnector.
  MKR=kv_both
  KV="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"$MKR\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"MoRIIOConnector\",\"kv_role\":\"$KR\",\"kv_connector_extra_config\":{\"host_ip\":\"$IP\",\"http_port\":\"$HTTP\",\"handshake_port\":\"$HS\",\"notify_port\":\"$NT\",\"backend\":\"rdma\",\"read_mode\":${READ_MODE:-true}}},{\"kv_connector\":\"UMBPStoreConnector\",\"kv_connector_module_path\":\"vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{$UMBPMODE,\"load_async\":true,\"lookup_async\":true,\"enable_partial_hash_hits\":true}}]}}"
fi
[ "$ASYNC" = on ] && AS=--async-scheduling || AS=--no-async-scheduling
SPEC=${SPEC:-'{"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"rejection_sample_method":"block"}'}
ATTNARG="--attention-config '{\"indexer_kv_dtype\":\"mxfp4\"}'"; [ "${NOMXFP4IDX:-0}" = 1 ] && ATTNARG=""
PARARGS=${PARARGS:-"--tensor-parallel-size 8 --decode-context-parallel-size 8 --dcp-comm-backend a2a --cp-kv-cache-interleave-size 1"}
SPECARG="--speculative-config '$SPEC'"; [ "${NOSPEC:-0}" = 1 ] && SPECARG=""
PROFARG=""; [ -n "${PROFDIR:-}" ] && PROFARG="--profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFDIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":true,\"torch_profiler_activities\":[\"CPU\",\"CUDA\"],\"max_iterations\":${PROFITERS:-300}}'"
if [ $ROLE = p ]; then ROLEARGS="--enforce-eager --max-num-seqs ${MNS:-96} $PROFARG"; else ROLEARGS="--max-num-seqs ${MNS:-96} --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"; fi
ENVS="-e VLLM_ROCM_USE_AITER=1 -e VLLM_SSM_CONV_STATE_LAYOUT=DS -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ROCM_AITER_MLA_ASM_PADDING=asm -e VLLM_ROCM_AITER_MLA_DCP_VERIFY=asm -e VLLM_ROCM_DCP_AITER_ALLGATHER=1 -e VLLM_ROCM_DCP_VUP_RS=1 -e VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA=1 -e AITER_FLYDSL_SPARSE_MLA=1 -e VLLM_ROCM_DSA_DCP_GLOBAL_KEY_PREFILL=1 -e VLLM_ROCM_DSA_DCP_ROWSHARD_PREFILL=1 -e VLLM_ROCM_DSA_MULTISTREAM=1 -e VLLM_USE_DIRECT_DCP_A2A=0 -e VLLM_USE_DIRECT_DCP_Q_GATHER=0 -e VLLM_USE_DIRECT_DCP_KV_GATHER=0 -e AITER_FLYDSL_STAGE2_FP8=0 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE -e AITER_BF16_FP8_MOE_BOUND=0 -e HSA_NO_SCRATCH_RECLAIM=1 -e VLLM_ROCM_MEM_HEADROOM_GIB=8 -e VLLM_K3_SP_PREFILL=1 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONHASHSEED=42 ${XENV:-}"
docker run -d --name $N --network host --ipc host --pid host --shm-size 64g --ulimit memlock=-1 --cap-add IPC_LOCK \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video \
  -e HF_HOME=/hf -e HF_HUB_CACHE=/hf -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/root/.cache/hf_modules \
  -e MORI_RDMA_DEVICES=ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7 -e MORI_ENABLE_DMABUF_REG=1 -e MORI_IO_CP_TIMEOUT_MS=120000 $ENVS ${UMBPENV:-} \
  -v /vllm-shared/huggingfacehub:/hf:ro ${OVERLAY:+-v $OVERLAY:/usr/local/lib/python3.14/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py:ro} ${XMOUNT:-} -v $W:/w -v $W/cache/$N-$(hostname -s):/root/.cache -w /tmp --entrypoint bash $IMG \
  -c "${UMBPPRE:-}vllm serve moonshotai/Kimi-K3.1-Pro --revision d9e99b0792a5e93b78ea9bea62a68167e36ddd9e --served-model-name m --port $HTTP --trust-remote-code \
      $PARARGS \
      --max-model-len ${MML:-1048576} --kv-cache-dtype fp8 --mamba-ssm-cache-dtype ${MSSM:-float32} $ATTNARG \
      --enable-prefix-caching --stream-interval 10 --gpu-memory-utilization ${GMU:-0.85} --max-num-batched-tokens ${MNBT:-16384} \
      --load-format fastsafetensors --additional-config '{\"kda_prefill_backend\":\"fused\"}' $AS $ROLEARGS \
      $SPECARG --kv-transfer-config '$KV'" >/dev/null
docker logs -f $N > $W/runs/k31-$ROLE-$(date +%H%M).log 2>&1 &
for i in $(seq 1 240); do
  curl -sf -m 5 http://127.0.0.1:$HTTP/health >/dev/null && { echo "$ROLE ready after $((i*15))s"; exit 0; }
  [ "$(docker inspect -f '{{.State.Running}}' $N)" = true ] || { echo "$ROLE exited"; docker logs $N 2>&1 | grep -E "Error|error" | grep -v "^\s" | tail -8; exit 3; }
  sleep 15
done
echo "$ROLE timeout"; exit 4
