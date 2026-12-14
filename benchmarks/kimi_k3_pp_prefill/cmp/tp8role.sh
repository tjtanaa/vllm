#!/usr/bin/env bash
# tp8role.sh: K3.1 prefill worker with the InferenceX MI355X AgentX disagg prefill config (kimik31-di-2p3d-umbp prefill role,
# TP8 + DCP8 a2a, MNS 48, MNBT 18432, CUDA graphs mode 3, mega MoE), image kimi-k31-278c367. Prefill only: MoRIIO producer
# (WRITE) like our PP8 runs, no UMBP. Container tjt-k31-p, port 26100.
set -u
W=/vllm-shared/tjt/atomesh-read
IMG=docker.io/vllm/vllm-openai-rocm:kimi-k31-278c367@sha256:b600bb42f82e3ce0102eb10a8deb80d83b7f4f300da19e65271b828e1925b6d2
/vllm-shared/tjt/gpu-booking/gpubook check ${BOOKING:?} --gpus 0-7 >/dev/null || { echo "booking check failed"; exit 9; }
IP=$(hostname -I | tr ' ' '\n' | grep -m1 '^192\.168\.')
N=tjt-k31-p; docker rm -f $N >/dev/null 2>&1
KV="{\"kv_connector\":\"MoRIIOConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"host_ip\":\"$IP\",\"http_port\":\"26100\",\"handshake_port\":\"26300\",\"notify_port\":\"26320\",\"backend\":\"rdma\",\"read_mode\":false,\"defer_timeout\":300,\"use_dmabuf_kv\":true}}"
SPEC='{"model":"Inferact/Kimi-K3.1-Pro-DSpark","revision":"e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f","num_speculative_tokens":4,"method":"dspark","attention_backend":"KIMI_K3_FLYDSL_SWA_GQA","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
COMP='{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":4096,"custom_ops":["+fused_rms_norm_gated"],"cudagraph_capture_sizes":[256,512,768,1024,1536,2048,3072,4096],"decode_cudagraph_capture_request_sizes":[]}'
ENVS="-e HIPBLASLT_WORKSPACE_SIZE=98304 -e VLLM_ROCM_USE_AITER=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ROCM_USE_AITER_MOE_SITUV2=1 \
 -e AITER_BF16_FP8_MOE_BOUND=0 -e VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA=1 -e VLLM_SSM_CONV_STATE_LAYOUT=DS -e VLLM_KV_CACHE_LAYOUT=BLHNC \
 -e VLLM_ENGINE_READY_TIMEOUT_S=7200 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 -e VLLM_FASTSAFETENSORS_QUEUE_SIZE=-1 -e PYTHONHASHSEED=42 \
 -e THP_MEM_ALLOC_ENABLE=1 -e NCCL_DMABUF_ENABLE=0 -e VLLM_K3_SP_PREFILL=1 -e AITER_MEGA_MOE_PRELOAD=1 -e AITER_MEGA_LARGE_M=1 \
 -e AITER_MEGA_LARGE_M_A4W4=1 -e VLLM_ROCM_K31_LATENT_UP_PROJ_DP=1 -e VLLM_ROCM_K31_SHARED_EXPERT_DP=1 -e VLLM_ROCM_DCP_A2A_CHUNK_ROWS=2048 \
 -e VLLM_ROCM_DCP_KVGATHER_CHUNK_BYTES=536870912 -e VLLM_ROCM_DCP_AITER_ALLGATHER=1 \
 -e VLLM_ROCM_AITER_MLA_ASM_PADDING=asm -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE -e HSA_NO_SCRATCH_RECLAIM=0 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
 -e PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:False -e VLLM_ROCM_MEM_HEADROOM_GIB=5 -e MORI_DISABLE_AUTO_XGMI=1 -e OMP_NUM_THREADS=8 \
 -e MORI_SHMEM_HEAP_SIZE=3G -e VLLM_ROCM_K31_MEGA_MOE_MTPR=4096 -e NCCL_BUFFSIZE=1048576 -e VLLM_ROCM_ALL_GATHER_USE_PYNCCL=1 -e VLLM_DCP_A2A_USE_PYNCCL=1 \
 -e VLLM_KIMI_AKR_QGATHER=0 -e VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR=1024 -e VLLM_ROCM_DCP_SHARDQ=1 -e VLLM_ROCM_MLA_FP8_KV=1 -e K31_EXPERIMENT_FP8_PV=1 \
 -e VLLM_PREFILL_ADMISSION_SHARE=0.5"
docker run -d --name $N --network host --ipc host --pid host --shm-size 64g --ulimit memlock=-1 --cap-add IPC_LOCK \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video \
  -e HF_HOME=/hf -e HF_HUB_CACHE=/hf -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/root/.cache/hf_modules \
  -e MORI_RDMA_DEVICES=ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7 -e MORI_ENABLE_DMABUF_REG=1 -e MORI_IO_CP_TIMEOUT_MS=120000 $ENVS \
  -v /vllm-shared/huggingfacehub:/hf:ro -v $W:/w -v $W/cache/$N-tp8-$(hostname -s):/root/.cache -w /tmp --entrypoint bash $IMG \
  -c "vllm serve moonshotai/Kimi-K3.1-Pro --revision d9e99b0792a5e93b78ea9bea62a68167e36ddd9e --served-model-name m --port 26100 --trust-remote-code \
      --tensor-parallel-size 8 --decode-context-parallel-size 8 --dcp-comm-backend a2a --cp-kv-cache-interleave-size 1 \
      --load-format fastsafetensors --language-model-only --max-model-len 1048576 --enable-prefix-caching --kv-cache-dtype fp8 \
      --attention-config '{\"indexer_kv_dtype\":\"mxfp4\"}' --prefix-match-unit 1280 --mamba-ssm-cache-dtype float32 --mamba-cache-mode align \
      --block-size 64 --enable-prompt-tokens-details --moe-backend aiter_mega_moe \
      --gpu-memory-utilization 0.95 --stream-interval 1 --seed 42 --max-num-seqs 48 --max-num-batched-tokens 18432 \
      --compilation-config '$COMP' --speculative-config '$SPEC' \
      --additional-config '{\"kda_prefill_backend\":\"fused\",\"k31_pd_preparation\":true,\"k31_sp_aux_projection\":true}' \
      --scheduling-policy shortest_prefill_first --prefix-cache-retention-interval 0 --cache-aware-prefill-admission \
      --kernel-config '{\"amd_kernels\":{\"disabled_routes\":[\"moe\",\"norm\",\"overlap\"]}}' \
      --kv-transfer-config '$KV'" >/dev/null
for i in $(seq 1 480); do
  curl -sf -m 5 http://127.0.0.1:26100/health >/dev/null && { echo "p ready after $((i*15))s"; exit 0; }
  [ "$(docker inspect -f '{{.State.Running}}' $N)" = true ] || { echo "p exited"; docker logs $N 2>&1 | grep -E "Error|error" | grep -v "^\s" | tail -12; exit 3; }
  sleep 15
done
echo "p timeout"; exit 4
