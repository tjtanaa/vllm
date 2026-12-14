#!/usr/bin/env bash
# tune.sh: aiter bf16 gemm tuner on K3.1 prefill shapes, GPU0 of 004 (booking 1210142316-job)
K=/vllm-shared/tjt/atomesh-read/k31w
/vllm-shared/tjt/gpu-booking/gpubook check 1210142316-job --node 004 --gpus 0 || exit 3
docker run --rm --name tjt-gemmtune --device /dev/kfd --device /dev/dri -e HIP_VISIBLE_DEVICES=0 --security-opt seccomp=unconfined \
  -v $K:/k -w /usr/local/lib/python3.14/dist-packages/aiter_meta/csrc/gemm_a16w16 --entrypoint timeout \
  vllm/vllm-openai-rocm:kimi-k31-020490a 3000 python3 gemm_tuner.py -i /k/k31_bf16_untuned.csv -o /k/k31_bf16_tuned.csv --mp 1 > $K/tune.log 2>&1
echo "TUNEDONE rc=$?" >> $K/tune.log
