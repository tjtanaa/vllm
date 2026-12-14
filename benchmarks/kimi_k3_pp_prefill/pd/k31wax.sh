#!/usr/bin/env bash
# k31wax.sh <case> <img> <p_ip> <ptp> <dur_s> <concurrencies...>: on the decode node; ATOMesh WRITE router, then AgentX points.
set -u
CASE=$1 IMG=$2 PIP=$3 PTP=$4 DUR=$5; shift 5
W=/vllm-shared/tjt/atomesh-read; OUT=$W/runs/$CASE; mkdir -p $OUT; DIP=$(hostname -I | tr ' ' '\n' | grep -m1 '^192\.168\.')
docker rm -f tjt-k31w-r >/dev/null 2>&1
docker run -d --name tjt-k31w-r --network host -v $W:/w -e LD_LIBRARY_PATH=/w/binw --entrypoint /w/binw/atomesh $IMG \
  launch --host 127.0.0.1 --port 26000 --backend vllm --vllm-kv-connector moriio-write --pd-disaggregation \
  --prefill http://$PIP:26100 --decode http://$DIP:26200 \
  --vllm-moriio-peer http://$PIP:26100 26300 26320 $PTP --vllm-moriio-peer http://$DIP:26200 26340 26360 8 >/dev/null
sleep 20
curl -s -m 600 http://127.0.0.1:26000/v1/completions -H 'content-type: application/json' \
  -d '{"model":"m","prompt":"The capital of France is","max_tokens":16,"temperature":0}' > $OUT/smoke.json; head -c 200 $OUT/smoke.json; echo
export PYTHONPATH=/vllm-shared/tjt/glm52/agentx-pkgs PATH=/vllm-shared/tjt/glm52/agentx-pkgs/bin:$PATH
export HF_MODULES_CACHE=/tmp/hfmod-tjt-$(hostname -s) HF_HUB_CACHE=/vllm-shared/tjt/k31hf HF_DATASETS_CACHE=/vllm-shared/huggingfacehub/datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for C in "$@"; do
  D=$OUT/agentx-c$C; mkdir -p $D
  curl -s http://127.0.0.1:26200/metrics | grep -E '^vllm:spec_decode_num_(accepted|draft)_tokens_total' > $D/spec_before.txt
  (cd /tmp && timeout $((DUR + 1800)) python3 /vllm-shared/tjt/glm52/agentx-pkgs/bin/agentx profile \
    --url http://127.0.0.1:26000 --endpoint /v1/chat/completions \
    --model m --tokenizer moonshotai/Kimi-K3.1-Pro --tokenizer-trust-remote-code \
    --concurrency $C --hf-weka-dataset semianalysisai/cc-traces-weka-062126 \
    ${MCL:+--max-context-length $MCL} --benchmark-duration $DUR \
    --output-artifact-dir $D --ui-type simple > $D/agentx.log 2>&1; echo EXIT=$? >> $D/agentx.log)
  curl -s http://127.0.0.1:26200/metrics | grep -E '^vllm:spec_decode_num_(accepted|draft)_tokens_total' > $D/spec_after.txt
  tail -3 $D/agentx.log
  grep -q "EXIT=0" $D/agentx.log || { echo "AgentX point c$C failed; stopping this curve"; exit 1; }
done
docker logs tjt-k31w-r > $OUT/r.log 2>&1; docker rm -f tjt-k31w-r >/dev/null
