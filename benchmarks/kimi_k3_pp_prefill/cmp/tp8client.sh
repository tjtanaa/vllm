#!/usr/bin/env bash
# tp8client.sh <booking>: server tjt-k31-p already up; run S1+S2 client, save log, remove container, release booking.
K=/vllm-shared/tjt/atomesh-read/k31w; OUT=/vllm-shared/tjt/atomesh-read/runs/cmp-tp8; mkdir -p $OUT
NPREF=32 WIN=180 CONCS="16 32 64 128" python3 $K/cmp/cmpclient.py $OUT; echo "[$(date -u +%FT%TZ)] client rc=$?"
docker logs tjt-k31-p > $OUT/p.log 2>&1; docker rm -f tjt-k31-p >/dev/null 2>&1
/vllm-shared/tjt/gpu-booking/gpubook release $1; echo "[$(date -u +%FT%TZ)] CMPDONE rc=0"
