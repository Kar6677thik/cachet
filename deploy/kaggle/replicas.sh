#!/usr/bin/env bash
# vLLM replica pool for the Kaggle testbed (2x T4, 4 vCPUs).
# Usage: replicas.sh start|stop|kill <id>|ensure|reset|status
#
# Layout (docs/adr/0005-kaggle-gpu-testbed.md): g1 has GPU 1 to itself; g0a and g0b share GPU 0.
# Capacity is unequal on purpose (a whole GPU vs half of one). Every replica's KV cache is capped
# at 1024 blocks x 16 tokens = 16,384 tokens, smaller than the experiments' prompt working set.
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-/tmp/models/qwen2.5-1.5b-instruct}
STATE=${STATE:-/tmp/replicas}
VLLM_PY=${VLLM_PY:-python3}
READY_TIMEOUT_S=${READY_TIMEOUT_S:-900}
# id gpu port max_num_seqs gpu_memory_utilization kv_blocks
POOL=(
  "g1 1 8001 16 0.85 1024"
  "g0a 0 8002 8 0.42 1024"
  "g0b 0 8003 8 0.42 1024"
)
mkdir -p "$STATE"

field() { read -r -a f <<<"$1"; echo "${f[$2]}"; }

start_one() {
  read -r id gpu port seqs mem blocks <<<"$1"
  CUDA_VISIBLE_DEVICES=$gpu VLLM_SERVER_DEV_MODE=1 nohup "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$id" --port "$port" --host 127.0.0.1 \
    --dtype half --gpu-memory-utilization "$mem" --max-model-len 4096 \
    --max-num-seqs "$seqs" --num-gpu-blocks-override "$blocks" \
    --enable-prefix-caching --enable-prompt-tokens-details \
    >>"$STATE/$id.log" 2>&1 &
  echo $! >"$STATE/$id.pid"
}

up() { curl -fs -m 2 "http://127.0.0.1:$(field "$1" 2)/health" >/dev/null; }

wait_ready() {
  for _ in $(seq "$READY_TIMEOUT_S"); do up "$1" && return 0; sleep 1; done
  echo "replica $(field "$1" 0) not ready; see $STATE/$(field "$1" 0).log" >&2
  tail -50 "$STATE/$(field "$1" 0).log" >&2
  return 1
}

stop_one() {
  local pidfile="$STATE/$(field "$1" 0).pid"
  if [ -e "$pidfile" ]; then
    pkill -TERM -P "$(cat "$pidfile")" 2>/dev/null || true
    kill -TERM "$(cat "$pidfile")" 2>/dev/null || true
    rm -f "$pidfile"
  fi
}

reset_all() {
  for spec in "${POOL[@]}"; do
    curl -fs -m 10 -X POST "http://127.0.0.1:$(field "$spec" 2)/reset_prefix_cache" >/dev/null
  done
}

case "${1:-}" in
  start)
    # one start-up per GPU at a time: concurrent start-ups on one GPU race for its memory
    start_one "${POOL[0]}"; start_one "${POOL[1]}"
    wait_ready "${POOL[0]}"; wait_ready "${POOL[1]}"
    start_one "${POOL[2]}"; wait_ready "${POOL[2]}"
    ;;
  stop) for spec in "${POOL[@]}"; do stop_one "$spec"; done ;;
  kill)
    # SIGTERM (graceful), not SIGKILL: a hard kill can orphan vLLM's engine process with its GPU
    # memory still allocated, and the restart in `ensure` would then fail.
    for spec in "${POOL[@]}"; do
      if [ "$(field "$spec" 0)" = "${2:-}" ]; then stop_one "$spec"; exit 0; fi
    done
    echo "no replica named '${2:-}'" >&2; exit 2
    ;;
  ensure)
    # restart any replica that is down (e.g. after a kill fault), then cold caches everywhere
    for spec in "${POOL[@]}"; do up "$spec" || { start_one "$spec"; wait_ready "$spec"; }; done
    reset_all
    ;;
  reset) reset_all ;;
  status)
    for spec in "${POOL[@]}"; do
      if up "$spec"; then echo "$(field "$spec" 0) up"; else echo "$(field "$spec" 0) down"; fi
    done
    ;;
  *) echo "usage: $0 start|stop|kill <id>|ensure|reset|status" >&2; exit 2 ;;
esac
