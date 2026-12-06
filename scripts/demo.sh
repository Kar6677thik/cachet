#!/usr/bin/env bash
# Two-minute demo, no model or GPU needed: three fake llama-server replicas (per-slot prompt
# caching, prefill time proportional to the uncached prompt), and the router in front of
# them, first with round-robin and then with the weighted scorer. Five "agents" each send
# requests that share their own long system prompt. Prefix-aware routing keeps each agent on
# the replica that already holds its prompt, so time to first token drops.
#
# Stub latencies are synthetic: this shows the mechanism, not a benchmark result.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
WORK=$(mktemp -d)
PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

wait_for() {  # url
  for _ in $(seq 100); do curl -sf "$1" >/dev/null && return 0; sleep 0.2; done
  echo "timed out waiting for $1" >&2
  return 1
}

run() {  # policy; fresh stubs each time, so both policies start with empty caches
  for port in 9301 9302 9303; do
    $PY -m cachet stub-backend --port "$port" --slots 2 --base-ttft-ms 5 \
      --prefill-us-per-token 400 --tokens 8 >/dev/null 2>&1 &
    PIDS+=($!)
  done
  for port in 9301 9302 9303; do wait_for "http://127.0.0.1:$port/health"; done
  cat > "$WORK/router.yaml" <<EOF
log_level: WARNING
replicas:
  - {id: r1, url: "http://127.0.0.1:9301", slots: 2, cache_tokens: 2048}
  - {id: r2, url: "http://127.0.0.1:9302", slots: 2, cache_tokens: 2048}
  - {id: r3, url: "http://127.0.0.1:9303", slots: 2, cache_tokens: 2048}
routing: {policy: $1, weights: {prefix: 3, queue: 3, kv: 2}}
EOF
  $PY -m cachet serve --config "$WORK/router.yaml" --port 8090 >/dev/null 2>&1 &
  PIDS+=($!)
  wait_for http://127.0.0.1:8090/readyz
  $PY - "$1" <<'EOF'
import statistics
import sys
import time

import httpx

AGENTS = 5  # not a multiple of 3, so round-robin moves each agent around
ROUNDS = 6
system = [f"Agent {a} instructions. " + "lorem ipsum dolor sit amet " * 70 for a in range(AGENTS)]
ttfts, placement = [], {a: [] for a in range(AGENTS)}
with httpx.Client(base_url="http://127.0.0.1:8090", timeout=30) as client:
    for r in range(ROUNDS):
        for a in range(AGENTS):
            body = {
                "messages": [
                    {"role": "system", "content": system[a]},
                    {"role": "user", "content": f"task {r}"},
                ],
                "stream": True,
                "max_tokens": 8,
            }
            started = time.perf_counter()
            first = None
            with client.stream("POST", "/v1/chat/completions", json=body) as resp:
                for _ in resp.iter_bytes():
                    first = first or time.perf_counter() - started
                placement[a].append(resp.headers["x-cachet-replica"])
            ttfts.append(first)
            time.sleep(0.05)  # think time; also lets the stub release its slot
later = sorted(ttfts[AGENTS:])  # each agent's first request is cold under any policy
print(f"\n== {sys.argv[1]}")
for a, reps in placement.items():
    print(f"  agent {a}: {' '.join(reps)}")
print(
    f"  TTFT after the first round: median {statistics.median(later) * 1000:.0f} ms, "
    f"p95 {later[int(0.95 * (len(later) - 1))] * 1000:.0f} ms"
)
EOF
  kill "${PIDS[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
  PIDS=()
}

run round_robin
run weighted_scorer
