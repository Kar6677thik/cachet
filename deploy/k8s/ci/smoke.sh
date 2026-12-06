#!/usr/bin/env bash
# End-to-end check of the Kubernetes deployment on a kind cluster with the image loaded as
# cachet:ci. It covers:
#   - the routers become ready only after discovering the stub replicas through EndpointSlices;
#   - a streamed completion goes through the Service, and /metrics is served;
#   - when a replica pod is deleted, discovery drops it and later requests still succeed.
set -euo pipefail
NS=cachet
KUBECTL=${KUBECTL:-kubectl}
PORT=${PORT:-18080}

dump() {
  $KUBECTL -n "$NS" get all,endpointslices -o wide || true
  $KUBECTL -n "$NS" logs deploy/cachet --tail=100 || true
}
trap 'status=$?; if [ $status -ne 0 ]; then dump; fi; kill "${PF:-0}" 2>/dev/null || true' EXIT
trap 'exit 124' TERM INT

$KUBECTL apply -k deploy/k8s/ci
echo "applied; waiting for rollouts"
$KUBECTL -n "$NS" rollout status deploy/llm-stub --timeout=180s
$KUBECTL -n "$NS" rollout status deploy/cachet --timeout=180s

$KUBECTL -n "$NS" port-forward svc/cachet "$PORT:8080" >/dev/null 2>&1 &
PF=$!
for _ in $(seq 30); do curl -sf -m 5 "http://127.0.0.1:$PORT/readyz" >/dev/null && break; sleep 1; done
curl -sf -m 5 "http://127.0.0.1:$PORT/readyz"; echo

BODY='{"model":"m","messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":8}'
complete() {
  curl -sS -m 30 -D - -o /tmp/body -H 'content-type: application/json' -d "$BODY" \
    "http://127.0.0.1:$PORT/v1/chat/completions" | tr -d '\r' | awk 'tolower($1)=="x-cachet-replica:"{print $2}'
}

echo "router ready; sending a streamed completion"
replica=$(complete)
grep -q '^data: \[DONE\]' /tmp/body || { echo "stream did not finish"; cat /tmp/body; exit 1; }
echo "routed to $replica"
metrics=$(curl -sf -m 10 "http://127.0.0.1:$PORT/metrics")  # not piped: grep -q + pipefail
grep -q '^cachet_' <<<"$metrics" || { echo "no cachet metrics"; exit 1; }

# Failover: delete one stub pod; discovery and health checks must route around it.
victim=$($KUBECTL -n "$NS" get pods -l app.kubernetes.io/name=llm-stub -o name | head -1)
$KUBECTL -n "$NS" delete "$victim" --wait=true --timeout=90s
sleep 10
ok=0
for _ in $(seq 20); do
  [ -n "$(complete)" ] && grep -q '^data: \[DONE\]' /tmp/body && ok=$((ok + 1))
done
echo "after deleting $victim: $ok/20 requests succeeded"
[ "$ok" -eq 20 ]
echo "kubernetes smoke test passed"
