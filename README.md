# Cachet

A KV-cache-aware load balancer for LLM inference replicas. Cachet routes each OpenAI-compatible
request to the replica most likely to already hold its prompt prefix in cache, while keeping
queues balanced across replicas of unequal speed and shedding load it can't serve in time.

> **Status:** the router, load generator, policies, admission control, failure injection, auto-tuner
> and deployment manifests are implemented and tested (M0–M6 code). **No benchmark results yet:**
> the measurement runs are moving to GPU notebooks. See the [roadmap](docs/roadmap.md).

## What is implemented

- **OpenAI-compatible streaming proxy** (`/v1/chat/completions`, `/v1/completions`, SSE and JSON),
  with bounded timeouts and at most one retry, only before the first byte.
- **Prefix index:** prompts are rendered with the model's own chat template, tokenized with its
  own tokenizer (token counts verified identical to llama-server's), cut into 16-token blocks,
  hash-chained, and tracked per replica in an LRU sized to that replica's cache.
- **Routing policies** behind one strategy interface: `round_robin`, `random`, `least_requests`,
  `consistent_hash` with bounded loads, and `weighted_scorer` (prefix, queue and KV scorers;
  load compared per unit of replica capacity).
- **Admission control:** a bounded priority queue with 429 + Retry-After; batch traffic shed first.
- **Resilience:** active health checks, passive outlier ejection with backoff, a defined degraded
  mode for stale or missing metrics; fault injection (kill, slow, stale metrics) for experiments.
- **Load generator** (`loadgen`): open-loop Poisson arrivals, agentic, no-sharing and multi-turn
  chat workloads, one Parquet row per request, run manifests with git commit and hardware.
- **Auto-tuner:** a trace-driven pool simulator that reuses the router's own policies, searched
  with Optuna, validated on held-out traces.
- **Deployment:** kustomize manifests (probes, limits, PDB, default-deny NetworkPolicy,
  EndpointSlice discovery), Grafana dashboard, Prometheus metrics, OpenTelemetry traces.

## Problem

LLM servers cache the attention key/value state of prompt prefixes. Requests that share a
prefix (a system prompt, earlier turns of a conversation, an agent scaffold) are much cheaper
on the replica that already holds it. Round-robin and least-connections balancers ignore this and
recompute prefixes, inflating time-to-first-token (TTFT). Pure cache affinity instead creates
hotspots and blows up tail latency.

Cachet reproduces, at small scale, the approach described by Google for GKE Inference Gateway in
front of Vertex AI: score replicas on prefix-cache affinity, queue depth and KV-cache usage, and
add admission control
([Google Cloud blog, Feb 2026](https://cloud.google.com/blog/products/containers-kubernetes/how-gke-inference-gateway-improved-latency-for-vertex-ai)).
It adds trace-driven auto-tuning of the scorer weights, validated on held-out traffic.

Reference designs (studied, not copied):
[Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension),
[llm-d inference scheduler](https://github.com/llm-d/llm-d-inference-scheduler),
[Consistent Hashing with Bounded Loads](https://arxiv.org/abs/1608.01350),
[SGLang / RadixAttention](https://arxiv.org/abs/2312.07104).

## Architecture

```mermaid
flowchart LR
    C[Client] --> API[OpenAI-compatible front door]
    API --> ADM{Admission control}
    ADM -->|429 + Retry-After| C
    ADM --> POL[Routing policy<br/>prefix · queue · KV scorers]
    IDX[Prefix index] --> POL
    ST[(Replica state<br/>scraped metrics)] --> POL
    POL --> PX[Streaming proxy]
    PX --> R1[llama-server<br/>iGPU]
    PX --> R2[llama-server<br/>P-cores]
    PX --> R3[llama-server<br/>E-cores]
```

Clean architecture (domain → application → adapters → entry points); details in
[docs/design.md](docs/design.md).

## Quick start

Development runs in WSL2 or Linux with [uv](https://docs.astral.sh/uv/) 0.13.7 and GNU make.

```bash
make setup   # sync the locked env, install pre-commit and commit-msg hooks
make check   # lint, strict types, tests with the coverage gate
make help    # every target
```

Run a router against a fake replica:

```bash
uv run cachet stub-backend --port 9001 &
printf 'replicas:
  - {id: r0, url: "http://127.0.0.1:9001", slots: 4}
' > /tmp/cachet.yaml
uv run cachet serve --config /tmp/cachet.yaml
```

Experiments are YAML matrices in `experiments/`, run with `loadgen bench <file>`; tables and plots
come from `analysis/` scripts reading the raw Parquet.

## Results

None yet. Every number added here will link to raw data in `results/<experiment>/<timestamp>/`
together with its command, commit, config, seed and hardware manifest.

## Design decisions

- [ADR-0001: Clean architecture with ports, strategies and one composition root](docs/adr/0001-clean-architecture.md)
- [ADR-0002: llama.cpp `llama-server` as the inference engine](docs/adr/0002-llama-cpp-backend.md)
- [ADR-0003: Single-laptop testbed with a heterogeneous replica pool](docs/adr/0003-laptop-testbed.md)
- [ADR-0004: Run the benchmark stack natively on Windows, develop in WSL2](docs/adr/0004-native-windows-benchmark-stack.md)

## Limitations

- Nothing has been measured yet beyond short pilots, which are not results.
- Single node: one laptop (Intel Core Ultra 5 225H, 14.9 GiB RAM), no discrete GPU. Replicas,
  router and load generator share the machine. CPU pinning limits interference but can't remove it.
- Small model (Qwen2.5-0.5B-Instruct, Q4_K_M): results are relative speedups over round-robin,
  not production absolutes.
- Laptop power and thermal management add run-to-run noise; it's controlled for and reported, not
  eliminated.

## Roadmap

M0 skeleton → M1 proxy → M2 load generator → M3 policies → M4 admission and failures →
M5 auto-tuning → M6 ship. Details in [docs/roadmap.md](docs/roadmap.md).
