# Cachet design

Status: **living document**, updated with each milestone (last: M6).

Cachet is a KV-cache-aware load balancer for LLM inference replicas. It routes each
OpenAI-compatible request to the replica most likely to already hold the request's prompt
prefix in its KV cache, while keeping queues balanced and shedding load it cannot serve in time.

Related: [roadmap](roadmap.md) · [ADR-0001 architecture](adr/0001-clean-architecture.md) ·
[ADR-0002 llama.cpp](adr/0002-llama-cpp-backend.md) · [ADR-0003 testbed](adr/0003-laptop-testbed.md)

---

## 1. Problem and goal

LLM servers keep the attention key/value state of recently seen prompt prefixes. A request
that shares a prefix with earlier traffic (same system prompt, earlier turns of the same
conversation, same agent scaffold) is cheaper on a replica that still holds that prefix: the
prefill for the shared part is skipped, which cuts time-to-first-token (TTFT). Round-robin and
least-connections ignore this. Pure affinity goes the other way and builds hotspots.

Production systems balance the two. Google's GKE Inference Gateway scores replicas on prefix-cache
affinity, queue depth and KV-cache utilisation scraped from model servers, plus admission control.
They report TTFT more than 35% lower on a context-heavy workload, P95 TTFT 52% lower on bursty chat,
and a prefix-cache hit rate up from 35% to 70%. They retuned prefix:queue:kv weights from 3:3:2 to
3:5:2 to avoid hot nodes ([Google Cloud blog, Feb 2026][gke-blog]).

**Goal:** reproduce the *mechanism and the trend* at small scale on one laptop, measure it
rigorously against round-robin, and add one twist: **trace-driven auto-tuning of the scorer
weights and admission thresholds, validated on held-out traffic**.

## 2. Requirements

### 2.1 Functional

| ID | Requirement | Milestone |
|----|-------------|-----------|
| F1 | OpenAI-compatible front door: `POST /v1/chat/completions`, `POST /v1/completions`, streaming (SSE) and non-streaming, bodies passed through unmodified | M1 |
| F2 | `GET /healthz` (process alive), `GET /readyz` (≥1 routable replica, config loaded), `GET /metrics` (Prometheus) | M1 |
| F3 | Backend pool from static config; Kubernetes EndpointSlice discovery as a second adapter | M1 / M6 |
| F4 | Active health checks; outlier ejection on errors and timeouts | M1 / M4 |
| F5 | Metrics scraper: per-replica queue depth, running requests, KV-cache usage, sample age | M3 |
| F6 | Router-side approximate prefix index: tokenise, fixed-size blocks, hash chain, per-replica LRU, longest-prefix match | M3 |
| F7 | Routing policies selected by config: `round_robin`, `random`, `least_requests`, `consistent_hash` (bounded loads), `weighted_scorer` | M1 / M3 |
| F8 | Admission control: bounded global queue with max wait, `429` + `Retry-After`, optional priority classes | M4 |
| F9 | Observability: Prometheus metrics, OpenTelemetry traces router → backend, committed Grafana dashboard | M1–M6 |
| F10 | Load generator: open-loop Poisson arrivals, three workloads, one Parquet row per request | M2 |
| F11 | Auto-tuner: Optuna search on a training slice, validation on held-out and cross-workload slices | M5 |

### 2.2 Non-functional (targets, to be verified by measurement)

These are design targets, not results. Every one is checked by a committed experiment; a
target that is missed is reported as missed.

| ID | Target | How it is measured |
|----|--------|--------------------|
| N1 | Router overhead (router vs direct to the same replica): **p50 ≤ 1 ms, p99 ≤ 2 ms** on TTFT and on non-streaming E2E, at loads below pool saturation | M1 A/B experiment, same replica, same seed |
| N2 | Routing decision time (policy + index lookup, 4 replicas, full index): **p99 ≤ 200 µs** | microbenchmark + `cachet_route_decision_seconds` histogram |
| N3 | Router is never the bottleneck: sustains **≥ 200 RPS** non-streaming against a stub backend, i.e. far above what the replica pool can serve | M1 stub-backend load test |
| N4 | Metrics freshness: scrape interval **200 ms** default (configurable 100–250 ms); a sample older than **3 × interval** is stale | `cachet_replica_metrics_age_seconds` |
| N5 | Failure detection: a killed replica is out of rotation within **≤ 2 s**; after ejection, new requests see **0** errors caused by it | M4 failure-injection experiment |
| N6 | Shed rate **< 1%** at offered loads below measured pool saturation (also the auto-tuner's constraint X = 1%) | loadgen status column |
| N7 | Router memory: **≤ 256 MiB RSS** with a full prefix index | process metrics |
| N8 | TTFT SLOs, set from the M2 chat baselines ([Kaggle session 3](results/kaggle-session-3.md)): on the Kaggle pool, multi-turn chat at ≤ 0.8 × round-robin saturation, **p95 TTFT ≤ 750 ms, p99 ≤ 1,000 ms** (the 3:3:2 weighted scorer's worst repetition, rounded up to 250 ms). Testbed-specific; chosen after seeing the data | `k3-chat` |

## 3. Testbed and capacity estimates

Full rationale in [ADR-0003](adr/0003-laptop-testbed.md). Summary:

| Item | Value | Source |
|------|-------|--------|
| CPU | Intel Core Ultra 5 225H, 14 cores / 14 threads, AVX2 + AVX-VNNI, no AVX-512 | `lscpu` in WSL2 |
| Core types | P-cores = logical CPUs 0, 1, 10, 11; E-cores = 2–9 (shared L3); low-power E-cores = 12, 13 (own cache) | `GetSystemCpuSetInformation` efficiency class |
| GPU | Intel integrated graphics; llama.cpp Vulkan sees 8,707 MiB shared memory | `llama-server --list-devices` |
| RAM | 14.9 GiB host; WSL2 VM currently capped at 7.2 GiB (default) | `Win32_ComputerSystem`, `free -h` |
| OS | Windows 11 Pro 10.0.26200 + WSL2 Debian 13, kernel 6.6 | — |

### 3.1 Replica pool

Heterogeneity comes from unequal compute, which is the case the router must handle. Defined in
`deploy/local/replicas.ps1`; llama.cpp build b12408 (commit 6d3568e31), pinned with both
`--cpu-mask --cpu-strict 1` and the Windows process affinity:

| Replica | Engine build | Port | Logical CPUs (mask) | Threads | Layers on GPU |
|---------|--------------|------|---------------------|---------|---------------|
| `gpu0` | Vulkan | 9100 | 12 (`0x1000`, LP E-core) | 1 | all |
| `p0` | CPU | 9101 | 0, 1 (`0x3`, P-cores) | 2 | 0 |
| `e0` | CPU | 9102 | 3–6 (`0x78`, E-cores) | 4 | 0 |
| `e1` | CPU | 9103 | 7–9 (`0x380`, E-cores) | 3 | 0 |

Every replica: `--ctx-size 16384 --parallel 4` (4 slots of 4,096 tokens), `--cache-ram 128`
(host-RAM prompt cache, MiB), `--metrics`. The prompt cache is deliberately smaller than the
experiments' prompt working set (32 system prompts of ~830 tokens ≈ 26.6k tokens) so that, as in
production, no single replica can cache everything and placement matters. P-cores 10 and 11 and LP E-core 13 are left for the
router and load generator, which run as native Windows processes pinned to them
([ADR-0004](adr/0004-native-windows-benchmark-stack.md)). E-core 2 is left for Windows.

Single-request probes at start-up (one cold 819-token prompt per replica, then the same prompt
again) showed cold prefill of 77–120 tokens/s and cached TTFT of 24–66 ms. These probes only
size the workloads; they are not results. Relative replica speeds for capacity-aware routing
(`replicas[].speed`) come from the calibration run in M3.

### 3.2 Memory

Model: Qwen2.5-0.5B-Instruct, GGUF Q4_K_M (1.5B optional). KV-cache cost per token, from the
model's published config (24 layers, 2 KV heads, head dim 64), at f16:

```
KV bytes/token = 2 (K,V) × 24 layers × 2 kv_heads × 64 head_dim × 2 bytes = 12,288 B = 12 KiB
(1.5B: 2 × 28 × 2 × 128 × 2 = 28 KiB/token)
```

Verify against the `llama_kv_cache` size line that llama-server prints at startup.

| Per replica (0.5B) | Estimate |
|--------------------|----------|
| Weights (Q4_K_M) | 491,400,032 B (0.46 GiB), SHA-256 `74a4da8c…a7db` |
| KV cache, `-c 16384 --parallel 4` (4,096 tokens per slot) | 16,384 × 12 KiB = 192 MiB |
| Compute buffers and runtime | ≈ 0.1–0.3 GiB |
| **Budget per replica** | **≤ 1 GiB**; measured working set after start-up: 664 MB (CPU), 835 MB (Vulkan) |

Total budget: 4 replicas ≤ 4 GiB, WSL2 side (router, loadgen, Prometheus, Grafana) ≤ 3 GiB,
leaving ≈ 8 GiB for Windows. Fits in 14.9 GiB with margin.

### 3.3 Throughput and load levels

Per-replica throughput is **not estimated here**: it depends on prefill and decode speed we have
not measured. M1 measures it, and load levels are then set as fractions of measured pool
saturation:

```
max RPS per replica ≈ slots / (prefill_time(prompt_len − cached_len) + out_tokens × TPOT)
load levels = {0.25, 0.5, 0.8, 1.0, 1.2} × measured saturation RPS of the round-robin pool
```

### 3.4 Prefix index size

Block size 16 tokens. Each replica's LRU holds `cache_tokens / block_size` blocks, where
`cache_tokens` (per replica, in config) approximates what llama-server can keep: the prompts
held in its slots plus its host-RAM prompt cache (`--cache-ram` MiB / 12 KiB per token). At
the experiment settings that is 4 slots × ~830 tokens + 128 MiB / 12 KiB ≈ 14,000 tokens
(`cache_tokens: 14000`, 875 blocks) per replica. At ≈ 150 B per entry
(a 64-bit hash in an ordered dict), even 65,536 blocks × 4 replicas is ≈ 40 MiB, within N7.

The router tokenizes with the model's own `tokenizer.json` and renders its Jinja chat template
in a sandbox (`routing.tokenizer.kind: hf`). Checked against llama-server on the same requests:
identical prompt token counts (23, 281 and 962 tokens for chat requests including non-ASCII
text; 4 for a raw completion), so router block boundaries line up with the replica's cache.
Without tokenizer files the router falls back to 4-character pseudo-tokens (`kind: chars`):
prefix equality stays exact, block boundaries become approximate.

## 4. Architecture

Clean architecture, dependencies pointing inwards ([ADR-0001](adr/0001-clean-architecture.md)).
`tests/architecture/test_layers.py` enforces the import rules.

```
src/cachet/
  domain/        pure: Request, Replica, ReplicaState, PrefixBlock, policies, scorers, errors
  application/   use cases (RouteRequest, AdmitRequest, RefreshReplicaState) + ports
  adapters/      llama_cpp backend, metrics scraper, httpx proxy, k8s discovery, tokenizer, clock
  entrypoints/   FastAPI app, Typer CLI
  bootstrap.py   composition root: the only place adapters are constructed
  config.py      pydantic-settings; the only place env vars are read
loadgen/         separate package: trace loaders, arrival processes, Parquet recorder
```

### 4.1 Request data flow

```mermaid
flowchart LR
    C[Client] -->|OpenAI request| API[FastAPI front door]
    API --> ADM{AdmitRequest}
    ADM -->|queue full or deadline| SHED[429 + Retry-After]
    ADM -->|admitted| RR[RouteRequest]
    RR --> TOK[Tokenizer port:<br/>render template, tokenize]
    TOK --> IDX[PrefixIndex:<br/>block hashes, match per replica]
    RR --> POL[RoutingPolicy strategy]
    IDX --> POL
    ST[(ReplicaState store)] --> POL
    POL -->|chosen replica| PX[Backend port:<br/>httpx streaming proxy]
    PX --> R1[llama-server gpu0]
    PX --> R2[llama-server p0]
    PX --> R3[llama-server e0]
    PX -->|first byte, chunks, timings| API
    PX -->|on success: record blocks| IDX
    API -->|SSE / JSON| C
```

### 4.2 Background loops

```mermaid
flowchart LR
    T[Ticker, 200 ms] --> SC[RefreshReplicaState]
    SC -->|MetricsSource port| M1[/replica /metrics/]
    SC --> ST[(ReplicaState store)]
    HC[Health checker, 2 s] -->|GET /health| M2[/replica /health/]
    HC --> ST
    OD[Outlier detector] -->|request outcomes| ST
```

## 5. Ports and contracts

Ports are small `typing.Protocol`s in `application/`. Each is added with its first use case,
and every implementation passes a shared contract suite under `tests/contract/`.

| Port | Responsibility | First adapter | Milestone |
|------|----------------|---------------|-----------|
| `Clock` | monotonic time, injectable | `SystemClock`, `FakeClock` | done (M0) |
| `Backend` | send a request to a replica, stream the response | `HttpxBackend` | done (M1) |
| `ReplicaDiscovery` | list replica endpoints | static config; `KubernetesDiscovery` (EndpointSlices) | done (M1, M6) |
| `HealthProbe` | active liveness of one replica | `HttpHealthProbe` (`GET /health`) | done (M1) |
| `MetricsSource` | one metrics sample per replica | `LlamaCppMetricsSource`; `FreezingMetricsSource` (fault injection) | done (M1, M4) |
| `Tokenizer` | render chat template, return token ids | `HfChatTokenizer`; `CharTokenizer` fallback | done (M3) |
| `RouterTelemetry` | report decisions, latencies, sheds, ejections | `PrometheusTelemetry`; `RecordingTelemetry` (tests) | done (M1) |
| `RoutingPolicy` (domain) | choose a replica from views + prefix matches | five strategies | done (M1, M3) |
| `Scorer` (domain) | score one replica in [0, 1] | prefix, queue, kv | done (M3) |

A vLLM backend is not implemented (it can't run on this testbed); the `Backend` port keeps room
for one.

## 6. HTTP API contract

Cachet is a pass-through proxy. It reads only `model`, `stream`, and `messages` or `prompt`
(for prefix hashing). It never rewrites the request or response body.

| Endpoint | Behaviour |
|----------|-----------|
| `POST /v1/chat/completions`, `POST /v1/completions` | proxied; streaming if `"stream": true` |
| `GET /healthz` | `200` while the process is serving |
| `GET /readyz` | `200` iff config loaded and ≥ 1 replica is routable; else `503` |
| `GET /metrics` | Prometheus exposition |

Request headers read: `x-request-id` (generated if absent), `x-cachet-priority:
interactive|batch` (default `interactive`), `traceparent` (W3C).
Response headers added: `x-request-id`, `x-cachet-replica`.

| Condition | Status | Body |
|-----------|--------|------|
| shed by admission control | `429`, `Retry-After: <s>` | OpenAI-style `{"error": {...}}` |
| no routable replica | `503`, `Retry-After` | same |
| replica error before first byte, retry exhausted | `502` | same |
| no first byte within TTFT timeout | `504` | same |
| replica error after first byte | stream closed; logged and counted, **never retried** | — |
| replica `4xx` | passed through unchanged | replica body |

### 6.1 Timeouts and retries (defaults; all configurable)

| Setting | Default |
|---------|---------|
| connect timeout | 1 s |
| first-byte (TTFT) timeout | 30 s |
| idle gap between stream chunks | 30 s |
| total request timeout | 300 s |
| health-check interval / timeout | 2 s / 0.5 s |
| retries | at most **1**, to a different replica, only before the first byte, on connect errors or `5xx`, with 10–50 ms jittered backoff |

Retries are safe before the first byte because generation has no side effects and the client
has received nothing.

- **The first-byte timeout** covers the response headers and the first body chunk together.
- **The total timeout** bounds everything:
  - Each attempt's first-byte wait is cut to what remains of it.
  - No retry starts once the backoff would exceed it.
  - Every wait for the next stream chunk is bounded by it, so a replica that stalls
    mid-stream releases its slot when the budget runs out.
- **Hop-by-hop headers** (RFC 9110, section 7.6.1) are stripped in both directions: the fixed
  set, and every field named in `Connection`.

## 7. Routing policies

All policies implement one `RoutingPolicy` strategy interface, are selected by config, and
break ties with an injected, seeded RNG.

- **`round_robin`** (baseline), **`random`**, **`least_requests`** (router-local in-flight count,
  normalised by replica slots so the GPU replica isn't starved).
- **`consistent_hash`** on the hash of the first prefix block(s), with **bounded loads**
  ([Mirrokni, Thorup and Zadimoghaddam, 2018][chwbl]): a replica takes a request only if its
  in-flight count is below `ceil(c × (L + 1) × cap_r / Σ cap)`, where `L` is total in-flight
  requests, `cap_r` its slot count and `c = 1.25`. Otherwise the request walks the ring.
- **`weighted_scorer`**: each scorer is its own class returning a value in [0, 1]. Adding a scorer
  is a new class plus a config entry; no existing code changes.

```
score(r) = Σ_i w_i · s_i(r) / Σ_i w_i
s_prefix(r) = matched_blocks(r) / request_blocks
s_queue(r)  = 1 / (1 + ρ_r),     ρ_r = (running_r + waiting_r) / slots_r   (capacity-aware)
s_kv(r)     = 1 − kv_usage_r
```

The weight experiments reproduce the "affinity hotspot" by setting the prefix weight high
(3:3:2 in the Google post's terms) on the agentic workload, then show the fix (3:5:2, and the
auto-tuned weights).

## 8. Admission control

Implemented in `application/admission.py`; opt-in (`admission.enabled`).

- **Dispatch limit:** the pool may hold `floor(Σ slots of routable replicas × oversubscription)`
  requests (default oversubscription 1.5, so replicas never idle between dispatches). Beyond
  that, requests wait in one bounded queue (default 64 entries), interactive before batch, FIFO
  within a class.
- **Shedding (`429` + `Retry-After`):** queue full; a `batch` request while the queue is more
  than half full; a request whose estimated wait exceeds `max_wait_s` (default 2 s); or a request
  still queued at its deadline.
- **Wait estimate:** (position + 1) × an EWMA of the gaps between releases, measured only while
  a backlog exists (idle gaps would make the queue look slower than it is). `Retry-After` is the
  estimate rounded up and clamped to [1, 30] s.
- The queue is the router's backpressure: nothing upstream of it buffers without bound. A client
  that disconnects while queued leaves the queue; a granted slot is always released when the
  stream ends.

## 9. Failure modes and degraded behaviour

| Failure | Detection | Behaviour |
|---------|-----------|-----------|
| replica process dies | connect refused, health check fails twice | ejected at once; in-flight requests on it fail (`502` before first byte with 1 retry; stream closed after); recovery after 2 passing health checks |
| replica slow (thermal, noisy neighbour) | queue depth from metrics; TTFT outliers | scored down by `s_queue`; ejected if timeouts cross the outlier threshold |
| replica returns errors | ≥ 5 consecutive failures, or ≥ 50% errors over 10 s with ≥ 20 requests | ejected for 10 s × 2ⁿ (max 5 min); at most 50% of the pool ejected at once |
| metrics endpoint missing or stale for one replica | sample age > 3 × scrape interval | that replica's queue and KV scores fall back to router-local in-flight counts; `stale` gauge set |
| metrics stale for every replica | same | `weighted_scorer` degrades to prefix + `least_requests` on local counters |
| metrics garbage (unparseable, negative, NaN) | parse/validation error | sample dropped, counted, treated as missing |
| tokenizer unavailable | load error at startup | character-block fallback (documented lower accuracy), logged at warn |
| all replicas ejected | pool empty | `503` with `Retry-After`; `/readyz` returns `503` |
| router overloaded | admission queue full | `429`; bounded memory |
| client disconnects mid-stream | ASGI disconnect | upstream request cancelled so the replica frees the slot |

## 10. Observability

- **Metrics** (prefix `cachet_`), RED and USE: `requests_total{policy,replica,status}`,
  `route_decisions_total{policy,replica}`, `route_decision_seconds`, `queue_wait_seconds`,
  `shed_total{reason,priority}`, `ttft_seconds`, `tpot_seconds`, `e2e_seconds`,
  `prefix_hit_ratio_estimated` vs `prefix_hit_ratio_actual` (from replica-reported cached tokens),
  `replica_metrics_age_seconds`, `replica_ejected`, `inflight{replica}`.
- **Traces**: OpenTelemetry spans `admit → route → proxy`, with `traceparent` propagated to the
  replica.
- **Logs**: structlog, JSON in containers, with request and trace IDs.
- **Dashboard**: Grafana JSON committed in `deploy/grafana/`.

## 11. Benchmark methodology

Applies to every number in the README (rules section 7):

- Open-loop Poisson arrivals with a seeded RNG; closed-loop only as a labelled comparison.
- Warm-up 60 s (discarded), then a 300 s measurement window; ≥ 3 repetitions; report the median
  across repetitions and the spread (min–max).
- Report TTFT p50/p95/p99, TPOT, req/s, tok/s, actual prefix-cache hit rate, load imbalance
  (coefficient of variation of requests per replica, capacity-normalised), shed rate, router
  overhead p50/p99.
- Baseline is `round_robin` on the same pool, workload, seed and load level.
- Every run writes `results/<experiment>/<timestamp>/` with raw Parquet, the config, the command,
  `git rev-parse HEAD`, the seed and a hardware/software manifest (CPU, power plan, AC power,
  OS build, llama.cpp commit, model file SHA-256, library versions).
- Laptop-specific controls: on AC power, Windows "Best performance" mode, background apps closed,
  a cool-down between repetitions, and thermal throttling recorded if the OS exposes it.
- Null and negative results are kept and reported.

### 11.1 Workloads

| Workload | Shape | Prefix routing should… |
|----------|-------|------------------------|
| (a) multi-turn chat | replayed traces with conversation order and think-time kept | help |
| (b) synthetic agentic | N long shared system prompts × many short user turns | help most |
| (c) no-sharing control | unique prompts | not help (sanity check) |

Dataset for (a): ShareGPT, pinned by revision and SHA-256. It is downloaded on the benchmark VM
and never redistributed ([ADR-0006](adr/0006-chat-dataset.md)).

## 12. Auto-tuning (M5)

Real runs take minutes each, so the search runs on a **trace-driven simulator**
(`cachet/simulation/model.py`) that reuses the router's own policies, scorers and prefix index;
only the replicas are modelled:

- slots run concurrently, extra requests wait in the replica's queue;
- prefix cache, per engine:
  - llama-server (`cache: slots`): each slot keeps its last prompt, and evicted prompts go to
    an LRU host cache (`host_cache_tokens`);
  - vLLM (`cache: blocks`): one LRU of hash-chained blocks, `host_cache_tokens` in total,
    shared by all sequences including running ones;
  - either way, a request reuses its longest cached prefix at block granularity;
- prefill is serialised per *device* at `prefill_tps`; replicas that share a GPU (`device`)
  share its prefill. Decode costs `tpot_s` per token, and every request pays a fixed
  `ttft_overhead_s` before its first token.

Per-replica parameters are **calibrated** from real round-robin runs (`analysis/calibrate.py`).
Prefill speed and overhead come from a Theil-Sen line through (uncached tokens, TTFT). Slots and
cache sizes come from the router config saved with the results.

The vLLM cache, shared-device prefill and fixed overhead were added after the first Kaggle
session. The llama-server model got TTFT and hit rates wrong on vLLM by up to 88% (details in
[results/simulator-and-tuning.md](results/simulator-and-tuning.md)). `analysis/sim_vs_real.py`
replays every real run's exact trace through the simulator and reports:
- the error;
- whether the simulator orders every pair of variants the real runs clearly separate;
- a prompt-token check against the replicas' own counts.
`cachet tune` runs Optuna (TPE, seeded) over prefix/queue/kv weights in [0, 5],
oversubscription in [1, 3] and max wait in [0.5, 10] s on a **training** trace, minimising
simulated p95 TTFT plus a steep penalty for shed rate above 1%. The hand-set default 3:3:2 is
always trial 0, so the search can only match or beat it on the training trace. The best
configuration is then scored, still in simulation, on **held-out** traces (a later slice of the
same workload and a different workload), with the generalisation gap reported. Finally the
tuned configuration is validated **on real replicas** against the default and round-robin, and
the simulator's error is reported as the sim-vs-real gap: the simulator is only trusted as far as
that gap allows.

## 13. Deployment (M6)

`deploy/k8s/base` (kustomize): two router pods (probes on `/healthz` and `/readyz`, requests and
limits, non-root, read-only root filesystem, image by digest), a PodDisruptionBudget, a
default-deny NetworkPolicy with explicit allows, and RBAC to read EndpointSlices. Replicas outside
the cluster (the laptop's pinned llama-server processes) are published through a selector-less
Service and EndpointSlices; per-replica slots, cache size and speed travel as annotations
(`cachet.dev/slots`, `cachet.dev/cache-tokens`, `cachet.dev/speed`). The Grafana dashboard is
generated from `deploy/grafana/make_dashboard.py`; `deploy/observability` runs Prometheus and
Grafana locally, pinned by digest.

## 14. Out of scope

Auth, API keys and per-tenant rate limiting; multi-model routing; model training; multi-node
clusters; a vLLM adapter; production absolutes (results are relative speedups on one laptop).

## 15. Open questions

| # | Question | Status |
|---|----------|--------|
| Q1 | Router placement for benchmarks | **Resolved:** native Windows, pinned ([ADR-0004](adr/0004-native-windows-benchmark-stack.md)). WSL2 NAT networking cannot reach replicas on Windows localhost without a WSL config change, and WSL2 vCPUs cannot be pinned. |
| Q2 | llama.cpp build and its signals | **Resolved:** b12408. `/metrics` exports `llamacpp:requests_processing` and `llamacpp:requests_deferred` but **no KV-usage gauge**, so `KvUsageScorer` always runs on its documented fallback (busy-slot fraction). Responses carry `timings.cache_n`, so the actual hit rate is measured per request. |
| Q3 | iGPU Vulkan replica | **Partly resolved:** it runs and serves (cold prefill faster than `p0` in the start-up probe). Relative speed is measured in the calibration run. |
| Q4 | Host-RAM prompt cache | **Resolved:** b12408 has `--cache-ram` (default 8 GiB). Pinned to 256 MiB per replica and modelled through `replicas[].cache_tokens`. |
| Q5 | Tokenizer dependency | **Resolved:** `tokenizers` + `jinja2` approved; token counts match llama-server exactly (section 3.4). |

## References

- F. Feyisetan, Y. Yuan, *How we cut Vertex AI latency by 35% with GKE Inference
  Gateway*, Google Cloud blog, 6 Feb 2026.
  <https://cloud.google.com/blog/products/containers-kubernetes/how-gke-inference-gateway-improved-latency-for-vertex-ai>
- Kubernetes Gateway API Inference Extension (endpoint picker, scorers), reference design only.
  <https://github.com/kubernetes-sigs/gateway-api-inference-extension>
- llm-d inference scheduler (prefix-aware scorers), reference design only.
  <https://github.com/llm-d/llm-d-inference-scheduler>
- V. Mirrokni, M. Thorup, M. Zadimoghaddam, *Consistent Hashing with Bounded Loads*,
  SODA 2018. <https://arxiv.org/abs/1608.01350>
- L. Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*
  (RadixAttention prefix caching), 2023. <https://arxiv.org/abs/2312.07104>
- llama.cpp server. <https://github.com/ggml-org/llama.cpp/tree/master/tools/server>

[gke-blog]: https://cloud.google.com/blog/products/containers-kubernetes/how-gke-inference-gateway-improved-latency-for-vertex-ai
[chwbl]: https://arxiv.org/abs/1608.01350
