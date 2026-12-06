# Cachet

A KV-cache-aware load balancer for LLM inference replicas. Cachet routes each OpenAI-compatible
request to the replica most likely to already hold its prompt prefix in cache, while keeping
queues balanced across replicas of unequal speed and shedding load it can't serve in time.

> **Status:** the router, load generator, policies, admission control, failure injection, auto-tuner
> and deployment manifests are implemented and tested (M0–M6). Three measurement sessions
> (3 vLLM replicas on Kaggle's 2× T4) are in [Results](#results):
> - **Session 1:** policies on agentic traces. The simulator was calibrated on it; the auto-tuner
>   run on it gave a null result.
> - **Session 2:** the simulator's predictions and admission control under real overload.
> - **Session 3:** the router's own cost, and policies on real multi-turn chat (ShareGPT).
>
> The Kubernetes manifests are smoke-tested on kind in CI. See the
> [requirements scorecard](#requirements-scorecard) and the [roadmap](docs/roadmap.md).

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
    PX --> R1[vLLM g1<br/>T4 GPU 1, 16 seqs]
    PX --> R2[vLLM g0a<br/>T4 GPU 0, 8 seqs]
    PX --> R3[vLLM g0b<br/>T4 GPU 0, 8 seqs]
```

The measured pool is three unequal vLLM replicas on Kaggle's 2× T4
([ADR-0005](docs/adr/0005-kaggle-gpu-testbed.md)). The router speaks the OpenAI API, so
llama-server replicas work the same way.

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

See prefix-aware routing work without a model or GPU (synthetic latencies, about a minute):

```bash
make demo        # five agents on three stub replicas: round-robin vs the weighted scorer
```

Deploy the Kubernetes manifests to a throwaway kind cluster, with stub replicas, and test
discovery, streaming and failover (CI runs the same script on every pull request):

```bash
make k8s-smoke
```

Reproduce the measurements on Kaggle's free GPUs. This needs a Kaggle API token in
`~/.kaggle`:

```bash
make kaggle KAGGLE_USER=<user> EXPS="k-pilot k-policies"   # session 1's headline table
```

Experiments are YAML matrices in `experiments/`, run with `loadgen bench <file>`. Tables and
plots come from `analysis/` scripts reading the raw Parquet.

## Results

**Session 1** (2026-12-02). Setup:
- Three vLLM 0.33.0 replicas of Qwen2.5-1.5B-Instruct (fp16) on a Kaggle VM with 2× Tesla T4 and
  4 vCPUs. `g1` has one GPU to itself (16 sequences); `g0a` and `g0b` share the other (8 each).
  Every replica's KV cache is capped at 16,384 tokens.
- Router and load generator run on the same VM.
- Commit `79dfd6d`. Prefix caches are emptied before every run.
- Agentic workload: 24 shared ~1,800-token prompts, open-loop Poisson arrivals, 120 s runs after
  a 30 s warm-up, 3 repetitions.

Cells are the median across repetitions, with [min–max]. The full tables and caveats are in
[docs/results/kaggle-session-1.md](docs/results/kaggle-session-1.md).

**Routing policy vs round-robin, p95 time to first token** ([raw data](results/k-policies/20261202T194302Z)):

| offered load | round_robin | least_requests | consistent_hash | weighted_scorer (3:3:2) | prefix-cache hit rate, scorer vs RR |
|---|---|---|---|---|---|
| 1.0 req/s | 1366 ms [1331–1373] | 1256 [1030–1302] | 760 [741–889] | **651 [588–718]** (−52.3%) | 89.1% vs 43.2% |
| 1.6 req/s | 1407 ms [1372–1950] | 1353 [1270–1491] | 812 [764–817] | **248 [183–360]** (−82.4%) | 93.5% vs 40.5% |
| 2.2 req/s | 2327 ms [1975–2470] | 1473 [1377–1670] | 871 [735–1335] | **267 [194–387]** (−88.5%) | 96.1% vs 44.0% |

![p95 TTFT by policy](results/k-policies/20261202T194302Z/plots/ttft_p95-agentic.png)

**Other experiments:**
- **Router overhead.** With one replica at 0.2 req/s, routing added +4.1 ms p50 and +10.0 ms p95
  TTFT over direct requests. Each repetition has only ~30 requests, so the p95 is noisy.
  ([raw data](results/k-overhead/20261202T193407Z))
- **No shared prefixes (control).** p95 was 1307 ms with round-robin and 1308 ms with the
  weighted scorer: no gain and no harm when there is nothing to cache.
  ([raw data](results/k-control/20261202T205618Z))
- **Scorer weights** (Zipf-skewed prompt popularity, 1.6 req/s). Prefix-only (1:0:0), 3:3:2 and
  3:5:2 all cut p95 by 40.8–43.5% against round-robin's 1033 ms, with overlapping ranges. On this
  workload the queue and KV terms add nothing measurable over prefix affinity.
  ([raw data](results/k-weights/20261202T210819Z))
- **Replica termination.** `g0a` was stopped (SIGTERM) 40 s into each run at 1.0 req/s. All 6
  runs had 0 errors, and no request went to `g0a` afterwards. At this load there were few or no
  requests in flight on `g0a` when it stopped, so this shows clean failover, not crash recovery
  under load. ([raw data](results/k-kill/20261202T213241Z))
- **Stale metrics** (frozen after 40 s, 1.6 req/s). No measurable effect: p95 was 601 ms with
  fresh metrics and 596 ms with stale ones. ([raw data](results/k-stale/20261202T215001Z))
- **Admission control at 3.0 req/s.** Inconclusive. The cache-aware pool kept up at this rate,
  so nothing was shed with admission control on or off. Session 2 repeated it at real overload
  (below). ([raw data](results/k-admission/20261202T220312Z))

**Session 2** (2026-12-04, commit `a001ec3`; [details](docs/results/kaggle-session-2.md)):
- Same pool and settings as session 1.
- A harder workload of 48 shared prompts, about 90k tokens. That is more than the pool's 49k
  tokens of KV cache, so no policy can keep every prefix cached.
- The pilot put round-robin saturation at 2.5 req/s.

**Admission control under overload** (3:3:2 scorer; [raw data](results/k2-admission/20261204T062141Z)):

| offered load | admission | p95 TTFT (served) | served req/s | shed (429) | failed (504 timeout) |
|---|---|---|---|---|---|
| 5.0 req/s (2×) | off | 4278 ms [4174–27614] | 4.62 | 0% | 0% |
| 5.0 req/s (2×) | on | 5544 ms [3230–8055] | 4.54 | 1.7% | 0% |
| 7.5 req/s (3×) | off | 59628 ms [58313–59648] | 1.82 | 0% | **60.9%** |
| 7.5 req/s (3×) | on | **8300 ms** [7926–10679] | **4.54** | 36.3% | **0%** |

At 3× saturation, the pool without admission control collapsed: requests waited until the 30 s
first-byte timeout, and most failed. With admission control, the router rejected excess
requests quickly with 429 and Retry-After, and served 2.5× as many requests. At 2× the two
variants overlap.

**Prefix-only vs prefix plus load** ([raw data](results/k2-overflow/20261204T052606Z)):
- Both cache-aware variants cut p95 TTFT against round-robin at every load:
  - −25% to −34% at 1.25 req/s;
  - −86% (prefix-only) and −90% (3:3:2) at 2.75 req/s, against round-robin's 15.2 s.
- Up to 2 req/s, prefix-only and 3:3:2 tie.
- At 2.75 req/s, 3:3:2's median p95 is 32% lower (1481 vs 2177 ms), but the repetition ranges
  overlap: a consistent direction, not a clean separation.

**Session 3** (2026-12-04, commit `0c40ebd`; [details](docs/results/kaggle-session-3.md)):
- Same pool. Predictions were committed before the run
  ([session-3-predictions.md](docs/results/session-3-predictions.md)).
- Chat workload: ShareGPT conversations (up to 6 turns, think time with a 5 s mean), rated in
  conversations per second. Round-robin saturates at 2.0 conv/s (about 3.6 req/s).

**Routing policy on multi-turn chat, p95 time to first token** ([raw data](results/k3-chat/20261204T122315Z)):

| load (× RR saturation) | round_robin | least_requests | consistent_hash | weighted_scorer (3:3:2) | hit rate, scorer vs RR |
|---|---|---|---|---|---|
| 1.0 conv/s (0.5×) | 684 ms [677–712] | 569 [525–669] | 579 [419–608] | **415 [381–508]** (−39.3%) | 51.8% vs 24.9% |
| 1.6 conv/s (0.8×) | 1312 ms [1263–1733] | 787 [756–848] | 695 [629–789] | **575 [532–625]** (−56.2%) | 50.1% vs 24.5% |
| 2.2 conv/s (1.1×) | 3206 ms [1772–9392] | 893 [812–928] | 817 [803–847] | **631 [605–667]** (−80.3%) | 50.2% vs 22.2% |

![p95 TTFT by policy on chat](results/k3-chat/20261204T122315Z/plots/ttft_p95-chat.png)

- The weighted scorer's range is separated from every other policy's at every load.
- Much of the gain over round-robin is load balancing on the unequal pool: least-requests alone
  cuts p95 by 72% at 1.1×. The prefix term adds a further 27–29% over least-requests at every
  load.
- The simulator, calibrated on session 1's agentic runs and not refitted, orders all 14 clearly
  separated pairs correctly. It is again optimistic for the overloaded round-robin tail (−55%).
- Two predictions were wrong: the gain at 0.5× was not small, and at 1.1× it was close to the
  agentic result rather than well short of it.

**Router cost** (stub replica, before the GPU replicas started; [raw data](results/k3-stub/20261204T115043Z), [decision time](results/microbench/20261204T115038Z)):

| measurement | result | target |
|---|---|---|
| routing decision p99 (index match + policy, 4 replicas, full index) | 31.6–49.3 µs across policies | ≤ 200 µs (N2): **met** |
| TTFT overhead at 10 req/s, short (~60-token) prompts | +1.95 ms p50, +4.31 ms p99 | ≤ 1 ms / 2 ms (N1): **missed** |
| TTFT overhead at 10 req/s, long (~1,550-token) prompts | +6.96 ms p50, +13.13 ms p99 | ≤ 1 ms / 2 ms (N1): **missed** |
| throughput at 250 req/s offered (short prompts) | 158.7 req/s served; keeps up at 100 | ≥ 200 req/s (N3): **missed** |
| peak router RSS over 61 runs | 164 MiB | ≤ 256 MiB (N7): **met** |

The router is CPU-bound by tokenization (≈ 3.5 ms per long prompt) in a single Python process.
That is 25–50× above what this GPU pool can serve, so it was never the bottleneck in a GPU run,
but it misses the targets set for it.

**Simulator and auto-tuning** ([details](docs/results/simulator-and-tuning.md)):
- **Calibration.** The simulator was calibrated on the round-robin runs. Before it fitted
  vLLM, it needed three model changes: a shared block cache, a fixed per-request overhead and
  shared-GPU prefill.
- **Accuracy.** Replaying every real run's exact trace (100% of prompt token counts matched),
  it orders all 17 pairs of policies that the real runs clearly separate the same way. Its
  absolute p95 is typically within ±20%, but it is up to 54% optimistic for high-hit-rate tails
  at high load.
- **Tuning found nothing.** On the measured workload, 194 of 200 trials tied with the hand-set
  3:3:2. On a harder workload that overflows the cache, the tuned weights beat 3:3:2 on the
  training trace but lost on held-out traces. What matters in simulation is having a load term
  at all, not its exact weight.
- **Predictions tested in session 2.** The simulator's predictions were committed before
  session 2 ran, and every qualitative one held. It overstated how much prefix-only would lose,
  because the prediction used a single trace. It also could not predict the timeout collapse
  without admission control, because it has no timeouts. On session 2's exact traces, it
  orders all 6 clearly separated pairs correctly.

**How the load levels were chosen.** Load levels are fractions of round-robin saturation. A
pilot sweep at the start of the session measures it, using a rule fixed in advance
([`analysis/saturation.py`](analysis/saturation.py)). The pilot points were 2, 4, 8, … req/s.
Round-robin kept up at 2 (2.08 achieved) but not at 4 (3.02 achieved), so the measured value of
2.0 req/s is a lower bound. True round-robin capacity lies between 2 and about 3 req/s, which
puts the "overload" levels near capacity rather than clearly past it.
([raw data](results/k-pilot/20261202T192135Z))

## Requirements scorecard

From [design.md](docs/design.md) §2, as measured. Details in
[session 3](docs/results/kaggle-session-3.md#requirements-scorecard-n1n8).

| id | requirement | status |
|---|---|---|
| N1 | router overhead p50 ≤ 1 ms, p99 ≤ 2 ms | **missed:** +1.95 / +4.31 ms (short prompts) |
| N2 | routing decision p99 ≤ 200 µs | **met:** ≤ 49.3 µs |
| N3 | ≥ 200 req/s against a stub | **missed:** 158.7 req/s at 250 offered |
| N4 | 200 ms scrape interval, stale after 3× | met by configuration; stale metrics had no measurable effect |
| N5 | killed replica out of rotation, then 0 errors | met for graceful termination at low load; crash under load not tested |
| N6 | shed < 1% below saturation | met where measured (thin evidence) |
| N7 | router RSS ≤ 256 MiB | **met:** 164 MiB |
| N8 | TTFT SLOs set from data | set: chat at ≤ 0.8× saturation, p95 ≤ 750 ms, p99 ≤ 1,000 ms on this testbed |

## Design decisions

- [ADR-0001: Clean architecture with ports, strategies and one composition root](docs/adr/0001-clean-architecture.md)
- [ADR-0002: llama.cpp `llama-server` as the inference engine](docs/adr/0002-llama-cpp-backend.md)
- [ADR-0003: Single-laptop testbed with a heterogeneous replica pool](docs/adr/0003-laptop-testbed.md)
- [ADR-0004: Run the benchmark stack natively on Windows, develop in WSL2](docs/adr/0004-native-windows-benchmark-stack.md)
- [ADR-0005: Run benchmarks on Kaggle GPU notebooks with vLLM](docs/adr/0005-kaggle-gpu-testbed.md)
- [ADR-0006: ShareGPT as the dataset for the multi-turn chat workload](docs/adr/0006-chat-dataset.md)

## Limitations

- **Three sessions on shared VMs.** Kaggle VMs are shared and noisy, and three vLLM engines,
  the router and the load generator compete for 4 vCPUs. Results are relative to round-robin on
  the same session's hardware, not production absolutes. Nothing here is comparable with the
  laptop pilots.
- **Small model, short outputs.** Qwen2.5-1.5B with 16–64-token outputs. The agentic traces
  are synthetic. The chat traces are real ShareGPT conversations, but the assistant turns are
  replayed from the dataset, not generated by the served model.
- **The router misses its own overhead and throughput targets (N1, N3).** Tokenizing in one
  Python process costs milliseconds per request and caps throughput between 100 and 250 req/s
  on this VM. Off-loop tokenization, several workers, or incremental tokenization per
  conversation would address it; none is implemented.
- **The load sweeps are coarse.** Session 1's saturation is a lower bound (see above). Session
  2's pilot used one short repetition per rate, and its keep-up test compares completions with
  the nominal rate rather than the realised arrivals. Admission control was measured at only
  two overload levels, with one setting.
- **Failure tests are mild.** Replica termination is graceful (SIGTERM) at low load. The
  slow-replica fault has no GPU equivalent on this testbed and was not run.
- **The simulator is approximate.** It ranks configurations correctly against both sessions,
  but it is optimistic about tails near capacity. It has no model of timeouts, faults or stale
  metrics.
- **Laptop testbed unused.** The laptop pool ([ADR-0003](docs/adr/0003-laptop-testbed.md)) is
  documented and runnable but is not the source of any reported number.

## Roadmap

M0 skeleton → M1 proxy → M2 load generator → M3 policies → M4 admission and failures →
M5 auto-tuning → M6 ship. Details in [docs/roadmap.md](docs/roadmap.md).
