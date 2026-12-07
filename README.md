# Cachet

**A load balancer for LLM inference that sends each request to the replica already holding its
prompt in KV cache.**

[![ci](https://github.com/Kar6677thik/cachet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kar6677thik/cachet/actions/workflows/ci.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-informational)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-informational)](pyproject.toml)

Cachet sits in front of a pool of OpenAI-compatible replicas (vLLM or llama.cpp). It renders and
tokenizes each prompt the way the model does, tracks which replica holds which prefix, and
scores replicas on cached prefix, queue length and free KV cache. When the pool is full, it
answers 429 with Retry-After instead of letting requests time out.

[![Cachet overview: what it does, how it routes, what was measured](docs/media/cachet-overview.gif)](docs/media/cachet-overview.mp4)

**[Watch the full overview, 1 min 34 s (MP4)](docs/media/cachet-overview.mp4).** The film is rendered
from [an HTML scene file](docs/media/explainer/index.html) by
[a script](docs/media/explainer/render.mjs); its measured numbers come from the committed
results linked below.

## Results at a glance

Measured on three vLLM replicas of Qwen2.5-1.5B on Kaggle's 2× Tesla T4 (one GPU to itself, two
replicas sharing the other). Open-loop Poisson load, 3 repetitions, medians.

| what | result | evidence |
|---|---|---|
| Real multi-turn chat (ShareGPT), p95 time to first token | **−56%** at 0.8× and **−80%** at 1.1× round-robin saturation | [session 3](docs/results/kaggle-session-3.md), [raw data](results/k3-chat/20261204T122315Z) |
| Prompt tokens served from cache, chat | **≈ 50%** against 22–25% for round-robin, at every load | same runs |
| Agentic workload (24 shared system prompts), p95 TTFT | **−52% to −88%** against round-robin | [session 1](docs/results/kaggle-session-1.md), [raw data](results/k-policies/20261202T194302Z) |
| Overload at 3× saturation, admission control off → on | failed requests **60.9% → 0%**, **2.5×** as many served | [session 2](docs/results/kaggle-session-2.md), [raw data](results/k2-admission/20261204T062141Z) |
| Routing decision time, p99 | **49 µs** (target ≤ 200 µs) | [microbenchmark](results/microbench/20261204T115038Z) |
| Router overhead and throughput | **missed:** +1.95 ms p50 (target ≤ 1 ms); 158.7 of 250 req/s served | [stub runs](results/k3-stub/20261204T115043Z) |

Every number traces to raw Parquet files, the commit, the seed and a hardware manifest under
[`results/`](results). Predictions were committed before sessions 2 and 3, and the ones that
turned out wrong are reported as wrong.

## Problem

LLM servers cache the attention key/value state of prompt prefixes. Requests that share a
prefix (a system prompt, the earlier turns of a conversation, an agent scaffold) are much
cheaper on the replica that already holds it. Round-robin and least-connections balancers
ignore this and recompute prefixes, which inflates time to first token (TTFT). Pure cache
affinity has the opposite problem: it piles traffic onto a few replicas and blows up tail
latency.

Cachet reproduces, at small scale, the approach Google describes for GKE Inference Gateway in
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

How one request is routed:

1. **Render and tokenize** with the model's own chat template and tokenizer, so token counts
   match the replica's (checked against the replicas' reported counts in every session).
2. **Cut into 16-token blocks** and hash-chain them: each block's hash covers everything before
   it, so one hash names a whole prefix. Each replica has an LRU of block hashes sized to its
   KV cache.
3. **Score every replica:** the share of the prompt's blocks it holds, its queue per unit of
   capacity, and its free KV cache, weighted 3:3:2. The best score wins; the response
   carries `x-cachet-replica`.

What is in the box:

- **Streaming proxy** for `/v1/chat/completions` and `/v1/completions` (SSE and JSON), with one
  end-to-end deadline and at most one retry, only before the first byte.
- **Five policies** behind one strategy interface: `round_robin`, `random`, `least_requests`,
  `consistent_hash` with bounded loads, and `weighted_scorer`.
- **Admission control:** a bounded priority queue that sheds batch traffic first and returns 429
  with Retry-After from the measured drain rate.
- **Resilience:** active health checks, passive outlier ejection with backoff, a defined mode for
  stale or missing metrics, and fault injection (kill, slow, stale metrics) for experiments.
- **Load generator** (`loadgen`): open-loop Poisson arrivals; agentic, no-sharing and multi-turn
  chat workloads; one Parquet row per request; run manifests.
- **Simulator and auto-tuner:** a trace-driven pool simulator that reuses the router's own
  policies, searched with Optuna and checked on held-out traces.
- **Deployment:** kustomize manifests (probes, limits, PodDisruptionBudget, default-deny
  NetworkPolicy, EndpointSlice discovery), smoke-tested on kind in CI; Prometheus metrics,
  OpenTelemetry traces and a Grafana dashboard.

The code follows clean architecture (domain → application → adapters → entry points). Details
are in [docs/design.md](docs/design.md).

## Quick start

Development runs in WSL2 or Linux with [uv](https://docs.astral.sh/uv/) 0.13.7 and GNU make.

```bash
git clone https://github.com/Kar6677thik/cachet && cd cachet
make setup   # sync the locked environment, install the git hooks
make demo    # three stub replicas and the router: round-robin, then the weighted scorer
```

The demo needs no model or GPU. Its stub replicas cache prompts per slot and take longer to
prefill uncached tokens, so the effect of routing is visible; their latencies are synthetic.

| command | what it does |
|---|---|
| `make check` | lint, strict type checks, tests with the coverage gate |
| `make k8s-smoke` | deploys the manifests to a throwaway kind cluster with stub replicas, then tests discovery, streaming and failover (CI runs it on every pull request) |
| `make kaggle KAGGLE_USER=<user> EXPS="k-pilot k-policies"` | reruns session 1's headline experiments on Kaggle's free GPUs (needs a Kaggle API token in `~/.kaggle`) |
| `make help` | every target |

Run the router against your own replicas:

```bash
cat > cachet.yaml <<'EOF'
replicas:
  - {id: a, url: "http://10.0.0.11:8000", slots: 16, cache_tokens: 16384}
  - {id: b, url: "http://10.0.0.12:8000", slots: 8, cache_tokens: 16384}
routing:
  policy: weighted_scorer
  weights: {prefix: 3, queue: 3, kv: 2}
  tokenizer: {kind: hf, path: models/qwen2.5-1.5b-instruct}   # the replicas' model directory
admission: {enabled: true}   # off by default; on, overload gets 429 + Retry-After
EOF
uv run cachet serve --config cachet.yaml --port 8080
```

Experiments are YAML matrices in [`experiments/`](experiments), run with `loadgen bench <file>`.
Tables and plots come from the [`analysis/`](analysis) scripts, which read the raw Parquet.

## Results

Three sessions on Kaggle, each on the same pool: vLLM 0.33.0 serving Qwen2.5-1.5B-Instruct
(fp16), `g1` alone on one T4 (16 sequences), `g0a` and `g0b` sharing the other (8 each), every
KV cache capped at 16,384 tokens. Router and load generator run on the same 4-vCPU VM. Prefix
caches are emptied before every run. Load levels are fractions of round-robin saturation,
measured by a pilot with a rule fixed in advance ([`analysis/saturation.py`](analysis/saturation.py)).

Cells are the median of 3 repetitions with [min–max]. Each session's write-up has the full
tables, caveats and the commit it ran from.

### Multi-turn chat (session 3)

ShareGPT conversations of up to 6 turns, with think time between turns (mean 5 s). Round-robin
saturates at 2.0 conv/s, about 3.6 req/s.
[Write-up](docs/results/kaggle-session-3.md) · [raw data](results/k3-chat/20261204T122315Z).

| load | round_robin | least_requests | consistent_hash | weighted_scorer (3:3:2) | hit rate, scorer vs RR |
|---|---|---|---|---|---|
| 1.0 conv/s (0.5×) | 684 ms [677–712] | 569 [525–669] | 579 [419–608] | **415 [381–508]** (−39.3%) | 51.8% vs 24.9% |
| 1.6 conv/s (0.8×) | 1312 ms [1263–1733] | 787 [756–848] | 695 [629–789] | **575 [532–625]** (−56.2%) | 50.1% vs 24.5% |
| 2.2 conv/s (1.1×) | 3206 ms [1772–9392] | 893 [812–928] | 817 [803–847] | **631 [605–667]** (−80.3%) | 50.2% vs 22.2% |

![p95 TTFT by policy on chat](results/k3-chat/20261204T122315Z/plots/ttft_p95-chat.png)

- The weighted scorer has the lowest median p95 at every load. Its range is separated from
  every other policy's at 0.8× and 1.1×; at 0.5× it overlaps consistent hashing's
  (381–508 vs 419–608 ms).
- Much of the gain over round-robin is load balancing on an unequal pool: least-requests alone
  cuts p95 by 72% at 1.1×. The weighted scorer's median p95 is a further 27–29% below
  least-requests at every load, with separated ranges. That compares whole policies: the scorer
  adds prefix affinity and a KV term to the queue term, and these runs do not separate their
  contributions.
- Two predictions were wrong: the gain at 0.5× was not small, and at 1.1× it was close to the
  agentic result rather than well short of it.

### Agentic workload (session 1)

24 shared ~1,800-token system prompts with short user turns.
[Write-up](docs/results/kaggle-session-1.md) · [raw data](results/k-policies/20261202T194302Z).

| load | round_robin | least_requests | consistent_hash | weighted_scorer (3:3:2) | hit rate, scorer vs RR |
|---|---|---|---|---|---|
| 1.0 req/s | 1366 ms [1331–1373] | 1256 [1030–1302] | 760 [741–889] | **651 [588–718]** (−52.3%) | 89.1% vs 43.2% |
| 1.6 req/s | 1407 ms [1372–1950] | 1353 [1270–1491] | 812 [764–817] | **248 [183–360]** (−82.4%) | 93.5% vs 40.5% |
| 2.2 req/s | 2327 ms [1975–2470] | 1473 [1377–1670] | 871 [735–1335] | **267 [194–387]** (−88.5%) | 96.1% vs 44.0% |

Also in session 1, each with its raw data in the write-up:
- **No shared prefixes (control):** p95 1307 ms with round-robin and 1308 ms with the scorer. No
  gain and no harm when there is nothing to cache.
- **Scorer weights:** prefix-only, 3:3:2 and 3:5:2 all cut p95 by 40.8–43.5% against round-robin,
  with overlapping ranges.
- **Replica termination** (SIGTERM at 1.0 req/s): 0 errors in 6 runs, no requests to the stopped
  replica afterwards.
- **Stale metrics:** no measurable effect (p95 601 vs 596 ms).

### Admission control under overload (session 2)

48 shared prompts (about 90k tokens, more than the pool's 49k tokens of KV cache).
Round-robin saturates at 2.5 req/s.
[Write-up](docs/results/kaggle-session-2.md) · [raw data](results/k2-admission/20261204T062141Z).

| offered load | admission | p95 TTFT (served) | served req/s | shed (429) | failed (504 timeout) |
|---|---|---|---|---|---|
| 5.0 req/s (2×) | off | 4278 ms [4174–27614] | 4.62 | 0% | 0% |
| 5.0 req/s (2×) | on | 5544 ms [3230–8055] | 4.54 | 1.7% | 0% |
| 7.5 req/s (3×) | off | 59628 ms [58313–59648] | 1.82 | 0% | **60.9%** |
| 7.5 req/s (3×) | on | **8300 ms** [7926–10679] | **4.54** | 36.3% | **0%** |

Without admission control, the pool at 3× saturation collapsed: requests waited for the 30 s
first-byte timeout and most failed. With it, the router rejected excess requests quickly and
served 2.5× as many. At 2× the variants overlap. On the same workload, prefix-only and 3:3:2
routing both cut p95 by 86–90% against round-robin at 2.75 req/s; 3:3:2's median is 32% lower
than prefix-only's, but the ranges overlap.

### The router's own cost (session 3)

A zero-delay stub replica, measured directly and through Cachet, before the GPU replicas
started. [Raw data](results/k3-stub/20261204T115043Z) ·
[decision time](results/microbench/20261204T115038Z).

| measurement | result | target |
|---|---|---|
| routing decision p99 (index match + policy, 4 replicas, full index) | 31.6–49.3 µs across policies | ≤ 200 µs: **met** |
| TTFT overhead at 10 req/s, short (~60-token) prompts | +1.95 ms p50, +4.31 ms p99 | ≤ 1 ms / 2 ms: **missed** |
| TTFT overhead at 10 req/s, long (~1,550-token) prompts | +6.96 ms p50, +13.13 ms p99 | ≤ 1 ms / 2 ms: **missed** |
| throughput at 250 req/s offered (short prompts) | 158.7 req/s served; keeps up at 100 | ≥ 200 req/s: **missed** |
| peak router memory over 61 runs | 164 MiB | ≤ 256 MiB: **met** |

Tokenizing in a single Python process (about 3.5 ms per long prompt) is the bottleneck. That is
still 25–50× what this GPU pool can serve, so the router was never the bottleneck in a GPU run,
but it misses the targets set for it.

### Simulator and auto-tuning

[Notes](docs/results/simulator-and-tuning.md).
- **Accuracy.** Calibrated on session 1's round-robin runs, the simulator replays each real run's
  exact trace. It orders every pair of policies that the real runs clearly separate: 17 of 17 in
  session 1, 6 of 6 in session 2, and 14 of 14 on session 3's chat, which it was never fitted to.
  It is optimistic about tails near capacity, by up to 55%.
- **Tuning found nothing.** On the measured workload, 194 of 200 trials tied with the hand-set
  3:3:2. On a harder workload the tuned weights won on the training trace and lost on held-out
  traces. In simulation, having a load term matters; its exact weight does not.

### Requirements scorecard

From [design.md](docs/design.md) §2, as measured
([details](docs/results/kaggle-session-3.md#requirements-scorecard-n1n8)).

| id | requirement | status |
|---|---|---|
| N1 | router overhead p50 ≤ 1 ms, p99 ≤ 2 ms | **missed:** +1.95 / +4.31 ms (short prompts) |
| N2 | routing decision p99 ≤ 200 µs | **met:** ≤ 49.3 µs |
| N3 | ≥ 200 req/s against a stub | **missed:** 158.7 req/s at 250 offered |
| N4 | 200 ms scrape interval, stale after 3× | met by configuration; stale metrics had no measurable effect |
| N5 | killed replica out of rotation, then 0 errors | met for graceful termination at low load; crash under load not tested |
| N6 | shed < 1% below saturation | met where measured (thin evidence) |
| N7 | router memory ≤ 256 MiB | **met:** 164 MiB |
| N8 | TTFT SLOs set from data | set: chat at ≤ 0.8× saturation, p95 ≤ 750 ms, p99 ≤ 1,000 ms on this testbed |

## Design decisions

- [ADR-0001: Clean architecture with ports, strategies and one composition root](docs/adr/0001-clean-architecture.md)
- [ADR-0002: llama.cpp `llama-server` as the inference engine](docs/adr/0002-llama-cpp-backend.md)
- [ADR-0003: Single-laptop testbed with a heterogeneous replica pool](docs/adr/0003-laptop-testbed.md)
- [ADR-0004: Run the benchmark stack natively on Windows, develop in WSL2](docs/adr/0004-native-windows-benchmark-stack.md)
- [ADR-0005: Run benchmarks on Kaggle GPU notebooks with vLLM](docs/adr/0005-kaggle-gpu-testbed.md)
- [ADR-0006: ShareGPT as the dataset for the multi-turn chat workload](docs/adr/0006-chat-dataset.md)

## Limitations

- **Shared VMs, small model.** Kaggle VMs are noisy, and three vLLM engines, the router and the
  load generator share 4 vCPUs. Qwen2.5-1.5B with 16–64-token outputs. Results are relative to
  round-robin on the same session's hardware, not production absolutes.
- **Replayed conversations.** The chat traces are real ShareGPT conversations, but the assistant
  turns come from the dataset, not from the served model. The agentic traces are synthetic.
- **The router misses its own overhead and throughput targets (N1, N3).** Off-loop tokenization,
  several workers or incremental tokenization per conversation would address it; none is
  implemented.
- **Coarse load sweeps.** Session 1's saturation is a lower bound, and the pilots run one
  repetition per rate. Admission control was measured at two overload levels with one setting.
- **Mild failure tests.** Replica termination is graceful (SIGTERM) at low load. The slow-replica
  fault has no GPU equivalent on this testbed and was not run.
- **An approximate simulator.** It ranks configurations correctly but is optimistic about tails
  near capacity, and it has no model of timeouts, faults or stale metrics.
- **The laptop testbed is unused.** Its pool ([ADR-0003](docs/adr/0003-laptop-testbed.md)) is
  documented and runnable, but no reported number comes from it.

## Roadmap

M0 skeleton → M1 proxy → M2 load generator → M3 policies → M4 admission and failures →
M5 auto-tuning → M6 ship. All seven are done; [docs/roadmap.md](docs/roadmap.md) records what
each one delivered and what changed from the original plan.
