# ADR-0002: llama.cpp `llama-server` as the inference engine

- Status: proposed (M0 review)
- Date: 2026-11-28

## Context

Cachet needs 2–4 inference replicas that:

- expose an OpenAI-compatible HTTP API with SSE streaming;
- reuse KV cache for shared prompt prefixes;
- expose server metrics (queue depth, running requests, ideally KV usage) for the scraper;
- run on the testbed ([ADR-0003](0003-laptop-testbed.md)): an Intel laptop CPU with AVX2/AVX-VNNI
  and an Intel iGPU, with **no NVIDIA GPU**.

## Decision

Use **llama.cpp `llama-server`**, pinned to one release build and recorded in every results
manifest, serving **Qwen2.5-0.5B-Instruct GGUF Q4_K_M** (1.5B optional).

- CPU replicas use the CPU (AVX2) build; the iGPU replica uses the Vulkan build.
- Relevant server options: `--metrics` (Prometheus endpoint), `--parallel N` (slots),
  `-c` (total context, shared across slots), prompt caching per slot, and CPU-affinity options for
  pinning. Exact flag names and defaults are verified against `llama-server --help` of the pinned
  build in M1 (design.md, Q2).
- The backend sits behind the `Backend` port, so another engine can be added later without
  touching use cases.

## Alternatives considered

- **vLLM.** It's the reference engine for prefix-aware routing (automatic prefix caching, rich
  metrics), but it needs an NVIDIA GPU with compute capability ≥ 7.0 (or a supported accelerator)
  for its main builds. The testbed has none. Rejected for this testbed; the port keeps room for it.
- **SGLang.** Its RadixAttention is the closest match to the prefix-sharing story, but it has the
  same GPU requirement as vLLM. Rejected for the same reason.
- **Ollama.** It wraps llama.cpp, but hides slot and cache control and has a thinner metrics
  surface. Rejected: the router needs those signals.
- **A mock engine only.** Useful for router-overhead and correctness tests (M1 stub backend), but
  it can't show real prefill savings. Kept as a test tool, not as the benchmark backend.

## Consequences

- Prefix reuse in llama-server is per slot, plus a host-RAM prompt cache in recent builds, rather
  than vLLM's block-level paged cache. The router's per-replica LRU approximates it; the gap
  between estimated and actual hit rate is reported as its own metric.
- The metrics llama-server exposes may not include KV-cache usage in every build. The KV scorer
  must then degrade to a defined fallback (design.md, section 9), and the README says so.
- A 0.5B model means absolute latencies are small and not production-representative. Results
  are reported as relative improvements over round-robin on identical hardware.
- Model and engine licences (Qwen2.5 licence, llama.cpp MIT) are recorded in the M2 licence check.
