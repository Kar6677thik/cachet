# ADR-0005: Run benchmarks on Kaggle GPU notebooks with vLLM

- Status: accepted (owner decision, 2026-12-02)
- Date: 2026-12-02

## Context

ADR-0003 put the whole benchmark on the owner's laptop. The owner does not want hours of
sustained load on that machine. The owner has a Kaggle account (phone-verified, so notebooks
get GPUs and internet) with a weekly free GPU quota.

A probe notebook (`deploy/kaggle/probe/probe.py`, 2026-12-02) established the environment:
2× Tesla T4 (15 GiB each, driver 580, CUDA 13), 4 vCPUs (Intel Xeon @ 2.00 GHz), 31 GiB RAM,
internet access. vLLM 0.33.0 installs and serves Qwen2.5 on a T4 with its Triton attention
backend (start-up 145 s for 0.5B). It exports `vllm:num_requests_running`,
`vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc`, and reports
`usage.prompt_tokens_details.cached_tokens`: a 735-token request took 0.945 s cold and
0.111 s with 720 tokens served from the prefix cache (single requests: sizing only, not results).

## Decision

- Benchmarks run in a private Kaggle script notebook (`deploy/kaggle/runner/run.py`), pushed and
  collected with the official `kaggle` CLI by `deploy/kaggle/push.py`. The code travels as a
  private dataset built with `git archive` of a clean commit, so every result names its commit.
- Engine: vLLM 0.33.0, model Qwen2.5-1.5B-Instruct in fp16 (T4 has no bf16).
- Pool (`deploy/kaggle/replicas.sh`): `g1` alone on GPU 1 (16 sequences), `g0a` and `g0b` sharing
  GPU 0 (8 sequences each). Unequal capacity is deliberate. Every replica's KV cache is capped at
  1,024 blocks × 16 tokens so the prompt working set (24 prompts × ~1,800 tokens) exceeds any one
  replica's cache but fits the pool.
- Router and load generator run in the same VM: no WAN hop in any measured latency.
- Load levels are fractions of the round-robin pool's saturation, measured by a pilot sweep at the
  start of the same session with a rule fixed in advance (`analysis/saturation.py`). If the pilot
  cannot establish saturation, the dependent experiments are skipped, not run at a guessed rate.
- Between runs, prefix caches are emptied with vLLM's `/reset_prefix_cache` (dev mode) instead of
  restarting replicas, which takes minutes on a T4.

## Alternatives considered

- **Keep the laptop.** Rejected by the owner.
- **Quadrillion GPU hours.** No documented access method was available.
- **llama.cpp CUDA build on Kaggle.** Same engine as the laptop, but no KV-usage gauge, so the
  KV scorer could only run on its fallback. Rejected in favour of vLLM.
- **Four replicas (two per GPU).** Four vLLM engines plus router and load generator on 4 vCPUs
  would make CPU contention the bottleneck. Rejected for three.

## Consequences

- Kaggle VMs are shared and noisy, sessions are capped at 12 h, and four processes busy-poll on
  4 vCPUs. Results are relative to round-robin on the same session's hardware; the README must say
  so and must not compare them with the laptop pilots.
- The laptop pool (ADR-0003, ADR-0004) remains documented and runnable but is not the source of
  any reported number.
- The slow-replica fault (CPU affinity squeeze) has no GPU equivalent here and is not run.
