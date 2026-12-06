# Roadmap

Each milestone ends with a green `make check` and a short results note in `docs/results/`.
Design and API changes go through [design.md](design.md) and an ADR first.

| Milestone | Scope | Exit criteria | Status |
|-----------|-------|---------------|--------|
| **M0 Skeleton** | uv workspace, ruff/mypy strict, pytest + hypothesis, pre-commit, commit-msg hook, CI (lint, types, tests, coverage gate, pip-audit, container build), Dockerfile, design doc, ADR-0001..0003 | `make check` green locally and in CI; owner has reviewed design.md | done |
| **M1 Proxy** | OpenAI-compatible streaming pass-through to one backend; round-robin over N; health checks; timeouts; `/healthz` `/readyz` `/metrics`; stub backend; llama.cpp build pinned; replicas pinned on P/E cores | router overhead vs direct measured (N1, N3); Q1–Q3 resolved | code done; overhead measured on the Kaggle pool: +4.1 ms p50 TTFT with vLLM ([session 1](results/kaggle-session-1.md)); against a stub, +1.95 ms p50 (short prompts) and +6.96 ms (long), throughput keeps up at 100 req/s but not 250: N1 and N3 missed, router CPU-bound by tokenization ([session 3](results/kaggle-session-3.md)) |
| **M2 Load generator** | `loadgen`: Poisson arrivals, workloads (a)(b)(c), Parquet recorder, run manifest, licence check for model and dataset | round-robin baselines on all workloads, ≥ 3 reps; TTFT SLOs set from data (N8) | done; round-robin baselines for agentic, skewed agentic and no-sharing ([session 1](results/kaggle-session-1.md)) and for ShareGPT chat ([session 3](results/kaggle-session-3.md), [ADR-0006](adr/0006-chat-dataset.md)); TTFT SLOs set from the chat data (N8) |
| **M3 Policies** | metrics scraper, tokenizer adapter, prefix index (property-tested), all five policies, contract tests | first comparison table (every policy × workloads × load levels) | done; every policy compared on agentic ([session 1](results/kaggle-session-1.md)) and chat ([session 3](results/kaggle-session-3.md)) at three load levels, 3 reps; decision p99 ≤ 49.3 µs (N2 met) |
| **M4 Admission and failures** | admission queue, shedding, priority classes, outlier ejection, fault injection (kill, slow, stale metrics) | recovery time and error rate reported (N5, N6) | code done; graceful termination and stale metrics measured at low load ([Kaggle session 1](results/kaggle-session-1.md)); admission measured under real overload: at 3× saturation it prevents a timeout collapse (0% vs 60.9% failed, 2.5× served throughput) ([Kaggle session 2](results/kaggle-session-2.md)); slow replica not run (no GPU equivalent) |
| **M5 Auto-tuning** | Optuna over weights and admission thresholds; train / held-out / cross-workload split | generalisation gap reported; final experiment matrix | simulator calibrated on Kaggle session 1 and validated against it (17 of 17 separated pairs ranked correctly); tuning run on two workloads: no gain over 3:3:2 on held-out traces, a null result ([notes](results/simulator-and-tuning.md)); session-2 predictions recorded in advance and tested: qualitative predictions held, the prefix-only penalty was overstated (single-trace prediction), 6 of 6 separated pairs ranked correctly ([Kaggle session 2](results/kaggle-session-2.md)); on session 3's chat traces (never fitted to chat), 14 of 14 separated pairs ranked correctly ([session 3](results/kaggle-session-3.md)) |
| **M6 Ship** | k3d deployment on the laptop (selector-less Service + EndpointSlice to the replicas), Grafana dashboard, README results with plots and limitations, 2-minute demo script | one command reproduces the headline table | done, with one change: the manifests are smoke-tested on kind in CI (router routes to stub replicas, survives a pod deletion) instead of a k3d run on the laptop, which the owner does not want loaded; dashboard, README results and `make demo` (two-minute demo, no GPU) done; `make kaggle KAGGLE_USER=<user> EXPS="k-pilot k-policies"` starts the headline experiments on Kaggle, and the run regenerates their tables (fetched with `kaggle kernels output`) |

## Changes from the original brief

- **Where benchmarks run (2026-12-02):** the owner does not want sustained load on the laptop, so
  benchmark runs move to Kaggle GPU notebooks (M7). The laptop pool definition stays as a
  documented, runnable setup; its only measurements so far are pilots, which are not results.

- **Testbed:** the laptop replaces the home-server k3s node ([ADR-0003](adr/0003-laptop-testbed.md)).
  The GTX 1050 GPU replica is dropped; heterogeneity comes from P-cores vs E-cores and, if
  stable, the Intel iGPU.
- **M6:** "k3s deployment on the home server" becomes "k3d deployment on the laptop".
- **M6 (2026-12-04):** "k3d deployment on the laptop" becomes "kind smoke test in CI", for the same
  reason benchmarks moved to Kaggle. The manifests are exercised on every push instead of once by hand.
