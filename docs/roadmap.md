# Roadmap

Each milestone ends with a green `make check` and a short results note in `docs/results/`.
Design and API changes go through [design.md](design.md) and an ADR first.

| Milestone | Scope | Exit criteria | Status |
|-----------|-------|---------------|--------|
| **M0 Skeleton** | uv workspace, ruff/mypy strict, pytest + hypothesis, pre-commit, commit-msg hook, CI (lint, types, tests, coverage gate, pip-audit, container build), Dockerfile, design doc, ADR-0001..0003 | `make check` green locally and in CI; owner has reviewed design.md | done |
| **M1 Proxy** | OpenAI-compatible streaming pass-through to one backend; round-robin over N; health checks; timeouts; `/healthz` `/readyz` `/metrics`; stub backend; llama.cpp build pinned; replicas pinned on P/E cores | router overhead vs direct measured (N1, N3); Q1–Q3 resolved | code done; overhead measured on the Kaggle pool: +4.1 ms p50, +10.0 ms p95 TTFT ([Kaggle session 1](results/kaggle-session-1.md)) |
| **M2 Load generator** | `loadgen`: Poisson arrivals, workloads (a)(b)(c), Parquet recorder, run manifest, licence check for model and dataset | round-robin baselines on all workloads, ≥ 3 reps; TTFT SLOs set from data (N8) | code done; round-robin baselines measured for agentic, skewed agentic and no-sharing ([Kaggle session 1](results/kaggle-session-1.md)); TTFT SLOs not yet set; chat (a) needs the dataset decision |
| **M3 Policies** | metrics scraper, tokenizer adapter, prefix index (property-tested), all five policies, contract tests | first comparison table (every policy × workloads × load levels) | code done; first comparison measured on agentic at three load levels, 3 reps ([Kaggle session 1](results/kaggle-session-1.md)); chat workload still open |
| **M4 Admission and failures** | admission queue, shedding, priority classes, outlier ejection, fault injection (kill, slow, stale metrics) | recovery time and error rate reported (N5, N6) | code done; graceful termination and stale metrics measured at low load ([Kaggle session 1](results/kaggle-session-1.md)); admission measured under real overload: at 3× saturation it prevents a timeout collapse (0% vs 60.9% failed, 2.5× served throughput) ([Kaggle session 2](results/kaggle-session-2.md)); slow replica not run (no GPU equivalent) |
| **M5 Auto-tuning** | Optuna over weights and admission thresholds; train / held-out / cross-workload split | generalisation gap reported; final experiment matrix | simulator calibrated on Kaggle session 1 and validated against it (17 of 17 separated pairs ranked correctly); tuning run on two workloads: no gain over 3:3:2 on held-out traces, a null result ([notes](results/simulator-and-tuning.md)); session-2 predictions recorded in advance and tested: qualitative predictions held, the prefix-only penalty was overstated (single-trace prediction), 6 of 6 separated pairs ranked correctly ([Kaggle session 2](results/kaggle-session-2.md)) |
| **M6 Ship** | k3d deployment on the laptop (selector-less Service + EndpointSlice to the replicas), Grafana dashboard, README results with plots and limitations, 2-minute demo script | one command reproduces the headline table | manifests, dashboard and README done; k3d run not yet exercised |

## Changes from the original brief

- **Where benchmarks run (2026-12-02):** the owner does not want sustained load on the laptop, so
  benchmark runs move to Kaggle GPU notebooks (M7). The laptop pool definition stays as a
  documented, runnable setup; its only measurements so far are pilots, which are not results.

- **Testbed:** the laptop replaces the home-server k3s node ([ADR-0003](adr/0003-laptop-testbed.md)).
  The GTX 1050 GPU replica is dropped; heterogeneity comes from P-cores vs E-cores and, if
  stable, the Intel iGPU.
- **M6:** "k3s deployment on the home server" becomes "k3d deployment on the laptop".
