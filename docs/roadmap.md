# Roadmap

Each milestone ends with a green `make check` and a short results note in `docs/results/`.
Design and API changes go through [design.md](design.md) and an ADR first.

| Milestone | Scope | Exit criteria | Status |
|-----------|-------|---------------|--------|
| **M0 Skeleton** | uv workspace, ruff/mypy strict, pytest + hypothesis, pre-commit, commit-msg hook, CI (lint, types, tests, coverage gate, pip-audit, container build), Dockerfile, design doc, ADR-0001..0003 | `make check` green locally and in CI; owner has reviewed design.md | **in review** |
| **M1 Proxy** | OpenAI-compatible streaming pass-through to one backend; round-robin over N; health checks; timeouts; `/healthz` `/readyz` `/metrics`; stub backend; llama.cpp build pinned; replicas pinned on P/E cores | router overhead vs direct measured (N1, N3); Q1–Q3 resolved | not started |
| **M2 Load generator** | `loadgen`: Poisson arrivals, workloads (a)(b)(c), Parquet recorder, run manifest, licence check for model and dataset | round-robin baselines on all workloads, ≥ 3 reps; TTFT SLOs set from data (N8) | not started |
| **M3 Policies** | metrics scraper, tokenizer adapter, prefix index (property-tested), all five policies, contract tests | first comparison table (every policy × workloads × load levels) | not started |
| **M4 Admission and failures** | admission queue, shedding, priority classes, outlier ejection, fault injection (kill, slow, stale metrics) | recovery time and error rate reported (N5, N6) | not started |
| **M5 Auto-tuning** | Optuna over weights and admission thresholds; train / held-out / cross-workload split | generalisation gap reported; final experiment matrix | not started |
| **M6 Ship** | k3d deployment on the laptop (selector-less Service + EndpointSlice to the replicas), Grafana dashboard, README results with plots and limitations, 2-minute demo script | one command reproduces the headline table | not started |

## Changes from the original brief

- **Testbed:** the laptop replaces the home-server k3s node ([ADR-0003](adr/0003-laptop-testbed.md)).
  The GTX 1050 GPU replica is dropped; heterogeneity comes from P-cores vs E-cores and, if
  stable, the Intel iGPU.
- **M6:** "k3s deployment on the home server" becomes "k3d deployment on the laptop".
