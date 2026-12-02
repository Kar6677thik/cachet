# ADR-0003: Single-laptop testbed with a heterogeneous replica pool

- Status: accepted (owner decision, 2026-11-28)
- Date: 2026-11-28

## Context

The original plan ran 2–4 replicas on a home-server k3s node with a GTX 1050 (one GPU replica,
the rest CPU-only). A read-only survey of that server found:

- a 4-core / 8-thread 15 W laptop-class CPU (i5-8250U) that throttles under sustained single-core
  load;
- ≈ 3.7 GiB free of 7.6 GiB RAM, swap in use, and container memory limits already overcommitted;
- production services that share every core (no CPU manager static policy, so no exclusive
  pinning without a k3s restart);
- a GTX 1050 with 4 GiB VRAM that is idle, but the NVIDIA container toolkit and device plugin are
  not installed, and installing them restarts k3s, which interrupts every hosted service.

Saturation benchmarks there would measure the server's cooling and its neighbours, not the router,
and would put live services at risk.

The development laptop has an Intel Core Ultra 5 225H (14 cores, mixed P-cores, E-cores and
low-power E-cores; AVX2 and AVX-VNNI), an Intel integrated GPU and 14.9 GiB RAM, running Windows 11
with WSL2.

## Decision

Run everything on the laptop. Leave the home server untouched.

- **Replicas:** native Windows `llama-server` processes. The pool is heterogeneous by
  construction: a replica on P-cores, replicas on E-cores and, if stable, a Vulkan replica on the
  iGPU (design.md, section 3.1). Each is pinned to its own cores with llama.cpp's CPU-affinity
  options.
- **Router, load generator, Prometheus, Grafana:** WSL2 for development (option (a) chosen by the
  owner). Benchmark placement is decided by measurement in M1 (design.md, Q1).
- **Kubernetes (M6):** manifests are exercised on a local k3s-in-Docker cluster (k3d) on the laptop.
  Replicas outside the cluster are reached through a selector-less Service and EndpointSlice,
  which also exercises the k8s discovery adapter.
- **Development tooling:** WSL2 Debian with uv and GNU make; CI on GitHub-hosted Ubuntu runners.

## Alternatives considered

- **Home server as originally planned.** Rejected for the reasons above.
- **Laptop plus the home server's GTX 1050 as a remote replica.** It would give a real
  GPU-vs-CPU pool, but needs the toolkit install (a short outage of every hosted service) and
  adds network latency that would confound TTFT. Possible later if the owner approves; not
  needed for the core results.
- **Everything inside WSL2.** Simplest, but WSL2 vCPUs are scheduled by Windows onto any
  physical core, so P/E pinning is impossible and the iGPU path is immature. Kept as a fallback
  if native Windows replicas turn out noisier.

## Consequences

- Replicas, router and load generator share one machine and one memory bus. CPU pinning limits
  interference but cannot remove it (shared L3, memory bandwidth, thermals). The README states
  this limitation.
- Laptop power and thermal management add noise: benchmarks run on AC power in a fixed power
  mode, with cool-downs between repetitions, and the manifest records these settings.
- Heterogeneity comes from P vs E cores (and possibly the iGPU) instead of GPU vs CPU. The
  capacity-aware scoring story stays the same: affinity must not drown the fast replica or starve
  the slow ones.
- The M6 milestone changes from "k3s deployment on the home server" to "k3d deployment on the
  laptop"; docs/roadmap.md reflects this.
