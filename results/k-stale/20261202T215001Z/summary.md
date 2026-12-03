| workload | rate | variant | reps | ttft_p50 | ttft_p95 | ttft_p99 | tpot_p50 | req_per_s | hit_rate | imbalance_cv | shed_rate | error_rate | Δ p95 TTFT vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 1.6 | fresh | 3 | 118 [109–119] | 601 [519–630] | 820 [799–1425] | 17 [17–17] | 1.62 [1.60–1.66] | 90.3% [90.0%–93.3%] | 0.16 [0.12–0.37] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | – |
| agentic | 1.6 | stale-after-40s | 3 | 101 [87–102] | 596 [226–646] | 920 [817–1325] | 17 [17–17] | 1.62 [1.60–1.66] | 93.4% [90.1%–93.5%] | 0.24 [0.18–0.36] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | – |
Latencies in ms. Cells: median across repetitions [min–max].
