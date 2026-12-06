| workload | rate | variant | reps | ttft_p50 | ttft_p95 | ttft_p99 | tpot_p50 | req_per_s | hit_rate | imbalance_cv | shed_rate | error_rate | Δ p95 TTFT vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 1 | round_robin | 3 | 589 [589–590] | 956 [916–1134] | 1255 [1194–1266] | 17 [17–17] | 0.99 [0.92–1.08] | 41.4% [41.0%–41.6%] | 0.63 [0.61–0.65] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | – |
| agentic | 1 | w-3-5-2 | 3 | 134 [134–134] | 732 [710–744] | 820 [819–900] | 17 [17–17] | 1.00 [0.92–1.09] | 76.5% [70.6%–77.8%] | 0.53 [0.46–0.75] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | -23.4% |
Latencies in ms. Cells: median across repetitions [min–max].
