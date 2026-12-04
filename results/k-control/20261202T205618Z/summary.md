| workload | rate | variant | reps | ttft_p50 | ttft_p95 | ttft_p99 | tpot_p50 | req_per_s | hit_rate | imbalance_cv | shed_rate | error_rate | Δ p95 TTFT vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nosharing | 0.5 | round_robin | 3 | 742 [739–753] | 1307 [1268–1422] | 1324 [1297–1446] | 17 [16–17] | 0.43 [0.42–0.49] | 0.0% [0.0%–0.0%] | 0.27 [0.27–0.28] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | – |
| nosharing | 0.5 | weighted_scorer | 3 | 742 [711–743] | 1308 [772–1353] | 1352 [1294–1399] | 16 [16–17] | 0.43 [0.42–0.49] | 0.0% [0.0%–0.0%] | 0.28 [0.20–0.39] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | +0.0% |
Latencies in ms. Cells: median across repetitions [min–max].
