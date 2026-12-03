| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| skewed | 1.6 | round_robin | 1033 | 940 | -9% | 156 | 147 | 67.1% | 68.1% |
| skewed | 1.6 | w-1-0-0 | 612 | 719 | +18% | 118 | 135 | 91.6% | 91.6% |
| skewed | 1.6 | w-3-3-2 | 591 | 719 | +22% | 126 | 135 | 90.7% | 91.0% |
| skewed | 1.6 | w-3-5-2 | 584 | 719 | +23% | 127 | 135 | 91.6% | 91.0% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- skewed @ 1.6 req/s: 3 of 4 separated pairs in the same order; 2 within run-to-run spread
- **all:** 3 of 4 separated pairs in the same order; 2 within run-to-run spread

Prompt tokens: 2328 of 2328 regenerated prompts match the replicas' reported counts.
