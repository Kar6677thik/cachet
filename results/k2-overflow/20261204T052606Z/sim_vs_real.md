| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| overflow | 1.25 | round_robin | 1415 | 1546 | +9% | 718 | 922 | 17.1% | 17.5% |
| overflow | 1.25 | w-1-0-0 | 933 | 1088 | +17% | 180 | 268 | 62.8% | 59.8% |
| overflow | 1.25 | w-3-3-2 | 1059 | 940 | -11% | 162 | 147 | 63.1% | 66.6% |
| overflow | 2 | round_robin | 2765 | 3378 | +22% | 970 | 1052 | 21.8% | 22.1% |
| overflow | 2 | w-1-0-0 | 1376 | 1416 | +3% | 291 | 580 | 61.6% | 59.3% |
| overflow | 2 | w-3-3-2 | 1336 | 1099 | -18% | 305 | 552 | 61.7% | 59.8% |
| overflow | 2.75 | round_robin | 15171 | 24720 | +63% | 4197 | 12706 | 24.0% | 24.4% |
| overflow | 2.75 | w-1-0-0 | 2177 | 1987 | -9% | 395 | 544 | 62.7% | 64.2% |
| overflow | 2.75 | w-3-3-2 | 1481 | 1484 | +0% | 305 | 658 | 63.3% | 62.2% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- overflow @ 1.25 req/s: 2 of 2 separated pairs in the same order; 1 within run-to-run spread
- overflow @ 2 req/s: 1 of 1 separated pairs in the same order; 2 within run-to-run spread
- overflow @ 2.75 req/s: 2 of 2 separated pairs in the same order; 1 within run-to-run spread
- **all:** 5 of 5 separated pairs in the same order; 4 within run-to-run spread

Prompt tokens: 6375 of 6375 regenerated prompts match the replicas' reported counts.
