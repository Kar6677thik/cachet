| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| overflow | 5 | admission | 5544 | 2485 | -55% | 1099 | 813 | 55.9% | 60.8% |
| overflow | 5 | no-admission | 4278 | 2485 | -42% | 1386 | 813 | 53.8% | 60.8% |
| overflow | 7.5 | admission | 8300 | 10413 | +25% | 3105 | 7504 | 44.8% | 44.3% |
| overflow | 7.5 | no-admission | 59628 | 86848 | +46% | 29200 | 52852 | 34.6% | 42.4% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- overflow @ 5 req/s: 0 of 0 separated pairs in the same order; 1 within run-to-run spread
- overflow @ 7.5 req/s: 1 of 1 separated pairs in the same order; 0 within run-to-run spread
- **all:** 1 of 1 separated pairs in the same order; 1 within run-to-run spread

Prompt tokens: 6713 of 6713 regenerated prompts match the replicas' reported counts.
