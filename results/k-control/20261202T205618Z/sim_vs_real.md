| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| nosharing | 0.5 | round_robin | 1307 | 1367 | +5% | 742 | 920 | 0.0% | 0.0% |
| nosharing | 0.5 | weighted_scorer | 1308 | 1358 | +4% | 742 | 920 | 0.0% | 0.0% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- nosharing @ 0.5 req/s: 0 of 0 separated pairs in the same order; 1 within run-to-run spread
- **all:** 0 of 0 separated pairs in the same order; 1 within run-to-run spread

Prompt tokens: 348 of 348 regenerated prompts match the replicas' reported counts.
