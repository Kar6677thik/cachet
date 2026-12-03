| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| agentic | 3 | admission | 283 | 153 | -46% | 123 | 135 | 95.2% | 95.0% |
| agentic | 3 | no-admission | 336 | 153 | -54% | 120 | 135 | 94.9% | 95.0% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- agentic @ 3 req/s: 0 of 0 separated pairs in the same order; 1 within run-to-run spread
- **all:** 0 of 0 separated pairs in the same order; 1 within run-to-run spread

Prompt tokens: 2208 of 2208 regenerated prompts match the replicas' reported counts.
