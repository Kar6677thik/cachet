| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| agentic | 1 | consistent_hash | 760 | 922 | +21% | 134 | 147 | 76.9% | 77.8% |
| agentic | 1 | least_requests | 1256 | 1160 | -8% | 596 | 719 | 40.2% | 41.9% |
| agentic | 1 | round_robin | 1366 | 1444 | +6% | 600 | 719 | 43.2% | 43.6% |
| agentic | 1 | weighted_scorer | 651 | 882 | +35% | 134 | 135 | 89.1% | 90.3% |
| agentic | 1.6 | consistent_hash | 812 | 932 | +15% | 134 | 147 | 79.1% | 73.7% |
| agentic | 1.6 | least_requests | 1353 | 1321 | -2% | 617 | 719 | 34.9% | 37.3% |
| agentic | 1.6 | round_robin | 1407 | 1603 | +14% | 600 | 719 | 40.5% | 41.1% |
| agentic | 1.6 | weighted_scorer | 248 | 265 | +7% | 118 | 135 | 93.5% | 93.5% |
| agentic | 2.2 | consistent_hash | 871 | 904 | +4% | 139 | 147 | 75.8% | 75.7% |
| agentic | 2.2 | least_requests | 1473 | 1493 | +1% | 633 | 719 | 41.2% | 44.2% |
| agentic | 2.2 | round_robin | 2327 | 2771 | +19% | 618 | 719 | 44.0% | 44.5% |
| agentic | 2.2 | weighted_scorer | 267 | 147 | -45% | 118 | 135 | 96.1% | 96.1% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- agentic @ 1 req/s: 6 of 6 separated pairs in the same order; 0 within run-to-run spread
- agentic @ 1.6 req/s: 5 of 5 separated pairs in the same order; 1 within run-to-run spread
- agentic @ 2.2 req/s: 6 of 6 separated pairs in the same order; 0 within run-to-run spread
- **all:** 17 of 17 separated pairs in the same order; 1 within run-to-run spread

Prompt tokens: 6968 of 6968 regenerated prompts match the replicas' reported counts.
