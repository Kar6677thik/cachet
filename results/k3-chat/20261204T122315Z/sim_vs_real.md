| workload | rate | variant | real p95 (ms) | sim p95 (ms) | p95 error | real p50 (ms) | sim p50 (ms) | real hit | sim hit |
|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | consistent_hash | 579 | 571 | -2% | 152 | 232 | 40.4% | 43.1% |
| chat | 1 | least_requests | 569 | 646 | +14% | 152 | 241 | 26.7% | 29.4% |
| chat | 1 | round_robin | 684 | 732 | +7% | 198 | 263 | 24.9% | 26.0% |
| chat | 1 | weighted_scorer | 415 | 467 | +13% | 137 | 207 | 51.8% | 51.8% |
| chat | 1.6 | consistent_hash | 695 | 680 | -2% | 205 | 264 | 37.6% | 39.7% |
| chat | 1.6 | least_requests | 787 | 781 | -1% | 218 | 297 | 29.3% | 28.0% |
| chat | 1.6 | round_robin | 1312 | 1074 | -18% | 274 | 333 | 24.5% | 25.6% |
| chat | 1.6 | weighted_scorer | 575 | 517 | -10% | 188 | 236 | 50.1% | 51.1% |
| chat | 2.2 | consistent_hash | 817 | 778 | -5% | 215 | 264 | 34.8% | 38.0% |
| chat | 2.2 | least_requests | 893 | 822 | -8% | 230 | 289 | 26.6% | 27.7% |
| chat | 2.2 | round_robin | 3206 | 1440 | -55% | 438 | 382 | 22.2% | 24.5% |
| chat | 2.2 | weighted_scorer | 631 | 589 | -7% | 194 | 227 | 50.2% | 49.7% |

Ranking agreement on p95 (pairs of variants the real runs clearly separate):

- chat @ 1 req/s: 4 of 4 separated pairs in the same order; 2 within run-to-run spread
- chat @ 1.6 req/s: 5 of 5 separated pairs in the same order; 1 within run-to-run spread
- chat @ 2.2 req/s: 5 of 5 separated pairs in the same order; 1 within run-to-run spread
- **all:** 14 of 14 separated pairs in the same order; 4 within run-to-run spread

Prompt tokens: 17664 of 17664 regenerated prompts match the replicas' reported counts.
