Host: x86_64, 4 CPUs, Python 3.12.3; commit `0c40ebd`. Prompts: 1549 tokens on average.

| step | p50 (µs) | p99 (µs) | max (µs) | samples |
|---|---|---|---|---|
| tokenize | 3514.4 | 4831.7 | 5774.8 | 500 |
| hash_blocks | 332.5 | 515.3 | 695.6 | 500 |

Decision (index match + choose, 4 replicas, full index); N2 target p99 <= 200 µs:

| policy | p50 (µs) | p99 (µs) | max (µs) | samples | N2 |
|---|---|---|---|---|---|
| consistent_hash | 19.4 | 38.7 | 672.4 | 10000 | met |
| least_requests | 20.7 | 38.1 | 277.0 | 10000 | met |
| random | 16.8 | 31.9 | 72.0 | 10000 | met |
| round_robin | 16.6 | 31.6 | 91.9 | 10000 | met |
| weighted_scorer | 24.3 | 49.3 | 187.8 | 10000 | met |
