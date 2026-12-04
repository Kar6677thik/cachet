# Simulator calibration and auto-tuning (M5), from Kaggle session 1

Everything here is simulation, calibrated on [Kaggle session 1](kaggle-session-1.md). No number
in this note is a measurement of real replicas, except the "real" columns copied from session 1.

## Calibration

The calibration is fitted from session 1's round-robin runs at 1.0 req/s (3 repetitions, 366
requests): [`experiments/kaggle/calibration.yaml`](../../experiments/kaggle/calibration.yaml).

```
uv run python analysis/calibrate.py results/k-policies/20261202T194302Z --variant round_robin \
    --cache blocks --device g0a=gpu0 --device g0b=gpu0 --device g1=gpu1 \
    --out experiments/kaggle/calibration.yaml
```

| replica | GPU | slots | KV cache (tokens) | prefill (tok/s) | fixed TTFT overhead | TPOT |
|---|---|---|---|---|---|---|
| g1 | 1 (alone) | 16 | 16,384 | 2,571 | 117 ms | 17.0 ms |
| g0a | 0 (shared) | 8 | 16,384 | 1,911 | 112 ms | 20.3 ms |
| g0b | 0 (shared) | 8 | 16,384 | 1,898 | 124 ms | 17.7 ms |

## Making the simulator fit vLLM

The simulator was written for llama-server. On the first comparison it was badly wrong for
vLLM: p50 TTFT was about 25 ms simulated against 118–600 ms real, and round-robin hit rates
were 51–60% simulated against 41–44% real. It nonetheless ranked the policies in the right
order. Three model changes followed, each one targeting a mismatch the data showed:

1. **The vLLM prefix cache** is one shared LRU of hash-chained blocks, and running sequences
   count against it. The llama-server model gave every slot its own prompt *plus* a host cache,
   which overstated the cache.
2. **A fixed per-request overhead** covers scheduling, the first decode step and HTTP on a
   contended 4-vCPU VM. This brought p50 for prefix-aware policies from 25–28 ms to
   135–147 ms simulated (118–139 ms real).
3. **Shared-GPU prefill.** `g0a` and `g0b` share one T4. The model serialises their prefills,
   which overstates contention, because vLLM batches prefills and two engines time-slice the
   GPU. Round-robin's p95 comes out up to 19% high. A processor-sharing model would be closer;
   it has not been built, because ranking is already right.

## How far to trust it

[`analysis/sim_vs_real.py`](../../analysis/sim_vs_real.py) replays every real run's exact
trace, regenerated from the experiment config and seed, through the simulator. In every
experiment, 100% of the regenerated prompts match the token counts vLLM reported (6,968 in
k-policies), so the traces and tokenizer are exact.

| experiment | in calibration? | p95 error, median and range | ranking (pairs the real runs separate) |
|---|---|---|---|
| [k-policies](../../results/k-policies/20261202T194302Z/sim_vs_real.md) | round-robin @ 1.0 only | ±11% median; −45% to +35% | 17 of 17 |
| [k-weights](../../results/k-weights/20261202T210819Z/sim_vs_real.md) | no | −9% to +23% | 3 of 4 (see below) |
| [k-control](../../results/k-control/20261202T205618Z/sim_vs_real.md) | no | +4% to +5% | no separated pairs |
| [k-admission](../../results/k-admission/20261202T220312Z/sim_vs_real.md) | no | −46% to −54% | no separated pairs |

- **k-weights.** The one "miss" is `w-3-5-2` vs `w-3-3-2`, whose real repetition ranges miss
  each other by 0.2 ms (588.6 vs 588.8 ms). The simulator ties them. Like the real runs, it
  finds the three weightings indistinguishable.
- **Weakness.** At high hit rates and high load (scorer at 2.2 and 3.0 req/s), the simulator
  underestimates p95 by 45–54%. The real tail there includes effects the model leaves out,
  such as decode interference and CPU contention. Simulated tail numbers in that regime are
  optimistic.

**Verdict:** good enough to rank configurations and to search with, but not to quote absolute
latencies. Every tuned result still has to be validated on real replicas.

## Tuning results: nothing to find beyond "include a load term"

Each run uses 200 Optuna TPE trials, with the shed rate capped at 1% and admission thresholds
tuned too. Command: [`experiments/kaggle/tune.sh`](../../experiments/kaggle/tune.sh).

**Session 1's workload** (24 prompts; [report](../../results/tune/20261203T144334Z/report.json)).
194 of the 200 trials tie with the best (147 ms simulated p95 on the training trace). The tuner
returns the hand-set 3:3:2 because it is trial 0. The scores below are simulated p95, in ms:

| config | train | later sample | 3.0 req/s | skewed |
|---|---|---|---|---|
| tuned (= 3:3:2) | 147 | 148 | 147 | 187 |
| round-robin | 2,792 | 2,699 | 10,712 | 940 |

**Cache-overflow workload** (48 prompts; [report](../../results/tune/20261203T144649Z/report.json)).
The tuner found about 3.1:3.1:3.1, oversubscription 2.9 and max wait 3.9 s. It beats 3:3:2 on
the training trace but loses on both held-out samples of the same workload:

| config | train | later sample | 3.5 req/s | 24-prompt workload |
|---|---|---|---|---|
| tuned | **1,398** | 1,518 | 1,707 | 149 |
| 3:3:2 | 1,523 | **1,413** | **1,625** | 149 |
| round-robin | 44,817 | 71,201 | 311,549 | 2,661 |

The training-trace gain is overfitting to one trace, not an improvement. This is a null
result: there is no evidence that tuned weights beat 3:3:2, and no tuned variant was sent to real
hardware.

A small simulated sweep ([`analysis/sim_sweep.py`](../../analysis/sim_sweep.py)) shows what does
matter. Once a load term is present (3:3:2, 3:5:2, 1:1:0, 1:3:0), the exact weights change little.
The large difference is between **prefix-only** (1:0:0) and **prefix plus load**:
- When the prompt working set overflows the pool's cache, prefix-only overloads the replicas
  holding popular prefixes.
- When there is no pressure, prefix-only is slightly better (322 vs 640 ms at 2.2 req/s on the
  24-prompt workload), because the load term costs a little when it isn't needed.

## Predictions recorded before session 2

Session 2 tests that finding on real replicas. These predictions were written
([`results/sim-predictions/20261203T145340Z`](../../results/sim-predictions/20261203T145340Z),
command in `command.txt`) before session 2 ran:

1. **k2-overflow** (48 prompts):
   - Round-robin is far worse than both cache-aware variants from about 2 req/s.
   - Prefix-only and 3:3:2 are close up to about 2 req/s.
   - Above 2 req/s, prefix-only degrades much faster: 2.9 vs 1.5 s simulated p95 at
     2.5 req/s, and 15.2 vs 1.7 s at 3.5 req/s.
2. **k2-admission** (48 prompts, 3:3:2):
   - Admission control changes nothing until the pool is overloaded (about 6 req/s in
     simulation, probably lower on real hardware because the simulator is optimistic at high
     load).
   - Past that point it bounds served p95 at about 10 s by shedding, while p95 without it grows
     without bound (95 s at 8 req/s).

**Outcome** ([session 2](kaggle-session-2.md#predictions-vs-outcome)):
- Every qualitative prediction held.
- The size of the prefix-only penalty did not: 2.2 vs 1.5 s p95 at 2.75 req/s, with overlapping
  ranges. On the exact real traces the simulator also gives about 2.0 s, so the larger predicted
  gap came from the single trace used for the prediction.
- Without admission control at 3× saturation, the real pool collapsed: 61% of requests timed
  out. With it, nothing timed out and 2.5× as many requests were served. The simulator has no
  timeouts and so missed the collapse.
