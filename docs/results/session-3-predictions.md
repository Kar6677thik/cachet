# Kaggle session 3: plan and predictions (written before the run)

These expectations were committed before session 3 started, so that the results can be checked
against them rather than explained after the fact. They are judgement calls from sessions 1
and 2, not simulator output. Simulating the chat workload needs the 670 MB dataset, which is
only downloaded on the benchmark VM.

## What runs

1. **`k3-stub`, router cost on an idle VM.** It runs before the GPU replicas start.
   - A zero-delay stub replica, measured directly and through Cachet with the real Qwen2.5
     tokenizer.
   - Prompts: short (~60 tokens) and agentic-length (~1,800 tokens).
   - Rates: 10, 100 and 250 req/s; 3 repetitions.
   - Targets: N1 (overhead) and N3 (≥ 200 req/s); the router's peak memory gives N7.
2. **`analysis/decision_time.py`, routing decision time (N2).** The prefix-index match plus
   `choose`, for every policy, with four full LRUs. Tokenizing and hashing are timed separately.
3. **`k3-pilot`, round-robin saturation on chat.** ShareGPT conversations
   ([ADR-0006](../adr/0006-chat-dataset.md)), rated in conversations per second, using the
   realised-arrival rule (`analysis/saturation.py`).
4. **`k3-chat`, policy comparison on chat.** Round-robin, least-requests, consistent hashing
   and the 3:3:2 weighted scorer at 0.5×, 0.8× and 1.1× saturation, 3 repetitions.
   `analysis/sim_vs_real.py` replays the exact traces on the VM afterwards.

## Predictions

1. **N2 is met.** The decision p99 stays far below 200 µs for every policy: the index match
   and scoring are a few microseconds of pure Python over four replicas.
2. **N1 is missed for long prompts.** The router's per-request cost is dominated by rendering
   the chat template and tokenizing, which takes milliseconds for an 1,800-token prompt. That
   is consistent with session 1's +4.1 ms. Expected:
   - TTFT p50 overhead above 1 ms for agentic-length prompts;
   - closer to 1 ms for short ones.
3. **N3 is uncertain.** At 250 req/s the load generator itself may be the limit. The direct
   variant measures that ceiling. If the router keeps up with the direct variant at 250 req/s
   on short prompts, N3 is met. For long prompts, tokenization will probably make it fall
   behind.
4. **N7 is met:** the router's peak RSS stays well under 256 MiB.
5. **On chat, prefix-aware routing still wins, but by less than on the agentic workload.**
   - A conversation's history is reused only by its own later turns.
   - Expected at 0.8× and 1.1× saturation:
     - the weighted scorer and consistent hashing both have lower p95 TTFT than round-robin
       and least-requests;
     - the weighted scorer's hit rate is at least 20 points above round-robin's.
   - Expected at 1.1×: a p95 reduction against round-robin of 30% or more, well short of the
     82–88% seen on the agentic workload.
   - At 0.5×, differences are small and may sit within run-to-run spread.
