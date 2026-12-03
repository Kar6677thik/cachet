import math
import random
from dataclasses import replace

import pytest

from cachet.domain.routing import RoundRobinPolicy
from cachet.domain.scoring import (
    PrefixAffinityScorer,
    QueueDepthScorer,
    WeightedScorer,
    WeightedScorerPolicy,
)
from cachet.simulation.model import (
    AdmissionModel,
    PoolSimulator,
    ReplicaModel,
    SimRequest,
    SimResult,
    p95_ttft,
    shed_rate,
)

BS = 16


def replica(rid: str = "r0", slots: int = 1, host: int = 10_000) -> ReplicaModel:
    return ReplicaModel(rid, slots, prefill_tps=100.0, tpot_s=0.01, host_cache_tokens=host)


def req(
    conv: str, start: float, prefix: int, n_blocks: int = 10, turn: int = 0, think: float = 0.0
) -> SimRequest:
    blocks = tuple(prefix * 1000 + i for i in range(n_blocks))
    return SimRequest(conv, turn, start, think, blocks, n_blocks * BS, max_tokens=11)


def sim(
    replicas: list[ReplicaModel], policy: str = "rr", admission: AdmissionModel | None = None
) -> PoolSimulator:
    def factory() -> RoundRobinPolicy | WeightedScorerPolicy:
        if policy == "rr":
            return RoundRobinPolicy()
        return WeightedScorerPolicy(
            [WeightedScorer(PrefixAffinityScorer(), 3), WeightedScorer(QueueDepthScorer(), 1)],
            random.Random(0),
        )

    return PoolSimulator(replicas=replicas, policy_factory=factory, block_size=BS,
                         index_capacity_blocks=1000, admission=admission)  # fmt: skip


def by_conv(results: list[SimResult]) -> dict[str, SimResult]:
    return {r.conversation: r for r in results}


def test_cold_request_pays_full_prefill_and_decode() -> None:
    (result,) = sim([replica()]).run([req("a", 0.0, prefix=1)])
    assert result.ttft_s == pytest.approx(160 / 100)
    assert result.e2e_s == pytest.approx(1.6 + 10 * 0.01)
    assert result.cached_tokens == 0


def test_shared_prefix_is_reused_from_the_slot() -> None:
    results = by_conv(sim([replica()]).run([req("a", 0.0, 1), req("b", 5.0, 1)]))
    assert results["b"].cached_tokens == 160
    assert results["b"].ttft_s == pytest.approx(0.0)


def test_requests_wait_for_a_free_slot_and_serialise_prefill() -> None:
    results = by_conv(sim([replica(slots=1)]).run([req("a", 0.0, 1), req("b", 0.0, 2)]))
    # b waits for a to finish (1.6 s prefill + 0.1 s decode) then prefills itself
    assert results["b"].ttft_s == pytest.approx(1.7 + 1.6)


def test_host_cache_keeps_prompts_evicted_from_slots() -> None:
    reqs = [req("a", 0.0, 1), req("b", 5.0, 2), req("c", 10.0, 1)]
    results = by_conv(sim([replica(slots=1)]).run(reqs))
    assert results["c"].cached_tokens == 160
    tiny = by_conv(sim([replica(slots=1, host=10)]).run(reqs))
    assert tiny["c"].cached_tokens == 0


def test_multi_turn_waits_for_previous_turn_plus_think_time() -> None:
    turns = [req("a", 0.0, 1, turn=0), req("a", 0.0, 1, n_blocks=12, turn=1, think=2.0)]
    results = sim([replica()]).run(turns)
    assert [r.turn for r in results] == [0, 1]
    assert results[1].cached_tokens == 160  # the first turn's prefix


def test_prefix_aware_routing_beats_round_robin_on_shared_prefixes() -> None:
    pool = [replica("r0"), replica("r1"), replica("r2")]
    # 4 prompts over 3 replicas, so round-robin is not accidentally aligned with the prompts
    reqs = [req(f"c{i}", i * 2.0, prefix=i % 4) for i in range(40)]
    rr = sim(pool, "rr").run(reqs)
    ws = sim(pool, "ws").run(reqs)
    assert sum(r.cached_tokens for r in ws) > sum(r.cached_tokens for r in rr)
    assert p95_ttft(ws) < p95_ttft(rr)


def test_admission_sheds_when_the_queue_is_full() -> None:
    reqs = [req(f"c{i}", 0.0, prefix=i) for i in range(5)]
    results = sim(
        [replica(slots=1)],
        admission=AdmissionModel(max_queue=1, max_wait_s=100, oversubscription=1.0),
    ).run(reqs)
    assert sum(r.shed for r in results) == 3
    assert shed_rate(results) == pytest.approx(0.6)


def test_admission_deadline_sheds_waiting_requests() -> None:
    reqs = [req("a", 0.0, 1), req("b", 0.0, 2)]
    results = by_conv(
        sim(
            [replica(slots=1)],
            admission=AdmissionModel(max_queue=5, max_wait_s=0.5, oversubscription=1.0),
        ).run(reqs)
    )
    assert results["b"].shed


def test_simulation_is_deterministic_and_helpers_handle_empty_input() -> None:
    reqs = [req(f"c{i}", i * 0.3, prefix=i % 4) for i in range(40)]
    pool = [replica("r0", 2), replica("r1", 2)]
    assert sim(pool, "ws").run(reqs) == sim(pool, "ws").run(reqs)
    assert math.isnan(p95_ttft([]))
    assert shed_rate([]) == 0.0


def test_results_record_when_each_request_arrived() -> None:
    turns = [req("a", 1.0, 1, turn=0), req("a", 1.0, 1, n_blocks=12, turn=1, think=2.0)]
    served = sim([replica()]).run(turns)
    # turn 1 arrives after turn 0 ends (1.0 + 1.6 prefill + 0.1 decode) plus 2.0 s think time
    assert [r.arrived_s for r in served] == pytest.approx([1.0, 1.0 + 1.7 + 2.0])
    shed = sim(
        [replica(slots=1)],
        admission=AdmissionModel(max_queue=1, max_wait_s=100, oversubscription=1.0),
    ).run([req(f"c{i}", 0.5, prefix=i) for i in range(3)])
    assert {r.arrived_s for r in shed if r.shed} == {0.5}


def vllm_replica(rid: str = "r0", cache_blocks: int = 100, device: str = "") -> ReplicaModel:
    return replace(replica(rid, slots=4), cache="blocks", host_cache_tokens=cache_blocks * BS,
                   device=device)  # fmt: skip


def test_block_cache_reuses_shared_prefixes_across_running_requests() -> None:
    results = by_conv(sim([vllm_replica()]).run([req("a", 0.0, 1), req("b", 0.0, 1)]))
    # b starts while a is still running; in vLLM a's blocks are already cached and shareable
    assert results["b"].cached_tokens == 160


def test_block_cache_evicts_prefix_tails_before_roots() -> None:
    reqs = [req("a", 0.0, 1), req("b", 5.0, 2), req("c", 10.0, 1)]
    results = by_conv(sim([vllm_replica(cache_blocks=15)]).run(reqs))
    # 20 blocks into 15: the 5 evicted are the tail of a's prefix, so c still reuses its root half
    assert results["c"].cached_tokens == 5 * BS


def test_replicas_on_one_device_share_its_prefill() -> None:
    reqs = [req("a", 0.0, 1), req("b", 0.0, 2)]
    apart = by_conv(
        sim([vllm_replica("r0", device="g0"), vllm_replica("r1", device="g1")]).run(reqs)
    )
    shared = by_conv(
        sim([vllm_replica("r0", device="g0"), vllm_replica("r1", device="g0")]).run(reqs)
    )
    assert [apart["a"].ttft_s, apart["b"].ttft_s] == pytest.approx([1.6, 1.6])
    assert sorted([shared["a"].ttft_s or 0, shared["b"].ttft_s or 0]) == pytest.approx([1.6, 3.2])


def test_fixed_overhead_is_added_to_every_first_token() -> None:
    (result,) = sim([replace(replica(), ttft_overhead_s=0.1)]).run([req("a", 0.0, 1)])
    assert result.ttft_s == pytest.approx(1.6 + 0.1)
