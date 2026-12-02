import math
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cachet.domain.replica import MetricsSample, Replica, ReplicaView
from cachet.domain.routing import ConsistentHashPolicy, RouteContext
from cachet.domain.scoring import (
    KvUsageScorer,
    PrefixAffinityScorer,
    QueueDepthScorer,
    WeightedScorer,
    WeightedScorerPolicy,
)


def view(
    rid: str, inflight: int = 0, slots: int = 4, speed: float = 1.0, kv: float | None = None
) -> ReplicaView:
    metrics = None if kv is None else MetricsSample(inflight, 0, kv, 0.0)
    return ReplicaView(Replica(rid, f"http://{rid}", slots, speed), inflight, metrics)


def policy(prefix: float, queue: float, kv: float, seed: int = 0) -> WeightedScorerPolicy:
    return WeightedScorerPolicy(
        [
            WeightedScorer(PrefixAffinityScorer(), prefix),
            WeightedScorer(QueueDepthScorer(), queue),
            WeightedScorer(KvUsageScorer(), kv),
        ],
        random.Random(seed),
    )


@given(
    st.integers(0, 100),
    st.integers(1, 16),
    st.floats(0.1, 10),
    st.integers(0, 64),
    st.integers(0, 64),
)
def test_scores_are_in_unit_interval(
    inflight: int, slots: int, speed: float, matched: int, n: int
) -> None:
    r = view("r", inflight, slots, speed)
    ctx = RouteContext(tuple(range(n)), {"r": min(matched, n)})
    for scorer in (PrefixAffinityScorer(), QueueDepthScorer(), KvUsageScorer()):
        assert 0.0 <= scorer.score(r, ctx) <= 1.0


def test_kv_scorer_uses_exported_usage_and_falls_back_to_busy_slots() -> None:
    assert KvUsageScorer().score(view("r", kv=0.25), RouteContext()) == 0.75
    assert KvUsageScorer().score(view("r", inflight=2, slots=4), RouteContext()) == 0.5


def test_queue_scorer_is_capacity_aware() -> None:
    fast = view("fast", inflight=4, slots=4, speed=2.0)
    slow = view("slow", inflight=2, slots=4, speed=0.5)
    assert QueueDepthScorer().score(fast, RouteContext()) > QueueDepthScorer().score(
        slow, RouteContext()
    )


def test_weighted_policy_follows_the_prefix_when_load_is_equal() -> None:
    ctx = RouteContext((1, 2, 3, 4), {"b": 4})
    assert policy(3, 3, 2).choose([view("a"), view("b"), view("c")], ctx).id == "b"


def switch_load(prefix: float, queue: float, kv: float) -> int:
    """Smallest in-flight count on the cache-holding replica at which the policy leaves it."""
    ctx = RouteContext(tuple(range(8)), {"hot": 8})
    for load in range(200):
        choice = policy(prefix, queue, kv).choose([view("hot", load), view("cold", 0)], ctx)
        if choice.id == "cold":
            return load
    return math.inf  # type: ignore[return-value]


def test_more_queue_weight_releases_a_hot_replica_earlier() -> None:
    # the "affinity hotspot": with prefix weight high, the cached replica keeps winning;
    # raising the queue weight (3:3:2 → 3:5:2, as in the GKE post) spills traffic sooner
    affinity_heavy = switch_load(3, 3, 2)
    queue_heavy = switch_load(3, 5, 2)
    pure_affinity = switch_load(1, 0, 0)
    assert pure_affinity == math.inf
    assert queue_heavy < affinity_heavy < math.inf


def test_weighted_policy_validates_weights() -> None:
    with pytest.raises(ValueError, match="at least one"):
        WeightedScorerPolicy([], random.Random(0))
    with pytest.raises(ValueError, match="zero"):
        policy(0, 0, 0)


def blocks(seed: int, n: int = 8) -> tuple[int, ...]:
    rng = random.Random(seed)
    return tuple(rng.getrandbits(64) for _ in range(n))


def test_consistent_hash_is_sticky_for_a_prefix_under_its_bound() -> None:
    pool = [view("a"), view("b"), view("c")]
    chash = ConsistentHashPolicy(random.Random(0))
    picks = {chash.choose(pool, RouteContext(blocks(1))).id for _ in range(10)}
    assert len(picks) == 1


def test_consistent_hash_key_uses_the_first_blocks_only() -> None:
    chash = ConsistentHashPolicy(random.Random(0), key_blocks=2)
    a, b = blocks(1), blocks(1)[:2] + blocks(2)[2:]
    assert chash.key(RouteContext(a)) == chash.key(RouteContext(b))


@given(st.integers(0, 2**32), st.lists(st.integers(1, 8), min_size=2, max_size=5))
def test_consistent_hash_never_exceeds_the_load_bound(seed: int, slots: list[int]) -> None:
    rng = random.Random(seed)
    chash = ConsistentHashPolicy(random.Random(seed), load_factor=1.25)
    inflight = dict.fromkeys(range(len(slots)), 0)
    for _ in range(60):
        pool = [view(f"r{i}", inflight[i], s) for i, s in enumerate(slots)]
        choice = chash.choose(pool, RouteContext(blocks(rng.randrange(3))))  # 3 hot prefixes
        bound = chash.bound(choice, pool)
        assert choice.inflight < bound or all(v.inflight >= chash.bound(v, pool) for v in pool)
        inflight[int(choice.id[1:])] += 1


def test_consistent_hash_moves_few_keys_when_a_replica_leaves() -> None:
    chash = ConsistentHashPolicy(random.Random(0), load_factor=100)  # bound irrelevant here
    four = [view(r) for r in "abcd"]
    keys = [RouteContext(blocks(i)) for i in range(400)]
    before = [chash.choose(four, k).id for k in keys]
    after = [chash.choose(four[:3], k).id for k in keys]
    moved = sum(1 for x, y in zip(before, after, strict=True) if x != y)
    assert moved == before.count("d")  # only keys owned by the departed replica move


def test_consistent_hash_validates_and_handles_requests_without_blocks() -> None:
    with pytest.raises(ValueError, match="vnodes"):
        ConsistentHashPolicy(random.Random(0), vnodes=0)
    chash = ConsistentHashPolicy(random.Random(0))
    assert chash.choose([view("a")], RouteContext()).id == "a"
