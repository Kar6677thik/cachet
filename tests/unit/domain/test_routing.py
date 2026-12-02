import random
from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cachet.domain.errors import NoReplicaAvailableError
from cachet.domain.replica import Replica, ReplicaView
from cachet.domain.routing import (
    LeastRequestsPolicy,
    RandomPolicy,
    RoundRobinPolicy,
    RouteContext,
    RoutingPolicy,
)

CTX = RouteContext()


def views(*loads: tuple[int, int]) -> list[ReplicaView]:
    """One view per (inflight, slots) pair, ids r0..rN."""
    return [
        ReplicaView(Replica(f"r{i}", f"http://r{i}", slots), inflight)
        for i, (inflight, slots) in enumerate(loads)
    ]


@pytest.mark.parametrize(
    "policy",
    [RoundRobinPolicy(), RandomPolicy(random.Random(0)), LeastRequestsPolicy(random.Random(0))],
)
def test_every_policy_rejects_an_empty_pool(policy: RoutingPolicy) -> None:
    with pytest.raises(NoReplicaAvailableError):
        policy.choose([], CTX)


def test_round_robin_cycles_in_id_order_regardless_of_input_order() -> None:
    pool = views((0, 1), (0, 1), (0, 1))
    policy = RoundRobinPolicy()
    picks = [policy.choose(list(reversed(pool)), CTX).id for _ in range(6)]
    assert picks == ["r0", "r1", "r2", "r0", "r1", "r2"]


def test_random_is_reproducible_from_the_seed_and_covers_the_pool() -> None:
    pool = views((0, 1), (0, 1), (0, 1))
    a = [RandomPolicy(random.Random(7)).choose(pool, CTX).id for _ in range(1)]
    b = [RandomPolicy(random.Random(7)).choose(pool, CTX).id for _ in range(1)]
    assert a == b
    policy = RandomPolicy(random.Random(1))
    counts = Counter(policy.choose(pool, CTX).id for _ in range(3000))
    assert set(counts) == {"r0", "r1", "r2"}
    assert min(counts.values()) > 800


def test_least_requests_compares_load_per_slot_not_raw_load() -> None:
    # r0: 3 requests on 4 slots (0.75) beats r1: 1 request on 1 slot (1.0)
    pool = views((3, 4), (1, 1))
    assert LeastRequestsPolicy(random.Random(0)).choose(pool, CTX).id == "r0"


@given(
    st.lists(st.tuples(st.integers(0, 50), st.integers(1, 8)), min_size=1, max_size=8),
    st.integers(0, 2**32),
)
def test_least_requests_always_picks_a_minimum(loads: list[tuple[int, int]], seed: int) -> None:
    pool = views(*loads)
    choice = LeastRequestsPolicy(random.Random(seed)).choose(pool, CTX)
    assert choice.load_per_slot == min(v.load_per_slot for v in pool)
