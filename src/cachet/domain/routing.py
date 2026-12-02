"""Routing policies: strategies that pick one replica per request.

Every policy is pure and synchronous. Randomness comes from an injected ``random.Random`` so
experiments are reproducible from a seed.
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from cachet.domain.errors import NoReplicaAvailableError
from cachet.domain.replica import ReplicaView


@dataclass(frozen=True, slots=True)
class RouteContext:
    """What a policy may know about the request being routed.

    ``blocks`` are the request's prefix block hashes (possibly empty if prefix indexing is off);
    ``matches`` maps replica id to how many leading blocks that replica is believed to hold.
    """

    blocks: tuple[int, ...] = ()
    matches: Mapping[str, int] = field(default_factory=dict)


class RoutingPolicy(Protocol):
    """Chooses a replica. Raises ``NoReplicaAvailableError`` if ``replicas`` is empty."""

    name: str

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:
        """Pick one of ``replicas`` for the request described by ``ctx``."""
        ...


def require_candidates(replicas: Sequence[ReplicaView]) -> None:
    """Shared guard so every policy fails the same way on an empty pool."""
    if not replicas:
        msg = "no routable replica"
        raise NoReplicaAvailableError(msg)


def _by_id(replicas: Sequence[ReplicaView]) -> list[ReplicaView]:
    # a stable order makes decisions independent of how the caller built the list
    return sorted(replicas, key=lambda r: r.id)


class RoundRobinPolicy:
    """The baseline: cycle through replicas in id order, ignoring load and cache state."""

    name = "round_robin"

    def __init__(self) -> None:
        self._next = 0

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:  # noqa: ARG002
        """Return the next replica in id order."""
        require_candidates(replicas)
        ordered = _by_id(replicas)
        choice = ordered[self._next % len(ordered)]
        self._next += 1
        return choice


class RandomPolicy:
    """Uniform random choice; a second, stateless baseline."""

    name = "random"

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:  # noqa: ARG002
        """Return a uniformly random replica."""
        require_candidates(replicas)
        return self._rng.choice(_by_id(replicas))


class LeastRequestsPolicy:
    """Pick the replica with the lowest load per slot; ties broken at random.

    Normalising by slots is what stops a fast many-slot replica from being treated as busy
    just because it holds more requests.
    """

    name = "least_requests"

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:  # noqa: ARG002
        """Return a least-loaded replica."""
        require_candidates(replicas)
        best = min(r.load_per_slot for r in replicas)
        return self._rng.choice([r for r in _by_id(replicas) if r.load_per_slot == best])
