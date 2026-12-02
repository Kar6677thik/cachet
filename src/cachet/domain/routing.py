"""Routing policies: strategies that pick one replica per request.

Every policy is pure and synchronous. Randomness comes from an injected ``random.Random`` so
experiments are reproducible from a seed.
"""

import bisect
import hashlib
import math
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
    """Pick the replica with the lowest load per unit of capacity; ties broken at random.

    Normalising by capacity is what stops a fast replica from being treated as busy just
    because it holds more requests.
    """

    name = "least_requests"

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:  # noqa: ARG002
        """Return a least-loaded replica."""
        require_candidates(replicas)
        best = min(r.load_ratio for r in replicas)
        return self._rng.choice([r for r in _by_id(replicas) if r.load_ratio == best])


def _ring_point(label: str) -> int:
    return int.from_bytes(hashlib.blake2b(label.encode(), digest_size=8).digest(), "little")


class ConsistentHashPolicy:
    """Consistent hashing on the prompt prefix, with bounded loads.

    Requests whose first ``key_blocks`` prefix blocks agree hash to the same ring point, so
    they land on the same replica and reuse its cache. To stop a popular prefix from
    overloading that replica, a replica only accepts a request while its in-flight count is
    below ``ceil(c × (L + 1) × capacity_r / Σ capacity)`` (L = total in flight); otherwise the
    request walks clockwise to the next replica (Mirrokni, Thorup and Zadimoghaddam, 2018).
    """

    name = "consistent_hash"

    def __init__(
        self,
        rng: random.Random,
        *,
        vnodes: int = 100,
        load_factor: float = 1.25,
        key_blocks: int = 4,
    ) -> None:
        if vnodes < 1 or load_factor < 1 or key_blocks < 1:
            msg = "vnodes >= 1, load_factor >= 1 and key_blocks >= 1 required"
            raise ValueError(msg)
        self._rng = rng
        self._vnodes = vnodes
        self._load_factor = load_factor
        self._key_blocks = key_blocks
        self._ring_ids: frozenset[str] = frozenset()
        self._points: list[int] = []
        self._owners: list[str] = []

    def _ring(self, ids: frozenset[str]) -> None:
        if ids == self._ring_ids:
            return
        entries = sorted(
            (_ring_point(f"{rid}#{v}"), rid) for rid in ids for v in range(self._vnodes)
        )
        self._points = [p for p, _ in entries]
        self._owners = [rid for _, rid in entries]
        self._ring_ids = ids

    def key(self, ctx: RouteContext) -> int:
        """Ring key of the request: its prefix hash, or random if it has no full block."""
        if not ctx.blocks:
            return self._rng.getrandbits(64)
        return ctx.blocks[min(len(ctx.blocks), self._key_blocks) - 1]

    def bound(self, replica: ReplicaView, replicas: Sequence[ReplicaView]) -> int:
        """Maximum in-flight requests the replica may hold before overflowing."""
        total_load = sum(r.inflight for r in replicas)
        total_capacity = sum(r.capacity for r in replicas)
        share = replica.capacity / total_capacity
        return max(1, math.ceil(self._load_factor * (total_load + 1) * share))

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:
        """Walk the ring from the request's key to the first replica under its bound."""
        require_candidates(replicas)
        by_id = {r.id: r for r in replicas}
        self._ring(frozenset(by_id))
        start = bisect.bisect_right(self._points, self.key(ctx)) % len(self._points)
        seen: set[str] = set()
        for step in range(len(self._points)):
            rid = self._owners[(start + step) % len(self._points)]
            if rid in seen:
                continue
            seen.add(rid)
            view = by_id[rid]
            if view.inflight < self.bound(view, replicas):
                return view
            if len(seen) == len(by_id):
                break
        # every replica is at its bound (possible only transiently): least loaded wins
        return min(_by_id(replicas), key=lambda r: r.inflight / r.capacity)
