"""Scorers and the weighted-scorer policy.

Each scorer rates one replica in [0, 1] for one request; higher is better. The policy takes a
normalised weighted sum and picks the best replica. Adding a scorer means writing a new class
and naming it in config: no existing scorer or policy changes (open/closed).
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from cachet.domain.replica import ReplicaView
from cachet.domain.routing import RouteContext, require_candidates


class Scorer(Protocol):
    """Rates how good ``replica`` is for the request in ``ctx``, in [0, 1]."""

    name: str

    def score(self, replica: ReplicaView, ctx: RouteContext) -> float:
        """Score in [0, 1]; higher is better."""
        ...


class PrefixAffinityScorer:
    """Fraction of the request's prefix blocks the replica is believed to hold."""

    name = "prefix"

    def score(self, replica: ReplicaView, ctx: RouteContext) -> float:
        """Matched blocks / request blocks (0 for a request with no full block)."""
        if not ctx.blocks:
            return 0.0
        return min(1.0, ctx.matches.get(replica.id, 0) / len(ctx.blocks))


class QueueDepthScorer:
    """Prefers replicas with less work per unit of capacity: 1 / (1 + load / capacity).

    Capacity is slots × relative speed, so a fast replica can hold a longer queue before it
    scores as badly as a slow one. This is what keeps affinity from drowning the fast replica
    or starving the slow ones.
    """

    name = "queue"

    def score(self, replica: ReplicaView, ctx: RouteContext) -> float:  # noqa: ARG002
        """Hyperbolic in load: 1 when idle, 0.5 at one request per unit of capacity."""
        return 1.0 / (1.0 + replica.load / replica.capacity)


class KvUsageScorer:
    """Prefers replicas with free KV cache: 1 - usage.

    When the replica does not export KV usage (or the sample is stale) the busy-slot fraction
    from the router's own in-flight count stands in (design.md, section 9).
    """

    name = "kv"

    def score(self, replica: ReplicaView, ctx: RouteContext) -> float:  # noqa: ARG002
        """1 - KV usage, or 1 - busy-slot fraction as the fallback."""
        if replica.metrics is not None and replica.metrics.kv_usage is not None:
            return 1.0 - replica.metrics.kv_usage
        return 1.0 - min(1.0, replica.inflight / replica.slots)


@dataclass(frozen=True, slots=True)
class WeightedScorer:
    """A scorer and its weight in the sum."""

    scorer: Scorer
    weight: float


class WeightedScorerPolicy:
    """Pick the replica with the highest ``Σ w_i s_i / Σ w_i``; ties broken at random."""

    name = "weighted_scorer"

    def __init__(self, scorers: Sequence[WeightedScorer], rng: random.Random) -> None:
        if not scorers or any(s.weight < 0 for s in scorers):
            msg = "need at least one scorer and non-negative weights"
            raise ValueError(msg)
        total = sum(s.weight for s in scorers)
        if total <= 0:
            msg = "weights must not all be zero"
            raise ValueError(msg)
        self._scorers = tuple(scorers)
        self._total = total
        self._rng = rng

    def total_score(self, replica: ReplicaView, ctx: RouteContext) -> float:
        """The normalised weighted sum for one replica."""
        return sum(s.weight * s.scorer.score(replica, ctx) for s in self._scorers) / self._total

    def choose(self, replicas: Sequence[ReplicaView], ctx: RouteContext) -> ReplicaView:
        """Return a best-scoring replica."""
        require_candidates(replicas)
        scored = [(self.total_score(r, ctx), r) for r in sorted(replicas, key=lambda r: r.id)]
        best = max(score for score, _ in scored)
        return self._rng.choice([r for score, r in scored if score >= best - 1e-12])
