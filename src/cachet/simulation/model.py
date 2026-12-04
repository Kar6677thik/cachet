"""Discrete-event model of inference replicas (llama-server or vLLM) behind the Cachet router.

Replica model (calibrated per replica from measured runs):

* ``slots`` sequences run concurrently; more requests wait in the replica's own queue.
* Prefix cache, two engines:

  * ``cache="slots"`` (llama-server): each slot keeps the last prompt it processed, and a
    host-RAM prompt cache keeps evicted prompts, LRU, up to ``host_cache_tokens``.
  * ``cache="blocks"`` (vLLM): one LRU of hash-chained blocks, ``host_cache_tokens`` in total,
    shared by every sequence including running ones.

  Either way a new request reuses its longest cached prefix, at block granularity (the router's
  block size).
* Prefill is compute-bound and serialised per device at ``prefill_tps`` tokens/s. Replicas with
  the same ``device`` (two engines on one GPU) share one prefill pipeline. Decode produces one
  token per ``tpot_s`` per sequence. ``ttft_overhead_s`` is a fixed per-request latency before
  the first token (scheduling, first decode step, HTTP).

This is coarse on purpose: the simulator's job is to rank configurations, and its error
against real runs is measured (``analysis/sim_vs_real.py``), not assumed.

Router model: the policy sees each replica's router-side in-flight count (no scraped metrics,
which the real pool does not export beyond queue depth), and the prefix index is updated when
a request's prefill finishes, exactly as the real router does on first byte. Admission control
(optional) is the same bounded queue as ``AdmissionController``, made synchronous.
"""

import heapq
import itertools
import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

from cachet.domain.prefix import PrefixIndex
from cachet.domain.replica import Replica, ReplicaView
from cachet.domain.routing import RouteContext, RoutingPolicy


@dataclass(frozen=True, slots=True)
class ReplicaModel:
    """Calibrated service model of one replica."""

    id: str
    slots: int
    prefill_tps: float
    tpot_s: float
    host_cache_tokens: int
    speed: float = 1.0
    cache: Literal["slots", "blocks"] = "slots"
    device: str = ""  # replicas naming the same device share its prefill; "" = own device
    ttft_overhead_s: float = 0.0


@dataclass(frozen=True, slots=True)
class SimRequest:
    """One turn of a conversation, already tokenized into prefix blocks."""

    conversation: str
    turn: int
    start_s: float
    think_s: float
    blocks: tuple[int, ...]
    prompt_tokens: int
    max_tokens: int


@dataclass(frozen=True, slots=True)
class AdmissionModel:
    """Same knobs as ``AdmissionLimits``."""

    max_queue: int = 64
    max_wait_s: float = 2.0
    oversubscription: float = 1.5


@dataclass(slots=True)
class SimResult:
    """Per-request outcome."""

    conversation: str
    turn: int
    replica: str | None
    ttft_s: float | None
    e2e_s: float | None
    cached_tokens: int
    prompt_tokens: int
    shed: bool = False
    arrived_s: float = 0.0  # when the request was sent, for warm-up cuts


class _Event(IntEnum):
    ARRIVE = 0
    PREFILL_DONE = 1
    DONE = 2
    QUEUE_TIMEOUT = 3


@dataclass(slots=True)
class _Job:
    req: SimRequest
    arrived: float
    replica: str = ""
    cached_tokens: int = 0
    ttft: float | None = None
    admitted: bool = False
    slot: int = -1


@dataclass(slots=True)
class _ReplicaState:
    model: ReplicaModel
    slot_prompts: list[tuple[int, ...]]
    free_slots: list[int]
    host: OrderedDict[tuple[int, ...], int] = field(default_factory=OrderedDict)
    host_tokens: int = 0
    blocks: OrderedDict[int, None] = field(default_factory=OrderedDict)
    waiting: list[_Job] = field(default_factory=list)
    inflight: int = 0


def _common_blocks(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


class PoolSimulator:
    """Replays requests through a policy and a modelled pool; deterministic for fixed inputs."""

    def __init__(
        self,
        *,
        replicas: Sequence[ReplicaModel],
        policy_factory: Callable[[], RoutingPolicy],
        block_size: int,
        index_capacity_blocks: int,
        admission: AdmissionModel | None = None,
    ) -> None:
        self._models = list(replicas)
        self._policy_factory = policy_factory
        self._block_size = block_size
        self._index_capacity = index_capacity_blocks
        self._admission = admission

    def run(self, requests: Sequence[SimRequest]) -> list[SimResult]:  # noqa: C901, PLR0915
        """Simulate; returns one result per request that was sent.

        Later turns of a shed conversation are never sent, as with the real load generator.
        """
        policy = self._policy_factory()
        index = PrefixIndex()
        index.set_replicas({m.id: self._index_capacity for m in self._models})
        replicas = {
            m.id: _ReplicaState(m, [() for _ in range(m.slots)], list(range(m.slots)))
            for m in self._models
        }
        replica_objs = {
            m.id: Replica(m.id, f"sim://{m.id}", m.slots, m.speed) for m in self._models
        }
        seq = itertools.count()
        events: list[tuple[float, int, int, _Event, _Job]] = []

        def push(t: float, kind: _Event, job: _Job) -> None:
            heapq.heappush(events, (t, kind.value, next(seq), kind, job))

        by_conv: dict[str, list[SimRequest]] = {}
        for r in sorted(requests, key=lambda r: (r.conversation, r.turn)):
            by_conv.setdefault(r.conversation, []).append(r)
        for turns in by_conv.values():
            first = turns[0]
            push(first.start_s, _Event.ARRIVE, _Job(first, first.start_s))

        results: list[SimResult] = []
        queue: list[_Job] = []  # admission queue, FIFO
        dispatch_limit = 0
        if self._admission is not None:
            capacity = sum(m.slots for m in self._models)
            dispatch_limit = max(1, math.floor(capacity * self._admission.oversubscription))
        inflight_total = 0
        prefill_free_at: dict[str, float] = {}  # per device

        def views() -> list[ReplicaView]:
            return [
                ReplicaView(replica_objs[rid], st.inflight) for rid, st in sorted(replicas.items())
            ]

        def start_service(st: _ReplicaState, job: _Job, now: float) -> None:
            if st.model.cache == "blocks":
                slot = st.free_slots.pop(0)
                cached_blocks = self._block_cache(st, job.req.blocks)
            else:
                slot = max(
                    st.free_slots,
                    key=lambda s: _common_blocks(st.slot_prompts[s], job.req.blocks),
                )
                st.free_slots.remove(slot)
                from_slot = _common_blocks(st.slot_prompts[slot], job.req.blocks)
                from_host = max((_common_blocks(p, job.req.blocks) for p in st.host), default=0)
                if st.slot_prompts[slot]:  # the slot's previous prompt moves to the host cache
                    self._host_put(st, st.slot_prompts[slot])
                cached_blocks = max(from_slot, from_host)
                st.slot_prompts[slot] = job.req.blocks
            job.cached_tokens = min(job.req.prompt_tokens, cached_blocks * self._block_size)
            uncached = job.req.prompt_tokens - job.cached_tokens
            device = st.model.device or st.model.id
            begin = max(now, prefill_free_at.get(device, 0.0))
            prefill_free_at[device] = begin + uncached / st.model.prefill_tps
            push(prefill_free_at[device] + st.model.ttft_overhead_s, _Event.PREFILL_DONE, job)
            job.replica = st.model.id
            job.slot = slot

        def dispatch(job: _Job, now: float) -> None:
            nonlocal inflight_total
            ctx = RouteContext(job.req.blocks, index.match(job.req.blocks))
            choice = policy.choose(views(), ctx)
            st = replicas[choice.id]
            st.inflight += 1
            inflight_total += 1
            job.admitted = True
            if st.free_slots:
                start_service(st, job, now)
            else:
                st.waiting.append(job)
                job.replica = st.model.id

        def next_turn(job: _Job, now: float) -> None:
            turns = by_conv[job.req.conversation]
            if job.req.turn + 1 < len(turns):
                nxt = turns[job.req.turn + 1]
                push(now + nxt.think_s, _Event.ARRIVE, _Job(nxt, now + nxt.think_s))

        def finish_slot(st: _ReplicaState, job: _Job, now: float) -> None:
            nonlocal inflight_total
            st.free_slots.append(job.slot)
            st.inflight -= 1
            inflight_total -= 1
            if st.waiting:
                start_service(st, st.waiting.pop(0), now)
            while queue and inflight_total < dispatch_limit:
                dispatch(queue.pop(0), now)

        while events:
            now, _, _, kind, job = heapq.heappop(events)
            if kind is _Event.ARRIVE:
                if self._admission is None or (not queue and inflight_total < dispatch_limit):
                    dispatch(job, now)
                elif len(queue) >= self._admission.max_queue:
                    results.append(self._shed(job))
                else:
                    queue.append(job)
                    push(now + self._admission.max_wait_s, _Event.QUEUE_TIMEOUT, job)
            elif kind is _Event.QUEUE_TIMEOUT:
                if not job.admitted and any(j is job for j in queue):
                    queue[:] = [j for j in queue if j is not job]
                    results.append(self._shed(job))
            elif kind is _Event.PREFILL_DONE:
                job.ttft = now - job.arrived
                index.record(job.replica, job.req.blocks)
                st = replicas[job.replica]
                push(now + max(0, job.req.max_tokens - 1) * st.model.tpot_s, _Event.DONE, job)
            else:  # DONE
                st = replicas[job.replica]
                results.append(
                    SimResult(
                        job.req.conversation,
                        job.req.turn,
                        job.replica,
                        job.ttft,
                        now - job.arrived,
                        job.cached_tokens,
                        job.req.prompt_tokens,
                        arrived_s=job.arrived,
                    )
                )
                finish_slot(st, job, now)
                next_turn(job, now)
        return results

    def _block_cache(self, st: _ReplicaState, blocks: tuple[int, ...]) -> int:
        """Leading blocks already cached; then cache all of them, LRU, within capacity.

        Blocks are inserted tail first so a prefix's root is the most recently used: eviction
        trims prefixes from their ends instead of orphaning them, as vLLM's free-block queue does.
        """
        hits = 0
        for h in blocks:
            if h not in st.blocks:
                break
            hits += 1
        for h in reversed(blocks):
            st.blocks[h] = None
            st.blocks.move_to_end(h)
        capacity = st.model.host_cache_tokens // self._block_size
        while len(st.blocks) > capacity:
            st.blocks.popitem(last=False)
        return hits

    def _host_put(self, st: _ReplicaState, prompt: tuple[int, ...]) -> None:
        tokens = len(prompt) * self._block_size
        if prompt in st.host:
            st.host.move_to_end(prompt)
            return
        st.host[prompt] = tokens
        st.host_tokens += tokens
        while st.host_tokens > st.model.host_cache_tokens and st.host:
            _, evicted = st.host.popitem(last=False)
            st.host_tokens -= evicted

    @staticmethod
    def _shed(job: _Job) -> SimResult:
        return SimResult(job.req.conversation, job.req.turn, None, None, None, 0,
                         job.req.prompt_tokens, shed=True, arrived_s=job.arrived)  # fmt: skip


def p95_ttft(results: Sequence[SimResult]) -> float:
    """95th-percentile TTFT of served requests (nearest-rank), NaN if none were served."""
    served = sorted(r.ttft_s for r in results if r.ttft_s is not None)
    if not served:
        return math.nan
    return served[min(len(served) - 1, math.ceil(0.95 * len(served)) - 1)]


def shed_rate(results: Sequence[SimResult]) -> float:
    """Fraction of sent requests that were shed."""
    return sum(1 for r in results if r.shed) / len(results) if results else 0.0
