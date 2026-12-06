"""Admission control: a bounded, prioritised queue in front of routing.

The pool can only usefully hold so many requests (``dispatch_limit``: total slots × an
oversubscription factor, so replicas never idle between dispatches). Beyond that, requests wait
here, where they can still be shed cheaply, instead of piling up inside replicas. A request is
shed with 429 + Retry-After when the queue is full, when its class is being shed, or when it
would wait longer than ``max_wait_s``. This queue is the router's backpressure: nothing
upstream of it buffers without bound.
"""

import asyncio
import heapq
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum

from cachet.application.ports import Clock, RouterTelemetry
from cachet.domain.errors import AdmissionRejectedError

MIN_RETRY_AFTER_S = 1.0
MAX_RETRY_AFTER_S = 30.0
EWMA_ALPHA = 0.2

# Shed reasons, also used as metric labels.
QUEUE_FULL = "queue full"
SHEDDING_BATCH = "shedding batch traffic"
WAIT_TOO_LONG = "estimated wait exceeds deadline"
DEADLINE = "deadline exceeded in queue"


class Priority(IntEnum):
    """Lower value is served first."""

    INTERACTIVE = 0
    BATCH = 1

    @classmethod
    def parse(cls, value: str | None) -> "Priority":
        """From the ``x-cachet-priority`` header; anything unknown is interactive."""
        return cls.BATCH if (value or "").strip().lower() == "batch" else cls.INTERACTIVE


@dataclass(frozen=True, slots=True)
class AdmissionLimits:
    """Knobs of the queue; the auto-tuner (M5) searches over these."""

    max_queue: int = 64
    max_wait_s: float = 2.0
    oversubscription: float = 1.5
    batch_shed_fraction: float = 0.5


@dataclass(order=True)
class _Waiter:
    priority: int
    seq: int
    future: asyncio.Future[None] = field(compare=False)


class AdmissionController:
    """Grants dispatch tickets; ``release`` must be called once per granted ticket."""

    def __init__(
        self,
        *,
        limits: AdmissionLimits,
        capacity: Callable[[], float],
        clock: Clock,
        telemetry: RouterTelemetry,
    ) -> None:
        self._limits = limits
        self._capacity = capacity
        self._clock = clock
        self._telemetry = telemetry
        self._inflight = 0
        self._queue: list[_Waiter] = []
        self._seq = itertools.count()
        self._interval_s = 0.0  # EWMA of gaps between releases under backlog: drain rate
        self._last_release: float | None = None

    @property
    def inflight(self) -> int:
        """Requests currently admitted and not yet released."""
        return self._inflight

    @property
    def queued(self) -> int:
        """Requests currently waiting."""
        return len(self._queue)

    def dispatch_limit(self) -> int:
        """How many requests the pool may hold right now."""
        return max(1, math.floor(self._capacity() * self._limits.oversubscription))

    def estimated_wait_s(self, position: int) -> float:
        """Expected wait for the request at ``position`` (0 = next), from the drain rate."""
        return (position + 1) * self._interval_s

    def _reject(self, reason: str, priority: Priority, position: int) -> AdmissionRejectedError:
        self._telemetry.request_shed(reason, priority.name.lower())
        wait = self.estimated_wait_s(position)
        retry = min(MAX_RETRY_AFTER_S, max(MIN_RETRY_AFTER_S, math.ceil(wait)))
        return AdmissionRejectedError(reason, retry_after_s=retry)

    async def acquire(self, priority: Priority) -> None:
        """Admit now, wait in line, or raise ``AdmissionRejectedError``."""
        started = self._clock.monotonic()
        if not self._queue and self._inflight < self.dispatch_limit():
            self._inflight += 1
            self._telemetry.queue_waited(priority.name.lower(), 0.0)
            return
        limits = self._limits
        position = sum(1 for w in self._queue if w.priority <= priority)
        if len(self._queue) >= limits.max_queue:
            raise self._reject(QUEUE_FULL, priority, position)
        if (
            priority is Priority.BATCH
            and len(self._queue) >= limits.batch_shed_fraction * limits.max_queue
        ):
            raise self._reject(SHEDDING_BATCH, priority, position)
        if self.estimated_wait_s(position) > limits.max_wait_s:
            raise self._reject(WAIT_TOO_LONG, priority, position)
        waiter = _Waiter(priority, next(self._seq), asyncio.get_running_loop().create_future())
        heapq.heappush(self._queue, waiter)
        try:
            await asyncio.wait_for(asyncio.shield(waiter.future), limits.max_wait_s)
        except TimeoutError:
            if waiter.future.done():  # granted at the deadline: keep the slot
                self._telemetry.queue_waited(
                    priority.name.lower(), self._clock.monotonic() - started
                )
                return
            self._queue.remove(waiter)
            heapq.heapify(self._queue)
            raise self._reject(DEADLINE, priority, position) from None
        except asyncio.CancelledError:
            if waiter.future.done():
                self.release()
            else:
                self._queue.remove(waiter)
                heapq.heapify(self._queue)
            raise
        self._telemetry.queue_waited(priority.name.lower(), self._clock.monotonic() - started)

    def release(self) -> None:
        """A dispatched request finished; hand its slot to the head of the queue."""
        now = self._clock.monotonic()
        backlogged = bool(self._queue)
        if self._last_release is not None and backlogged:
            # only gaps measured under backlog reflect the drain rate; idle gaps would not
            gap = now - self._last_release
            self._interval_s = (1 - EWMA_ALPHA) * self._interval_s + EWMA_ALPHA * gap
        self._last_release = now
        self._inflight = max(0, self._inflight - 1)
        self._pump()

    def _pump(self) -> None:
        while self._queue and self._inflight < self.dispatch_limit():
            waiter = heapq.heappop(self._queue)
            if waiter.future.done():
                continue
            self._inflight += 1
            waiter.future.set_result(None)
