import asyncio

import pytest

from cachet.application.admission import AdmissionController, AdmissionLimits, Priority
from cachet.domain.errors import AdmissionRejectedError
from tests.fakes import FakeClock, RecordingTelemetry


def controller(
    capacity: float = 2, **limits: float
) -> tuple[AdmissionController, RecordingTelemetry, FakeClock]:
    telemetry, clock = RecordingTelemetry(), FakeClock()
    ctl = AdmissionController(
        limits=AdmissionLimits(**{"oversubscription": 1.0, "max_wait_s": 0.2} | limits),  # type: ignore[arg-type]
        capacity=lambda: capacity,
        clock=clock,
        telemetry=telemetry,
    )
    return ctl, telemetry, clock


def test_priority_parsing() -> None:
    assert Priority.parse("batch") is Priority.BATCH
    assert Priority.parse(" BATCH ") is Priority.BATCH
    assert Priority.parse(None) is Priority.INTERACTIVE
    assert Priority.parse("vip") is Priority.INTERACTIVE


async def test_admits_immediately_under_the_dispatch_limit() -> None:
    ctl, telemetry, _ = controller(capacity=2)
    await ctl.acquire(Priority.INTERACTIVE)
    await ctl.acquire(Priority.INTERACTIVE)
    assert ctl.inflight == 2
    assert telemetry.waits == [("interactive", 0.0), ("interactive", 0.0)]


async def test_queued_requests_are_admitted_on_release_interactive_first() -> None:
    ctl, _, _ = controller(capacity=1)
    await ctl.acquire(Priority.INTERACTIVE)
    order: list[str] = []

    async def wait(name: str, priority: Priority) -> None:
        await ctl.acquire(priority)
        order.append(name)

    batch = asyncio.create_task(wait("batch", Priority.BATCH))
    await asyncio.sleep(0)
    inter = asyncio.create_task(wait("interactive", Priority.INTERACTIVE))
    await asyncio.sleep(0)
    assert ctl.queued == 2
    ctl.release()
    await asyncio.sleep(0)
    ctl.release()
    await asyncio.gather(batch, inter)
    assert order == ["interactive", "batch"]


async def test_full_queue_sheds_with_a_retry_hint() -> None:
    ctl, telemetry, _ = controller(capacity=1, max_queue=1)
    await ctl.acquire(Priority.INTERACTIVE)
    waiting = asyncio.create_task(ctl.acquire(Priority.INTERACTIVE))
    await asyncio.sleep(0)
    with pytest.raises(AdmissionRejectedError) as info:
        await ctl.acquire(Priority.INTERACTIVE)
    assert info.value.reason == "queue full"
    assert 1 <= info.value.retry_after_s <= 30
    assert telemetry.shed == [("queue full", "interactive")]
    ctl.release()
    await waiting


async def test_batch_is_shed_first() -> None:
    ctl, _, _ = controller(capacity=1, max_queue=2, batch_shed_fraction=0.5)
    await ctl.acquire(Priority.INTERACTIVE)
    first = asyncio.create_task(ctl.acquire(Priority.INTERACTIVE))
    await asyncio.sleep(0)
    with pytest.raises(AdmissionRejectedError, match="batch"):
        await ctl.acquire(Priority.BATCH)
    second = asyncio.create_task(ctl.acquire(Priority.INTERACTIVE))  # interactive still fits
    await asyncio.sleep(0)
    assert ctl.queued == 2
    ctl.release()
    ctl.release()
    await asyncio.gather(first, second)


async def test_deadline_in_queue_sheds_and_frees_the_place() -> None:
    ctl, _, _ = controller(capacity=1, max_wait_s=0.02)
    await ctl.acquire(Priority.INTERACTIVE)
    with pytest.raises(AdmissionRejectedError, match="deadline"):
        await ctl.acquire(Priority.INTERACTIVE)
    assert ctl.queued == 0


async def test_learned_drain_rate_sheds_early() -> None:
    ctl, _, clock = controller(capacity=1, max_wait_s=1.5, max_queue=100)
    await ctl.acquire(Priority.INTERACTIVE)
    waiters = [asyncio.create_task(ctl.acquire(Priority.INTERACTIVE)) for _ in range(5)]
    await asyncio.sleep(0)
    for _ in range(4):  # releases 2 s apart while a backlog exists
        clock.advance(2.0)
        ctl.release()
        await asyncio.sleep(0)
    assert ctl.estimated_wait_s(0) > 0.9  # EWMA has learned the ~2 s drain interval
    with pytest.raises(AdmissionRejectedError, match="estimated wait"):
        await ctl.acquire(Priority.INTERACTIVE)
    for task in waiters:
        task.cancel()
    await asyncio.gather(*waiters, return_exceptions=True)


async def test_cancelled_waiter_leaves_the_queue() -> None:
    ctl, _, _ = controller(capacity=1, max_wait_s=5)
    await ctl.acquire(Priority.INTERACTIVE)
    task = asyncio.create_task(ctl.acquire(Priority.INTERACTIVE))
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert ctl.queued == 0
    ctl.release()
    ctl.release()  # never below zero
    assert ctl.inflight == 0
