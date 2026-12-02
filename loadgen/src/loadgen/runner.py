"""Open-loop replay of a trace against an OpenAI-compatible endpoint."""

import asyncio
import time
from dataclasses import dataclass

import httpx

from loadgen.client import Clock, send_chat
from loadgen.records import RequestRecord
from loadgen.trace import Conversation, Trace

OK = 200


@dataclass(frozen=True, slots=True)
class RunConfig:
    """How to replay: where to, how long to wait for stragglers, how much to allow in flight.

    ``max_inflight`` only protects the load generator's own sockets; if it is ever reached the
    run is no longer open-loop, which shows up as ``sent_s - scheduled_s`` lateness in the rows.
    """

    target: str
    seed: int = 0
    request_timeout_s: float = 600.0
    connect_timeout_s: float = 5.0
    drain_timeout_s: float = 900.0
    max_inflight: int = 4096


async def replay(
    trace: Trace,
    config: RunConfig,
    *,
    clock: Clock = time.perf_counter,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[RequestRecord]:
    """Send every conversation of ``trace`` at its start time; returns rows in completion order.

    ``transport`` lets tests replay against an in-process app instead of a socket.
    """
    records: list[RequestRecord] = []
    gate = asyncio.Semaphore(config.max_inflight)
    timeout = httpx.Timeout(config.request_timeout_s, connect=config.connect_timeout_s)
    limits = httpx.Limits(max_connections=config.max_inflight, max_keepalive_connections=256)
    async with httpx.AsyncClient(
        base_url=config.target, timeout=timeout, limits=limits, transport=transport
    ) as client:
        start = clock()

        async def converse(index: int, conv: Conversation) -> None:
            await asyncio.sleep(max(0.0, start + conv.start_s - clock()))
            for k, turn in enumerate(conv.turns):
                if k:
                    await asyncio.sleep(turn.think_s)
                scheduled = conv.start_s if k == 0 else clock() - start
                async with gate:
                    record = await send_chat(
                        client,
                        turn=turn,
                        conversation_id=conv.id,
                        turn_index=k,
                        scheduled_s=scheduled,
                        run_start=start,
                        seed=config.seed + index,
                        clock=clock,
                    )
                records.append(record)
                if record.status != OK:
                    return  # a rejected user does not continue the conversation

        tasks = [asyncio.create_task(converse(i, c)) for i, c in enumerate(trace.conversations)]
        horizon = max((c.start_s for c in trace.conversations), default=0.0)
        done, pending = await asyncio.wait(tasks, timeout=horizon + config.drain_timeout_s)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()
    return records
