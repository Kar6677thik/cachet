"""Send one streaming chat request and time it token by token."""

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from loadgen.records import RequestRecord
from loadgen.trace import Turn

Clock = Callable[[], float]
CHAT_PATH = "/v1/chat/completions"
OK = 200
ERROR_BODY_LIMIT = 300


def chat_payload(turn: Turn, seed: int) -> dict[str, Any]:
    """Request body. ``ignore_eos`` fixes output length so policies are compared on equal work."""
    return {
        "messages": list(turn.messages),
        "max_tokens": turn.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "cache_prompt": True,
    }


def _content(event: dict[str, Any]) -> str:
    choices = event.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    delta = choice.get("delta") or {}
    return str(delta.get("content") or choice.get("text") or "")


def _cached_tokens(event: dict[str, Any]) -> int | None:
    timings = event.get("timings") or {}
    if "cache_n" in timings:
        return int(timings["cache_n"])
    details = (event.get("usage") or {}).get("prompt_tokens_details") or {}
    if "cached_tokens" in details:
        return int(details["cached_tokens"])
    return None


class _StreamParser:
    """Folds SSE lines into a ``RequestRecord`` as they arrive."""

    def __init__(self, record: RequestRecord, sent: float) -> None:
        self._record = record
        self._sent = sent
        self._last_token: float | None = None

    def feed(self, line: str, now: float) -> bool:
        """Consume one line received at ``now``; returns True at end of stream."""
        record = self._record
        if record.first_byte_s is None:
            record.first_byte_s = now - self._sent
        if not line.startswith("data:"):
            return False
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return True
        event = json.loads(data)
        if _content(event):
            record.chunks += 1
            if record.ttft_s is None:
                record.ttft_s = now - self._sent
            elif self._last_token is not None:
                record.itl_s.append(now - self._last_token)
            self._last_token = now
        usage = event.get("usage") or {}
        if usage:
            record.prompt_tokens = usage.get("prompt_tokens", record.prompt_tokens)
            record.completion_tokens = usage.get("completion_tokens", record.completion_tokens)
        cached = _cached_tokens(event)
        if cached is not None:
            record.cached_tokens = cached
        return False


async def send_chat(  # noqa: PLR0913 - the request's identity and timing context
    client: httpx.AsyncClient,
    *,
    turn: Turn,
    conversation_id: str,
    turn_index: int,
    scheduled_s: float,
    run_start: float,
    seed: int,
    clock: Clock = time.perf_counter,
) -> RequestRecord:
    """Stream one request; never raises for HTTP or transport errors (they become rows)."""
    sent = clock()
    record = RequestRecord(
        conversation_id=conversation_id,
        turn=turn_index,
        scheduled_s=scheduled_s,
        sent_s=sent - run_start,
        status=0,
        e2e_s=0.0,
    )
    try:
        async with client.stream("POST", CHAT_PATH, json=chat_payload(turn, seed)) as response:
            record.status = response.status_code
            record.replica = response.headers.get("x-cachet-replica")
            if response.status_code != OK:
                body = (await response.aread()).decode("utf-8", "replace")
                record.error = body[:ERROR_BODY_LIMIT]
            else:
                parser = _StreamParser(record, sent)
                async for line in response.aiter_lines():
                    if parser.feed(line, clock()):
                        break
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        record.error = f"{type(exc).__name__}: {exc}"[:ERROR_BODY_LIMIT]
    record.e2e_s = clock() - sent
    return record
