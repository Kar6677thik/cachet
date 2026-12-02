import itertools
import json
from collections.abc import Callable

import httpx

from loadgen.client import chat_payload, send_chat
from loadgen.runner import RunConfig, replay
from loadgen.trace import Conversation, Trace, Turn

TURN = Turn(({"role": "user", "content": "hi"},), max_tokens=3)


def sse(*events: dict[str, object]) -> bytes:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return body.encode()


STREAM = sse(
    {"choices": [{"delta": {"role": "assistant"}}]},
    {"choices": [{"delta": {"content": "a"}}]},
    {"choices": [{"delta": {"content": "b"}}]},
    {"choices": [{"delta": {"content": "c"}}]},
    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3},
     "timings": {"cache_n": 6, "prompt_n": 4}},
)  # fmt: skip


def ticking() -> Callable[[], float]:
    counter = itertools.count()
    return lambda: float(next(counter))


def transport(status: int = 200, body: bytes = STREAM) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(status, content=body, headers={"x-cachet-replica": "r1"})

    return httpx.MockTransport(handle)


def test_payload_fixes_output_length_and_streams_usage() -> None:
    payload = chat_payload(TURN, seed=5)
    assert payload["ignore_eos"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["seed"] == 5


async def test_send_chat_times_tokens_and_reads_cache_stats() -> None:
    async with httpx.AsyncClient(transport=transport(), base_url="http://x") as client:
        record = await send_chat(
            client, turn=TURN, conversation_id="c", turn_index=0, scheduled_s=0.0,
            run_start=0.0, seed=0, clock=ticking(),
        )  # fmt: skip
    assert record.status == 200
    assert record.replica == "r1"
    assert record.chunks == 3
    assert record.first_byte_s is not None
    assert record.ttft_s is not None
    assert record.ttft_s > record.first_byte_s  # the role-only chunk is not a token
    assert len(record.itl_s) == 2
    assert (record.prompt_tokens, record.completion_tokens, record.cached_tokens) == (10, 3, 6)
    assert record.error is None


async def test_http_error_becomes_a_row() -> None:
    async with httpx.AsyncClient(
        transport=transport(429, b'{"error":"busy"}'), base_url="http://x"
    ) as client:
        record = await send_chat(
            client, turn=TURN, conversation_id="c", turn_index=0, scheduled_s=0.0,
            run_start=0.0, seed=0,
        )  # fmt: skip
    assert record.status == 429
    assert record.error is not None
    assert "busy" in record.error
    assert record.ttft_s is None


async def test_transport_error_becomes_a_row() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        msg = "refused"
        raise httpx.ConnectError(msg, request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(refuse), base_url="http://x"
    ) as client:
        record = await send_chat(
            client, turn=TURN, conversation_id="c", turn_index=0, scheduled_s=0.0,
            run_start=0.0, seed=0,
        )  # fmt: skip
    assert record.status == 0
    assert record.error is not None
    assert record.error.startswith("ConnectError")


async def test_cached_tokens_fall_back_to_openai_usage_details() -> None:
    body = sse(
        {"choices": [{"delta": {"content": "a"}}]},
        {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 1,
                                  "prompt_tokens_details": {"cached_tokens": 5}}},
    )  # fmt: skip
    async with httpx.AsyncClient(transport=transport(body=body), base_url="http://x") as client:
        record = await send_chat(
            client, turn=TURN, conversation_id="c", turn_index=0, scheduled_s=0.0,
            run_start=0.0, seed=0,
        )  # fmt: skip
    assert record.cached_tokens == 5


async def test_replay_sends_every_turn_and_stops_a_conversation_on_error() -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        n = len(json.loads(request.content)["messages"])
        calls.append(n)
        return httpx.Response(503 if n == 3 else 200, content=STREAM)

    trace = Trace(
        "t",
        0,
        (
            Conversation("a", 0.0, (TURN, Turn(TURN.messages * 3, 3, 0.0), TURN)),
            Conversation("b", 0.01, (TURN,)),
        ),
    )
    records = await replay(
        trace, RunConfig(target="http://x"), transport=httpx.MockTransport(handle)
    )
    assert sorted(calls) == [1, 1, 3]  # the turn after the 503 is never sent
    assert {r.conversation_id for r in records} == {"a", "b"}
    assert sorted(r.status for r in records) == [200, 200, 503]
