"""A fake llama-server for tests, router-overhead runs and demos without a model.

It mimics the parts of llama-server that Cachet depends on: OpenAI-compatible streaming,
``/health``, Prometheus ``/metrics`` with llama.cpp metric names, and per-slot prompt caching
(a new prompt reuses the longest common prefix of a free slot's previous prompt). Prefill time
scales with the *uncached* part of the prompt, so prefix-aware routing has a visible effect.
Tokens are approximated as ``chars_per_token`` characters.
"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse


@dataclass(frozen=True, slots=True)
class StubConfig:
    """Service-time model of the simulated replica."""

    slots: int = 4
    base_ttft_s: float = 0.005
    prefill_s_per_token: float = 0.0
    tpot_s: float = 0.0
    default_tokens: int = 16
    chars_per_token: int = 4
    model: str = "stub"


@dataclass(frozen=True, slots=True)
class _Slot:
    index: int
    cached_chars: int


# llama-server reuses a slot's cache only if the shared prefix covers at least this fraction
# of the new prompt (``--slot-prompt-similarity``, default 0.5); otherwise it takes the least
# recently used slot, so a weak match does not evict another conversation's prompt.
SLOT_PROMPT_SIMILARITY = 0.5


class _SlotPool:
    """Slots with llama.cpp-like reuse.

    A request takes the free slot sharing the longest prefix if it is similar enough, else
    the least recently used free slot.
    """

    def __init__(self, slots: int) -> None:
        self._prompts = [""] * slots
        self._free = set(range(slots))
        self._used_at = [-1] * slots  # acquisition order; -1 = never used
        self._clock = 0
        self._cond = asyncio.Condition()
        self.waiting = 0

    @property
    def running(self) -> int:
        return len(self._prompts) - len(self._free)

    @property
    def usage(self) -> float:
        used = sum(1 for p in self._prompts if p)
        return used / len(self._prompts)

    async def acquire(self, prompt: str) -> _Slot:
        async with self._cond:
            self.waiting += 1
            try:
                await self._cond.wait_for(lambda: bool(self._free))
            finally:
                self.waiting -= 1
            free = sorted(self._free)
            best = max(free, key=lambda i: common_prefix_len(self._prompts[i], prompt))
            shared = common_prefix_len(self._prompts[best], prompt)
            if shared < SLOT_PROMPT_SIMILARITY * len(prompt):
                best = min(free, key=lambda i: self._used_at[i])
                shared = common_prefix_len(self._prompts[best], prompt)
            self._free.remove(best)
            self._clock += 1
            self._used_at[best] = self._clock
            return _Slot(best, shared)

    async def release(self, slot: _Slot, cached_text: str) -> None:
        async with self._cond:
            self._prompts[slot.index] = cached_text
            self._free.add(slot.index)
            self._cond.notify()


def common_prefix_len(a: str, b: str) -> int:
    """Length of the shared leading substring of ``a`` and ``b``."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _prompt_text(path: str, payload: dict[str, Any]) -> str:
    if path.endswith("/chat/completions"):
        messages = payload.get("messages") or []
        return "".join(f"<|{m.get('role', '')}|>{m.get('content', '')}" for m in messages)
    prompt = payload.get("prompt", "")
    return prompt if isinstance(prompt, str) else json.dumps(prompt)


def create_stub_app(config: StubConfig) -> FastAPI:  # noqa: C901 - one closure per endpoint
    """Build the fake replica."""
    pool = _SlotPool(config.slots)
    app = FastAPI(title="cachet-stub-backend", docs_url=None, redoc_url=None)

    def tokens(chars: int) -> int:
        return max(0, chars // config.chars_per_token)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/props")
    async def props() -> dict[str, Any]:
        return {"build_info": "cachet-stub", "total_slots": config.slots, "model": config.model}

    @app.get("/metrics")
    async def metrics() -> Response:
        body = (
            "# TYPE llamacpp:requests_processing gauge\n"
            f"llamacpp:requests_processing {pool.running}\n"
            "# TYPE llamacpp:requests_deferred gauge\n"
            f"llamacpp:requests_deferred {pool.waiting}\n"
            "# TYPE llamacpp:kv_cache_usage_ratio gauge\n"
            f"llamacpp:kv_cache_usage_ratio {pool.usage}\n"
        )
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    async def complete(request: Request) -> Response:
        payload = json.loads(await request.body())
        chat = request.url.path.endswith("/chat/completions")
        prompt = _prompt_text(request.url.path, payload)
        n_out = int(payload.get("max_tokens") or config.default_tokens)
        slot = await pool.acquire(prompt)
        prompt_n, cache_n = tokens(len(prompt)), tokens(slot.cached_chars)
        await asyncio.sleep(config.base_ttft_s + (prompt_n - cache_n) * config.prefill_s_per_token)
        rid, created = f"stub-{uuid.uuid4().hex[:12]}", int(time.time())
        text = "".join(f"t{i} " for i in range(n_out))
        usage = {"prompt_tokens": prompt_n, "completion_tokens": n_out,
                 "total_tokens": prompt_n + n_out,
                 "prompt_tokens_details": {"cached_tokens": cache_n}}  # fmt: skip
        timings = {"prompt_n": prompt_n - cache_n, "cache_n": cache_n, "predicted_n": n_out}

        def chunk(content: str | None, *, last: bool) -> bytes:
            delta: dict[str, Any] = {} if content is None else {"content": content}
            choice: dict[str, Any] = (
                {"index": 0, "delta": delta, "finish_reason": "length" if last else None}
                if chat
                else {
                    "index": 0,
                    "text": content or "",
                    "finish_reason": "length" if last else None,
                }
            )
            event: dict[str, Any] = {"id": rid, "object": "chat.completion.chunk" if chat
                                     else "text_completion", "created": created,
                                     "model": config.model, "choices": [choice]}  # fmt: skip
            if last:
                event |= {"usage": usage, "timings": timings}
            return f"data: {json.dumps(event)}\n\n".encode()

        async def stream() -> AsyncIterator[bytes]:
            try:
                for i in range(n_out):
                    if i:
                        await asyncio.sleep(config.tpot_s)
                    yield chunk(f"t{i} ", last=False)
                yield chunk(None, last=True)
                yield b"data: [DONE]\n\n"
            finally:
                await pool.release(slot, prompt + text)

        if payload.get("stream"):
            return StreamingResponse(stream(), media_type="text/event-stream")
        try:
            await asyncio.sleep(config.tpot_s * max(0, n_out - 1))
        finally:
            await pool.release(slot, prompt + text)
        choice = (
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length",
            }
            if chat
            else {"index": 0, "text": text, "finish_reason": "length"}
        )
        return JSONResponse({"id": rid, "object": "chat.completion" if chat else "text_completion",
                             "created": created, "model": config.model, "choices": [choice],
                             "usage": usage, "timings": timings})  # fmt: skip

    app.add_api_route("/v1/chat/completions", complete, methods=["POST"])
    app.add_api_route("/v1/completions", complete, methods=["POST"])
    return app
