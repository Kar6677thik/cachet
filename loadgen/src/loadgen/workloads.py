"""Workload generators: (a) multi-turn chat from a dataset, (b) agentic, (c) no-sharing control.

Arrivals are open-loop Poisson: conversation start times are drawn independently of how fast
the server answers, so queueing shows up in latency instead of being hidden by a closed loop.
"""

import functools
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from loadgen.trace import Conversation, Message, Trace, Turn

# A plain vocabulary keeps generated prompts tokenizer-friendly (≈1.3 tokens per word for
# BPE tokenizers such as Qwen's) while letting a seed fully determine the text.
_VOCAB_TEXT = """
the of and to in is that for it as was with be by on not he this are or his from at
which but have an they you were her she there one all we their can has been if more when
will would who so no out up into than them only other time new some could these two may
first then do any like my now over such our man me even most made after also did many
before must through back years where much your way well down should because each just
those people how too little state good very make world still own see men work long get
here between both life being under never day same another know while last might us great
old year off come since against go came right used take three system data model server
request cache memory token prefix route queue replica latency throughput signal network
process thread value result method policy weight score index block hash table record
"""
VOCAB: tuple[str, ...] = tuple(_VOCAB_TEXT.split())


def poisson_arrivals(rate_per_s: float, duration_s: float, rng: np.random.Generator) -> list[float]:
    """Arrival offsets of a homogeneous Poisson process on ``[0, duration_s)``."""
    if rate_per_s <= 0 or duration_s <= 0:
        return []
    times: list[float] = []
    t = float(rng.exponential(1.0 / rate_per_s))
    while t < duration_s:
        times.append(t)
        t += float(rng.exponential(1.0 / rate_per_s))
    return times


def words(rng: np.random.Generator, n: int) -> str:
    """``n`` vocabulary words drawn uniformly."""
    return " ".join(VOCAB[i] for i in rng.integers(0, len(VOCAB), size=n))


@dataclass(frozen=True, slots=True)
class AgenticSpec:
    """N long shared system prompts × many short user turns (workload b)."""

    n_prompts: int = 8
    system_words: int = 600
    user_words: int = 30
    max_tokens: int = 32
    zipf_s: float = 0.0  # 0 = uniform popularity; >0 skews traffic towards a few prompts


@dataclass(frozen=True, slots=True)
class NoSharingSpec:
    """Unique prompts of the same size as the agentic workload (workload c, the control)."""

    system_words: int = 600
    user_words: int = 30
    max_tokens: int = 32


@dataclass(frozen=True, slots=True)
class ChatSpec:
    """Multi-turn chat replayed from a ShareGPT- or LMSYS-format file (workload a)."""

    path: Path
    max_turns: int = 6
    max_prompt_chars: int = 12_000
    max_tokens: int = 64
    think_mean_s: float = 5.0
    dataset_format: Literal["sharegpt", "lmsys"] = "sharegpt"


def agentic(spec: AgenticSpec, rate: float, duration_s: float, seed: int) -> Trace:
    """Requests share one of ``n_prompts`` system prompts; popularity optionally Zipf-skewed."""
    rng = np.random.default_rng(seed)
    systems = [
        f"Agent profile {i}. " + words(rng, spec.system_words) for i in range(spec.n_prompts)
    ]
    ranks = np.arange(1, spec.n_prompts + 1, dtype=float)
    weights = ranks ** (-spec.zipf_s)
    weights /= weights.sum()
    conversations = []
    for i, start in enumerate(poisson_arrivals(rate, duration_s, rng)):
        k = int(rng.choice(spec.n_prompts, p=weights))
        messages = (
            {"role": "system", "content": systems[k]},
            {"role": "user", "content": words(rng, spec.user_words)},
        )
        conversations.append(
            Conversation(
                f"agentic-{i}", start, (Turn(messages, spec.max_tokens),), {"prompt": str(k)}
            )
        )
    return Trace("agentic", seed, tuple(conversations))


def no_sharing(spec: NoSharingSpec, rate: float, duration_s: float, seed: int) -> Trace:
    """Every request has its own system prompt, so cached prefixes never help."""
    rng = np.random.default_rng(seed)
    conversations = []
    for i, start in enumerate(poisson_arrivals(rate, duration_s, rng)):
        messages = (
            {"role": "system", "content": f"{i} " + words(rng, spec.system_words)},
            {"role": "user", "content": words(rng, spec.user_words)},
        )
        conversations.append(
            Conversation(f"nosharing-{i}", start, (Turn(messages, spec.max_tokens),))
        )
    return Trace("nosharing", seed, tuple(conversations))


@functools.lru_cache(maxsize=2)
def _dataset(path: Path, dataset_format: str) -> tuple[tuple[Message, ...], ...]:
    """Parse once per process.

    An experiment builds a trace per rate and repetition, and the ShareGPT file is ~670 MB.
    """
    return tuple(tuple(d) for d in _dialogues(path, dataset_format))


def _dialogues(path: Path, dataset_format: str) -> Iterator[list[Message]]:
    """Yield dialogues as alternating user/assistant messages, skipping malformed ones."""
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    for item in raw:
        if dataset_format == "sharegpt":
            turns = item.get("conversations") or []
            role_map = {
                "human": "user",
                "user": "user",
                "gpt": "assistant",
                "assistant": "assistant",
            }
            msgs = [
                {"role": role_map.get(t.get("from", ""), ""), "content": str(t.get("value", ""))}
                for t in turns
            ]
        else:
            msgs = [
                {"role": str(t.get("role", "")), "content": str(t.get("content", ""))}
                for t in item.get("conversation") or []
            ]
        if msgs and all(
            m["role"] == ("user" if i % 2 == 0 else "assistant") and m["content"]
            for i, m in enumerate(msgs)
        ):
            yield msgs


def chat(spec: ChatSpec, rate: float, duration_s: float, seed: int) -> Trace:
    """Conversations start at Poisson arrivals; turn k sends the history up to user turn k.

    Assistant turns come from the dataset, not from the served model, so every policy sees
    byte-identical prompts. Dialogues are drawn without replacement in a seeded order.
    """
    rng = np.random.default_rng(seed)
    pool = [d for d in _dataset(spec.path, spec.dataset_format) if len(d) >= 2]  # noqa: PLR2004 - one user+assistant exchange
    order = rng.permutation(len(pool))
    conversations = []
    for i, start in enumerate(poisson_arrivals(rate, duration_s, rng)):
        if i >= len(order):
            break
        dialogue = pool[int(order[i])]
        turns: list[Turn] = []
        for k in range(0, len(dialogue), 2):
            history = tuple(dialogue[: k + 1])
            if (
                len(turns) >= spec.max_turns
                or sum(len(m["content"]) for m in history) > spec.max_prompt_chars
            ):
                break
            think = float(rng.exponential(spec.think_mean_s)) if turns else 0.0
            turns.append(Turn(history, spec.max_tokens, think))
        if turns:
            conversations.append(Conversation(f"chat-{i}", start, tuple(turns)))
    return Trace("chat", seed, tuple(conversations))
