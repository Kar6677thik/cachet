"""Routing decision time (design.md N2) and per-request prefix planning cost, in-process.

Usage::

    uv run python -m analysis.decision_time --tokenizer-dir <model dir> --out results/microbench

N2 is "policy + index lookup, 4 replicas, full index: p99 <= 200 us". This times exactly that
for every policy: matching a request's blocks against a prefix index whose four LRUs are full,
then ``policy.choose`` over four replicas with fresh metrics. Tokenizing and hashing the prompt
are timed separately: they are the rest of the router's per-request work before it forwards
a request, and they explain the overhead measured end to end (N1).

Requests are the agentic workload's (24 shared ~1,800-token prompts), the size the
benchmarks use. Writes ``decision_time.json`` and ``decision_time.md`` to a timestamped
directory under ``--out``, with the host, Python version and commit.
"""

import argparse
import functools
import json
import os
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from cachet.adapters.tokenizers import HfChatTokenizer
from cachet.application.ports import Tokenizer
from cachet.bootstrap import POLICIES
from cachet.config import RoutingConfig
from cachet.domain.prefix import PrefixIndex, block_hashes
from cachet.domain.replica import MetricsSample, Replica, ReplicaView
from cachet.domain.routing import RouteContext, RoutingPolicy
from loadgen.client import chat_payload
from loadgen.workloads import AgenticSpec, agentic

CHAT_PATH = "/v1/chat/completions"
BLOCK_SIZE = 16
REPLICAS = 4
CAPACITY_BLOCKS = 1024  # 16,384 tokens per replica, as on the Kaggle pool
N2_P99_US = 200.0


def _percentiles_us(samples_ns: Sequence[int]) -> dict[str, float]:
    values = np.asarray(samples_ns, dtype=float) / 1000.0
    return {
        "p50_us": float(np.percentile(values, 50)),
        "p99_us": float(np.percentile(values, 99)),
        "max_us": float(values.max()),
        "n": len(values),
    }


def _time_each[T](items: Iterable[T], fn: Callable[[T], object]) -> list[int]:
    """Wall time of ``fn(item)`` for every item, in nanoseconds."""
    out = []
    for item in items:
        started = time.perf_counter_ns()
        fn(item)
        out.append(time.perf_counter_ns() - started)
    return out


def _decide(
    policy: RoutingPolicy, views: Sequence[ReplicaView], index: PrefixIndex, blocks: tuple[int, ...]
) -> None:
    policy.choose(views, RouteContext(blocks, index.match(blocks)))


def _views(rng: random.Random) -> list[ReplicaView]:
    return [
        ReplicaView(
            Replica(f"r{i}", f"http://r{i}", slots=8),
            inflight=rng.randint(0, 8),
            metrics=MetricsSample(rng.randint(0, 8), rng.randint(0, 4), rng.random(), 0.0),
        )
        for i in range(REPLICAS)
    ]


def _full_index(rng: random.Random, prompts: Sequence[tuple[int, ...]]) -> PrefixIndex:
    """Every replica's LRU filled to capacity; some replicas hold some of the real prompts."""
    index = PrefixIndex()
    index.set_replicas({f"r{i}": CAPACITY_BLOCKS for i in range(REPLICAS)})
    for i in range(REPLICAS):
        index.record(f"r{i}", tuple(rng.getrandbits(63) for _ in range(CAPACITY_BLOCKS)))
        for blocks in prompts[i :: REPLICAS + 1]:
            index.record(f"r{i}", blocks)
    return index


def measure(tokenizer: Tokenizer, *, requests: int, repeats: int, seed: int) -> dict[str, Any]:
    """Timings in microseconds: planning (tokenize, hash) and decision (match + choose)."""
    rng = random.Random(seed)  # noqa: S311 - synthetic load, not security
    trace = agentic(AgenticSpec(n_prompts=24, system_words=1500, user_words=30), 10.0, 60.0, seed)
    payloads = [chat_payload(c.turns[0], seed) for c in trace.conversations][:requests]
    tokens = [tokenizer.prompt_tokens(CHAT_PATH, p) for p in payloads]
    blocks = [block_hashes(t, BLOCK_SIZE) for t in tokens]
    result: dict[str, Any] = {
        "prompt_tokens_mean": float(np.mean([len(t) for t in tokens])),
        "tokenize": _percentiles_us(
            _time_each(payloads, functools.partial(tokenizer.prompt_tokens, CHAT_PATH))
        ),
        "hash_blocks": _percentiles_us(
            _time_each(tokens, functools.partial(block_hashes, block_size=BLOCK_SIZE))
        ),
        "decision": {},
    }
    index = _full_index(rng, blocks)
    views = _views(rng)
    for name, factory in sorted(POLICIES.items()):
        policy = factory(RoutingConfig(policy=name), random.Random(seed))  # noqa: S311
        decide = functools.partial(_decide, policy, views, index)
        result["decision"][name] = _percentiles_us(_time_each(blocks * repeats, decide))
    return result


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git from PATH, like make
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("CACHET_COMMIT", "unknown")


def markdown(result: dict[str, Any]) -> str:
    """Tables for the result doc."""
    lines = [
        (
            f"Host: {result['host']['machine']}, {result['host']['cpus']} CPUs, "
            f"Python {result['host']['python']}; commit `{result['commit'][:7]}`. "
            f"Prompts: {result['prompt_tokens_mean']:.0f} tokens on average."
        ),
        "",
        "| step | p50 (µs) | p99 (µs) | max (µs) | samples |",
        "|---|---|---|---|---|",
    ]
    for step in ("tokenize", "hash_blocks"):
        r = result[step]
        lines.append(
            f"| {step} | {r['p50_us']:.1f} | {r['p99_us']:.1f} | {r['max_us']:.1f} | {r['n']} |"
        )
    lines += [
        "",
        (
            f"Decision (index match + choose, {REPLICAS} replicas, full index); "
            f"N2 target p99 <= {N2_P99_US:.0f} µs:"
        ),
        "",
        "| policy | p50 (µs) | p99 (µs) | max (µs) | samples | N2 |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in result["decision"].items():
        verdict = "met" if r["p99_us"] <= N2_P99_US else "missed"
        lines.append(
            f"| {name} | {r['p50_us']:.1f} | {r['p99_us']:.1f} | {r['max_us']:.1f} | {r['n']} "
            f"| {verdict} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args(argv)
    tokenizer = HfChatTokenizer.from_dir(args.tokenizer_dir)
    result = measure(tokenizer, requests=args.requests, repeats=args.repeats, seed=args.seed)
    result |= {
        "commit": _commit(),
        "host": {
            "machine": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    out = args.out / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    (out / "decision_time.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "decision_time.md").write_text(markdown(result), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
