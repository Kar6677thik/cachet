"""Traces: the replayable unit of load. Every workload is turned into one before running.

A trace is a list of conversations. A conversation starts at ``start_s`` (an open-loop
arrival) and sends its turns in order, each after the previous one completes plus the turn's
think time. Single-turn workloads are conversations with one turn. The same trace file drives
the real runner and the simulator, so train/held-out splits are reproducible.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

Message = dict[str, str]


@dataclass(frozen=True, slots=True)
class Turn:
    """One request: the full message history to send, and how long the user "thinks" first."""

    messages: tuple[Message, ...]
    max_tokens: int
    think_s: float = 0.0


@dataclass(frozen=True, slots=True)
class Conversation:
    """A sequence of dependent turns that starts at an open-loop arrival time."""

    id: str
    start_s: float
    turns: tuple[Turn, ...]
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Trace:
    """A workload instance: named, seeded, ordered by start time."""

    workload: str
    seed: int
    conversations: tuple[Conversation, ...]

    @property
    def requests(self) -> int:
        """Total number of turns (requests) in the trace."""
        return sum(len(c.turns) for c in self.conversations)

    def window(self, start_s: float, end_s: float) -> "Trace":
        """Conversations starting in ``[start_s, end_s)``, re-based to start at 0.

        Used to cut training and held-out slices from one long trace.
        """
        picked = tuple(
            Conversation(c.id, c.start_s - start_s, c.turns, c.tags)
            for c in self.conversations
            if start_s <= c.start_s < end_s
        )
        return Trace(self.workload, self.seed, picked)


def _turn_from(data: dict[str, Any]) -> Turn:
    return Turn(
        messages=tuple(dict(m) for m in data["messages"]),
        max_tokens=int(data["max_tokens"]),
        think_s=float(data.get("think_s", 0.0)),
    )


def write_trace(trace: Trace, path: Path) -> None:
    """JSON lines: a header line, then one conversation per line."""
    lines = [json.dumps({"workload": trace.workload, "seed": trace.seed})]
    lines.extend(json.dumps(asdict(c)) for c in trace.conversations)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_trace(path: Path) -> Trace:
    """Inverse of ``write_trace``."""
    header, *rows = path.read_text(encoding="utf-8").splitlines()
    meta = json.loads(header)
    conversations = []
    for row in rows:
        data = json.loads(row)
        conversations.append(
            Conversation(
                id=data["id"],
                start_s=float(data["start_s"]),
                turns=tuple(_turn_from(t) for t in data["turns"]),
                tags=dict(data.get("tags", {})),
            )
        )
    return Trace(meta["workload"], int(meta["seed"]), tuple(conversations))


def merge(workload: str, seed: int, parts: Iterable[Sequence[Conversation]]) -> Trace:
    """Combine conversation lists into one trace ordered by start time."""
    convs = sorted((c for part in parts for c in part), key=lambda c: (c.start_s, c.id))
    return Trace(workload, seed, tuple(convs))
