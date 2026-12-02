"""One raw row per request, written as Parquet. Analysis only ever reads these rows."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

RunMeta = Mapping[str, str | int | float]


@dataclass(slots=True)
class RequestRecord:
    """Client-side measurements of one request, all times in seconds from run start.

    ``ttft_s`` is time to the first *content* token; ``first_byte_s`` to the first body byte
    (they differ when the server sends a role-only chunk first). ``cached_tokens`` is what the
    replica reports it reused from its prompt cache, when it reports it.
    """

    conversation_id: str
    turn: int
    scheduled_s: float
    sent_s: float
    status: int
    e2e_s: float
    first_byte_s: float | None = None
    ttft_s: float | None = None
    itl_s: list[float] = field(default_factory=list)
    chunks: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    replica: str | None = None
    error: str | None = None


FIELDS: list[tuple[str, pa.DataType]] = [
    ("conversation_id", pa.string()),
    ("turn", pa.int32()),
    ("scheduled_s", pa.float64()),
    ("sent_s", pa.float64()),
    ("status", pa.int32()),
    ("e2e_s", pa.float64()),
    ("first_byte_s", pa.float64()),
    ("ttft_s", pa.float64()),
    ("itl_s", pa.list_(pa.float64())),
    ("chunks", pa.int32()),
    ("prompt_tokens", pa.int64()),
    ("completion_tokens", pa.int64()),
    ("cached_tokens", pa.int64()),
    ("replica", pa.string()),
    ("error", pa.string()),
]
SCHEMA = pa.schema(FIELDS)


def to_table(records: Sequence[RequestRecord], meta: RunMeta) -> pa.Table:
    """Rows plus constant run-metadata columns (policy, workload, rate, rep, ...)."""
    table = pa.Table.from_pylist([asdict(r) for r in records], schema=SCHEMA)
    for key, value in sorted(meta.items()):
        if isinstance(value, bool):
            msg = f"run meta {key!r}: use str/int/float"
            raise TypeError(msg)
        arrow_type = (
            pa.string() if isinstance(value, str)
            else pa.int64() if isinstance(value, int)
            else pa.float64()
        )  # fmt: skip
        values: list[Any] = [value] * table.num_rows
        column = pa.array(values, type=arrow_type)
        table = table.append_column(key, column)
    return table


def write_records(records: Sequence[RequestRecord], meta: RunMeta, path: Path) -> None:
    """Write one run's rows to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(records, meta), path)
