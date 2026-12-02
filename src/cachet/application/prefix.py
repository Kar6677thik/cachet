"""PrefixPlanner: request → prefix blocks and per-replica matches; learns from routing."""

from collections.abc import Mapping
from typing import Any

import structlog

from cachet.application.ports import Clock, RouterTelemetry, Tokenizer
from cachet.domain.errors import TokenizationError
from cachet.domain.prefix import PrefixIndex, block_hashes
from cachet.domain.routing import RouteContext

log = structlog.get_logger(__name__)


class PrefixPlanner:
    """Owns the prefix index on behalf of the router.

    ``plan`` runs before routing (tokenize → hash blocks → match); ``record`` runs once the
    chosen replica produced its first byte, i.e. it has prefilled the prompt and holds it.
    """

    def __init__(
        self,
        *,
        tokenizer: Tokenizer,
        index: PrefixIndex,
        block_size: int,
        clock: Clock,
        telemetry: RouterTelemetry,
    ) -> None:
        self._tokenizer = tokenizer
        self._index = index
        self._block_size = block_size
        self._clock = clock
        self._telemetry = telemetry

    def plan(self, path: str, payload: Mapping[str, Any]) -> RouteContext:
        """Route context for a request; an untokenizable request simply gets no prefix info."""
        started = self._clock.monotonic()
        try:
            tokens = self._tokenizer.prompt_tokens(path, payload)
        except TokenizationError as exc:
            log.info("prefix.untokenizable", reason=str(exc))
            return RouteContext()
        blocks = block_hashes(tokens, self._block_size)
        ctx = RouteContext(blocks, self._index.match(blocks))
        self._telemetry.prefix_planned(self._clock.monotonic() - started, len(blocks))
        return ctx

    def record(self, replica_id: str, ctx: RouteContext) -> None:
        """The replica now holds this prompt's blocks."""
        self._index.record(replica_id, ctx.blocks)

    def forget(self, replica_id: str) -> None:
        """The replica restarted (or recovered): assume its cache is empty."""
        self._index.forget(replica_id)

    def set_capacities(self, capacity_tokens: Mapping[str, int]) -> None:
        """Size each replica's LRU from its approximate cache capacity in tokens."""
        self._index.set_replicas(
            {rid: max(1, tokens // self._block_size) for rid, tokens in capacity_tokens.items()}
        )
