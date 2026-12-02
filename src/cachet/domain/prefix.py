"""Router-side approximate prefix index.

A prompt's tokens are cut into fixed-size blocks and hash-chained: block ``i``'s hash covers
block ``i`` *and* every block before it, so equal hashes mean equal prefixes. Each replica
gets an LRU of the block hashes it is believed to hold, sized to approximate its real cache.
The longest run of leading blocks found in a replica's LRU is that replica's prefix match.

This is an estimate: the router cannot see evictions inside the replica. The gap between
estimated and replica-reported cached tokens is measured, not assumed away.
"""

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Mapping, Sequence

SEED = 0x63616368_65740000  # "cachet\0\0": fixed so hashes are stable across processes
MAX_TOKEN_ID = 2**32


def block_hashes(tokens: Sequence[int], block_size: int) -> tuple[int, ...]:
    """Chained 64-bit hashes of each *full* block of ``tokens``.

    A trailing partial block is not hashed: it cannot be matched reliably by a later request
    that continues the same text.
    """
    if block_size < 1:
        msg = f"block_size must be >= 1, got {block_size}"
        raise ValueError(msg)
    hashes: list[int] = []
    previous = SEED
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block = tokens[start : start + block_size]
        if any(not 0 <= t < MAX_TOKEN_ID for t in block):
            msg = "token ids must fit in 32 bits"
            raise ValueError(msg)
        digest = hashlib.blake2b(
            struct.pack(f"<Q{block_size}I", previous, *block), digest_size=8
        ).digest()
        previous = int.from_bytes(digest, "little")
        hashes.append(previous)
    return tuple(hashes)


class BlockLru:
    """Bounded LRU set of block hashes for one replica."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            msg = f"capacity must be >= 1, got {capacity}"
            raise ValueError(msg)
        self.capacity = capacity
        self._blocks: OrderedDict[int, None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._blocks)

    def __contains__(self, block: int) -> bool:
        return block in self._blocks

    def leading_matches(self, blocks: Sequence[int]) -> int:
        """How many of ``blocks``, from the first, are present without a gap."""
        count = 0
        for block in blocks:
            if block not in self._blocks:
                break
            count += 1
        return count

    def resize(self, capacity: int) -> None:
        """Change capacity, evicting least recent blocks if it shrank."""
        if capacity < 1:
            msg = f"capacity must be >= 1, got {capacity}"
            raise ValueError(msg)
        self.capacity = capacity
        while len(self._blocks) > self.capacity:
            self._blocks.popitem(last=False)

    def insert(self, blocks: Sequence[int]) -> None:
        """Mark ``blocks`` as most recently used, evicting the least recent beyond capacity.

        Blocks are touched last-to-first so a prompt's *root* blocks end up most recent: they
        are the ones other requests share, so they should be the last to be evicted.
        """
        for block in reversed(blocks):
            self._blocks[block] = None
            self._blocks.move_to_end(block)
        while len(self._blocks) > self.capacity:
            self._blocks.popitem(last=False)


class PrefixIndex:
    """Per-replica block LRUs plus the match and record operations policies need."""

    def __init__(self) -> None:
        self._lrus: dict[str, BlockLru] = {}

    def set_replicas(self, capacities: Mapping[str, int]) -> None:
        """Track exactly these replicas; keeps the contents of replicas that stay."""
        for gone in self._lrus.keys() - capacities.keys():
            del self._lrus[gone]
        for rid, capacity in capacities.items():
            lru = self._lrus.get(rid)
            if lru is None:
                self._lrus[rid] = BlockLru(capacity)
            else:
                lru.resize(capacity)

    def match(self, blocks: Sequence[int]) -> dict[str, int]:
        """Leading-block match length per replica (only replicas with a match > 0)."""
        out = {}
        for rid, lru in self._lrus.items():
            matched = lru.leading_matches(blocks)
            if matched:
                out[rid] = matched
        return out

    def record(self, replica_id: str, blocks: Sequence[int]) -> None:
        """The replica has (just) processed a prompt with these blocks."""
        lru = self._lrus.get(replica_id)
        if lru is not None and blocks:
            lru.insert(blocks)

    def forget(self, replica_id: str) -> None:
        """Drop everything believed cached on a replica (e.g. it restarted)."""
        lru = self._lrus.get(replica_id)
        if lru is not None:
            self._lrus[replica_id] = BlockLru(lru.capacity)

    def size(self, replica_id: str) -> int:
        """Blocks currently tracked for the replica."""
        lru = self._lrus.get(replica_id)
        return 0 if lru is None else len(lru)
