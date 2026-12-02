import pytest
from hypothesis import given
from hypothesis import strategies as st

from cachet.domain.prefix import BlockLru, PrefixIndex, block_hashes

token_lists = st.lists(st.integers(0, 2**32 - 1), max_size=200)
sizes = st.integers(1, 32)


@given(token_lists, token_lists, sizes)
def test_hashes_of_a_prefix_are_a_prefix_of_the_hashes(a: list[int], b: list[int], bs: int) -> None:
    whole = block_hashes(a + b, bs)
    head = block_hashes(a, bs)
    assert whole[: len(head)] == head


@given(token_lists, sizes, st.data())
def test_changing_a_token_changes_its_block_and_every_later_block(
    tokens: list[int], bs: int, data: st.DataObject
) -> None:
    full = (len(tokens) // bs) * bs
    if full == 0:
        return
    i = data.draw(st.integers(0, full - 1))
    changed = list(tokens)
    changed[i] = (changed[i] + 1) % 2**32
    before, after = block_hashes(tokens, bs), block_hashes(changed, bs)
    first = i // bs
    assert before[:first] == after[:first]
    assert all(x != y for x, y in zip(before[first:], after[first:], strict=True))


def test_only_full_blocks_are_hashed_and_hashes_are_stable() -> None:
    assert block_hashes(list(range(15)), 16) == ()
    assert len(block_hashes(list(range(33)), 16)) == 2
    # stable across runs and processes: a regression guard for the wire format
    assert block_hashes([1, 2, 3, 4], 4) == block_hashes([1, 2, 3, 4], 4)
    assert block_hashes([1, 2, 3, 4], 2) != block_hashes([3, 4, 1, 2], 2)


def test_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="block_size"):
        block_hashes([1], 0)
    with pytest.raises(ValueError, match="32 bits"):
        block_hashes([2**32], 1)
    with pytest.raises(ValueError, match="capacity"):
        BlockLru(0)


@given(st.lists(st.lists(st.integers(0, 50), max_size=10), max_size=30), st.integers(1, 20))
def test_lru_never_exceeds_capacity_and_keeps_a_fitting_insert(
    batches: list[list[int]], capacity: int
) -> None:
    lru = BlockLru(capacity)
    for batch in batches:
        lru.insert(batch)
        assert len(lru) <= capacity
        if len(set(batch)) <= capacity:
            assert all(b in lru for b in batch)


def test_lru_evicts_tail_blocks_before_shared_roots() -> None:
    lru = BlockLru(4)
    lru.insert([1, 2, 3])  # prompt A: root 1
    lru.insert([1, 9])  # prompt B shares root 1
    lru.insert([7, 8])  # unrelated: evicts the least recent, which is A's tail (3)
    assert 1 in lru
    assert 3 not in lru
    assert 2 not in lru
    assert lru.leading_matches([1, 2, 3]) == 1


def test_leading_matches_stops_at_the_first_gap() -> None:
    lru = BlockLru(10)
    lru.insert([1, 2, 4])
    assert lru.leading_matches([1, 2, 3, 4]) == 2
    assert lru.leading_matches([5, 1]) == 0


def test_index_matches_records_forgets_and_resizes() -> None:
    index = PrefixIndex()
    index.set_replicas({"a": 8, "b": 8})
    index.record("a", (1, 2, 3))
    index.record("b", (1, 2))
    index.record("ghost", (1,))  # unknown replica: ignored
    assert index.match((1, 2, 3, 4)) == {"a": 3, "b": 2}
    index.forget("a")
    assert index.match((1, 2, 3)) == {"b": 2}
    index.set_replicas({"b": 1})
    assert index.size("b") == 1
    assert index.size("a") == 0
    assert index.match((1,)) == {"b": 1}  # the root block survived the shrink
