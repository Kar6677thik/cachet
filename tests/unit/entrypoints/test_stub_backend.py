from cachet.entrypoints.stub_backend import _SlotPool

A = "<|system|>Agent 1 " + "a" * 400
B = "<|system|>Agent 2 " + "b" * 400


async def test_a_weak_prefix_match_takes_an_empty_slot_instead_of_evicting() -> None:
    pool = _SlotPool(2)
    first = await pool.acquire(A)
    await pool.release(first, A)
    other = await pool.acquire(B)  # shares only "<|system|>Agent ": must not evict A
    assert other.index != first.index
    await pool.release(other, B)
    again = await pool.acquire(A + " next turn")
    assert (again.index, again.cached_chars) == (first.index, len(A))


async def test_without_a_good_match_the_least_recently_used_slot_is_reused() -> None:
    pool = _SlotPool(2)
    for prompt in (A, B):
        slot = await pool.acquire(prompt)
        await pool.release(slot, prompt)
    third = await pool.acquire("<|system|>Agent 3 " + "c" * 400)
    assert third.index == 0  # A's slot was used longest ago
