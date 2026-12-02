import os
import sys

import pytest

from loadgen.affinity import mask_to_cpus, pin


def test_mask_to_cpus() -> None:
    assert mask_to_cpus(0b1011) == {0, 1, 3}
    assert mask_to_cpus(0x2C00) == {10, 11, 13}


def test_none_mask_is_a_noop_and_bad_masks_raise() -> None:
    pin(0, None)
    with pytest.raises(ValueError, match="positive"):
        pin(0, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="Linux path")
def test_pins_this_process_on_linux() -> None:
    before = os.sched_getaffinity(0)
    first = min(before)
    try:
        pin(0, 1 << first)
        assert os.sched_getaffinity(0) == {first}
    finally:
        os.sched_setaffinity(0, before)
