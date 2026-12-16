"""Private rank buffers and indexed operations for numeric work."""

from array import array
import mmap

from .kernels import PARALLEL_MOVE_MIN


def gather(values, slots):
    return array("d", (values[slot] for slot in slots))


def zeros(size):
    return array("d", [0.0]) * size


def private_doubles(size, huge=False):
    if size >= PARALLEL_MOVE_MIN:
        pages = mmap.mmap(-1, size * 8, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if huge and hasattr(mmap, "MADV_HUGEPAGE"):
            try:
                pages.madvise(mmap.MADV_HUGEPAGE)
            except OSError:
                pass
        return memoryview(pages).cast("d")
    return zeros(size)


def add(values, slots, delta):
    for slot, value in zip(slots, delta):
        values[slot] += value
