"""Pause Python's cyclic GC during allocation bursts (bulk indexing, segment merges).

Indexing creates millions of small, acyclic objects (postings, position lists); the generational
collector keeps re-walking that growing heap for nothing. In an interleaved A/B on 8,000 docs,
pausing it around bulk work took the median from 11.1s to 7.5s (~1.5x; noisy, runs spanned 6.9-11.4s;
with merging off the GC alone was ~4.7x of a much shorter run). Re-entrant and thread-safe: the
collector is re-enabled only when the LAST overlapping pause ends, and only if it was enabled to begin with."""
import gc
import threading
from contextlib import contextmanager

_lock = threading.Lock()
_depth = 0
_was_enabled = False


@contextmanager
def paused():
    global _depth, _was_enabled
    with _lock:
        if _depth == 0:
            _was_enabled = gc.isenabled()
            gc.disable()
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0 and _was_enabled:
                gc.enable()
