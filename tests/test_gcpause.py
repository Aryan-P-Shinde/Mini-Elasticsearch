import gc, os, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es import MiniES, gcpause


def test_pause_is_reentrant_threadsafe_and_restores_state():
    assert gc.isenabled()
    with gcpause.paused():
        assert not gc.isenabled()
        with gcpause.paused():
            assert not gc.isenabled()
        assert not gc.isenabled()                       # inner exit must not re-enable
    assert gc.isenabled()
    started, release, seen = threading.Event(), threading.Event(), []

    def other():
        with gcpause.paused():
            started.set(); release.wait(5)
    th = threading.Thread(target=other); th.start(); started.wait(5)
    with gcpause.paused():
        pass                                            # overlapping pause on this thread ends first...
    assert not gc.isenabled()                           # ...but the other thread still holds the pause
    release.set(); th.join()
    assert gc.isenabled()
    gc.disable()                                        # if GC was already off, it stays off afterwards
    try:
        with gcpause.paused():
            pass
        assert not gc.isenabled()
    finally:
        gc.enable()
    try:                                                # exceptions can't leave the collector disabled
        with gcpause.paused():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert gc.isenabled()


def test_bulk_paths_restore_gc_even_when_they_fail():
    es = MiniES(max_buffered_docs=20, merge_factor=3)
    es.index_many([{"id": i, "title": "a", "body": "b"} for i in range(100)])      # triggers flushes + merges
    assert gc.isenabled() and es.stats()["live_docs"] == 100
    try:
        es.index_many([{"id": 1000, "title": "a", "body": "b"}, {"title": "no id"}]); assert False
    except ValueError:
        pass
    assert gc.isenabled() and es.stats()["live_docs"] == 100


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
