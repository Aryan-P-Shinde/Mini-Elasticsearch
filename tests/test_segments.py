import os, sys, shutil, tempfile, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es import MiniES

WORDS = "machine learning systems distributed data search index vector graph query rank".split()


def corpus(n=60, seed=1):
    r = random.Random(seed)
    return [{"id": i, "title": " ".join(r.choices(WORDS, k=3)),
             "body": " ".join(r.choices(WORDS, k=12))} for i in range(n)]


def load(es, docs):
    for d in docs:
        es.index(d)


def same(a, b):
    return [(h.id, round(h.score, 9)) for h in a] == [(h.id, round(h.score, 9)) for h in b]


def test_segmented_matches_single():
    docs = corpus()
    one = MiniES(max_buffered_docs=10_000, merge_factor=99); load(one, docs)
    many = MiniES(max_buffered_docs=7, merge_factor=99); load(many, docs)
    assert len(many.stats()["segments"]) >= 8
    for q, kw in [("machine learning", {}), ("search index", {"operator": "and"}), ('"vector graph"', {})]:
        a, b = one.search(q, k=10, **kw), many.search(q, k=10, **kw)
        assert same(a, b), (q, a, b)


def test_delete_across_segments_and_merge():
    docs = corpus()
    es = MiniES(max_buffered_docs=5, merge_factor=99); load(es, docs)
    for i in range(0, 60, 2):
        es.delete(i)
    before = es.search("data", k=50)
    assert all(h.id % 2 == 1 for h in before)
    es.force_merge()
    st = es.stats()
    assert len(st["segments"]) == 1 and st["segments"][0]["docs"] == 30  # tombstones physically gone
    assert same(before, es.search("data", k=50))


def test_auto_merge_policy():
    es = MiniES(max_buffered_docs=5, merge_factor=4); load(es, corpus())
    assert len(es.stats()["segments"]) < 4


def test_update_across_segments():
    es = MiniES(max_buffered_docs=3, merge_factor=99); load(es, corpus(10))
    es.index({"id": 0, "title": "zzzunique", "body": "zzzunique"})
    assert [h.id for h in es.search("zzzunique")] == [0]
    assert es.get(0)["title"] == "zzzunique"
    assert es.stats()["live_docs"] == 10


def test_persistence_roundtrip():
    d = tempfile.mkdtemp()
    try:
        es = MiniES(path=d, max_buffered_docs=8, merge_factor=99); load(es, corpus())
        es.delete(3); es.commit()
        ref = es.search("machine learning", k=10)
        es2 = MiniES(path=d, max_buffered_docs=8, merge_factor=99)
        assert same(ref, es2.search("machine learning", k=10))
        assert es2.get(3) is None and es2.get(4) is not None
        # delete after reload, commit, reload again
        es2.delete(4); es2.force_merge(); es2.commit()
        es3 = MiniES(path=d)
        assert es3.get(4) is None and es3.stats()["live_docs"] == 58
        # merged-away files were cleaned up
        segfiles = [f for f in os.listdir(d) if f.endswith(".meta.json")]   # one meta per live segment
        assert len(segfiles) == len(es3.stats()["segments"])
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
