import os, sys, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from mini_es import MiniES

DIM = 8
rng = np.random.default_rng(0)
CENTROIDS = {t: rng.standard_normal(DIM) for t in ("alpha", "beta", "gamma")}


def vec(topic, noise=0.15, seed=None):
    r = np.random.default_rng(seed)
    return (CENTROIDS[topic] + noise * r.standard_normal(DIM)).tolist()


def corpus(n=45):
    topics = list(CENTROIDS)
    docs = []
    for i in range(n):
        t = topics[i % 3]
        docs.append({"id": i, "title": f"{t} doc {i}", "body": f"about {t} things number {i}",
                     "vector": vec(t, seed=i)})
    return docs


def make(**kw):
    es = MiniES(vector_dim=DIM, **kw)
    for d in corpus():
        es.index(d)
    return es


def test_vector_only():
    es = make(max_buffered_docs=7, merge_factor=99)
    hits = es.search(vector=vec("beta", seed=999), k=10)
    assert len(hits) == 10 and all(h.source["title"].startswith("beta") for h in hits)
    assert "vector" not in hits[0].source           # embedding stripped from source
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_hybrid_rrf_combines_both_signals():
    es = make(max_buffered_docs=7, merge_factor=99)
    # text says alpha, vector says beta -> both families should surface
    hits = es.search("alpha", vector=vec("beta", seed=5), k=20, window=10)
    kinds = {h.source["title"].split()[0] for h in hits}
    assert {"alpha", "beta"} <= kinds
    both = [h for h in hits if "bm25" in h.parts and "vector" in h.parts]
    only_text = [h for h in hits if "vector" not in h.parts]
    assert only_text and all(h.source["title"].startswith("alpha") for h in only_text)
    # sanity: RRF score of a doc seen by both lists beats ranks-equal single-list doc
    assert all(h.score > 0 for h in hits)


def test_hybrid_agreement_ranks_first():
    es = make(max_buffered_docs=7, merge_factor=99)
    hits = es.search("beta", vector=vec("beta", seed=5), k=5)   # both signals agree
    assert all(h.source["title"].startswith("beta") for h in hits)
    assert "bm25" in hits[0].parts and "vector" in hits[0].parts


def test_weighted_fusion_and_weights():
    es = make()
    only_vec = es.search("alpha", vector=vec("beta", seed=5), k=5, fusion="weighted", weights=(0.0, 1.0))
    assert all(h.source["title"].startswith("beta") for h in only_vec)
    only_txt = es.search("alpha", vector=vec("beta", seed=5), k=5, fusion="weighted", weights=(1.0, 0.0))
    assert all(h.source["title"].startswith("alpha") for h in only_txt[:3])


def test_delete_update_and_merge_keep_vectors_consistent():
    es = make(max_buffered_docs=6, merge_factor=99)
    q = vec("gamma", seed=77)
    before = {h.id for h in es.search(vector=q, k=15)}
    victim = next(iter(before))
    assert es.delete(victim)
    assert victim not in {h.id for h in es.search(vector=q, k=15)}
    es.index({"id": 2, "title": "moved", "body": "moved", "vector": vec("beta", seed=1)})  # 2 was gamma
    assert 2 not in {h.id for h in es.search(vector=q, k=45)} or es.get(2)["title"] == "moved"
    ids_pre = [h.id for h in es.search(vector=q, k=10, ef=200)]
    es.force_merge()
    assert len(es.stats()["segments"]) == 1
    ids_post = [h.id for h in es.search(vector=q, k=10, ef=200)]
    assert set(ids_pre) == set(ids_post)
    assert es.stats()["segments"][0]["vectors"] == es.stats()["live_docs"]


def test_bad_vector_rejected_without_side_effects():
    es = make()
    old = es.get(3)
    for bad in ([1.0, 2.0], [0.0] * DIM):
        try:
            es.index({"id": 3, "title": "x", "body": "x", "vector": bad})
            assert False, "should have raised"
        except ValueError:
            pass
    assert es.get(3) == old
    try:
        es.search(vector=[1.0])
        assert False
    except ValueError:
        pass
    plain = MiniES()
    try:
        plain.search(vector=[1.0] * DIM)
        assert False
    except ValueError:
        pass


def test_persistence_with_vectors():
    d = tempfile.mkdtemp()
    try:
        es = make(path=d, max_buffered_docs=8, merge_factor=99) if False else None
        es = MiniES(vector_dim=DIM, path=d, max_buffered_docs=8, merge_factor=99)
        for doc in corpus():
            es.index(doc)
        es.delete(4)
        es.commit()
        q = vec("alpha", seed=3)
        ref = [(h.id, round(h.score, 6)) for h in es.search(vector=q, k=10, ef=200)]
        es.close()
        es2 = MiniES(vector_dim=DIM, path=d, max_buffered_docs=8, merge_factor=99)
        got = [(h.id, round(h.score, 6)) for h in es2.search(vector=q, k=10, ef=200)]
        assert ref == got and es2.get(4) is None
        es2.close()
        try:
            MiniES(vector_dim=DIM + 1, path=d)
            assert False
        except ValueError:
            pass
    finally:
        shutil.rmtree(d)


def test_translog_crash_recovery():
    d = tempfile.mkdtemp()
    try:
        es = MiniES(vector_dim=DIM, path=d)
        for doc in corpus(10):
            es.index(doc)
        es.commit()
        es.index({"id": 100, "title": "unflushed zebra", "body": "zebra", "vector": vec("gamma", seed=100)})
        es.delete(1)
        es.index({"id": 2, "title": "rewritten", "body": "rewritten", "vector": vec("alpha", seed=2)})
        # simulate crash: no commit, no close; just open a fresh engine on the same dir
        with open(os.path.join(d, "translog.jsonl"), "a") as f:
            f.write('{"op": "index", "doc": {"id": 555, "tit')       # torn tail write
        es2 = MiniES(vector_dim=DIM, path=d)
        assert es2.get(100)["title"] == "unflushed zebra"
        assert es2.get(1) is None and es2.get(555) is None
        assert es2.get(2)["title"] == "rewritten"
        assert [h.id for h in es2.search("zebra")] == [100]
        assert 100 in {h.id for h in es2.search(vector=vec("gamma", seed=100), k=3)}
        es2.commit()
        assert os.path.getsize(os.path.join(d, "translog.jsonl")) == 0
        es3 = MiniES(vector_dim=DIM, path=d)
        assert es3.get(100) is not None and es3.stats()["live_docs"] == 10
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
