import os, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from mini_es.hnsw import HNSW


def build(n=2000, dim=32, metric="cosine", seed=0, **kw):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    h = HNSW(dim, metric=metric, **kw)
    for i in range(n):
        h.add(f"d{i}", X[i])
    return h, X, rng


def recall(h, rng, nq=50, k=10, ef=64):
    hit = 0
    for _ in range(nq):
        q = rng.standard_normal(h.dim).astype(np.float32)
        truth = {i for i, _ in h.exact_search(q, k)}
        got = {i for i, _ in h.search(q, k, ef=ef)}
        hit += len(truth & got)
    return hit / (nq * k)


def test_recall_cosine():
    h, _, rng = build(metric="cosine", M=12, ef_construction=100)
    r = recall(h, rng)
    print(f"   cosine recall@10 = {r:.3f}")
    assert r > 0.90, r


def test_recall_l2():
    h, _, rng = build(metric="l2", M=12, ef_construction=100)
    r = recall(h, rng)
    print(f"   l2 recall@10 = {r:.3f}")
    assert r > 0.90, r


def test_self_query_and_order():
    h, X, _ = build(n=500)
    res = h.search(X[42], k=5, ef=50)
    assert res[0][0] == "d42" and abs(res[0][1] - 1.0) < 1e-4
    assert [s for _, s in res] == sorted((s for _, s in res), reverse=True)


def test_degree_bounds():
    h, _, _ = build(n=800, M=8, ef_construction=50)
    for node in range(h.n):
        for layer, nb in enumerate(h.graph[node]):
            assert len(nb) <= (h.M0 if layer == 0 else h.M)
            assert node not in nb and len(set(nb)) == len(nb)


def test_delete_update():
    h, X, _ = build(n=500)
    assert h.delete("d42") and not h.delete("d42")
    assert all(i != "d42" for i, _ in h.search(X[42], k=10, ef=50))
    h.add("d7", X[42])                       # update d7 to d42's vector
    assert h.search(X[42], k=1)[0][0] == "d7"
    assert len(h.id2node) == 499


def test_save_load():
    h, X, _ = build(n=400)
    h.delete("d3")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "v.npz")
        h.save(p)
        h2 = HNSW.load(p)
    q = X[10]
    assert h.search(q, 10) == h2.search(q, 10)
    assert "d3" not in {i for i, _ in h2.search(X[3], 10)}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
