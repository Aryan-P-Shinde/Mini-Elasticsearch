import json, os, random, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from fastapi.testclient import TestClient
from mini_es import MiniES, simple_analyzer
from mini_es.api import create_app
from mini_es.cluster import Cluster, LocalTransport
from mini_es.config import build_engine
from mini_es.errors import ShardError, ShardUnavailable
from mini_es.launcher import LocalCluster
from mini_es.routing import shard_for
from mini_es.shard import ShardService
from test_analytics import (RICH, SCENARIOS, SCHEMA, assert_same, date_cases, histogram_cases,
                            make_docs, metric_cases, range_cases, terms_cases)
from test_wand import same_topk


# ------------------------------------------------------------------ helpers
def make_engine(**kw):
    kw.setdefault("doc_values", SCHEMA)
    return MiniES(analyzer=simple_analyzer(), boosts={"title": 2.0}, max_buffered_docs=40,
                  merge_factor=99, cache_requests=0, **kw)


def local_cluster(n, **kw):
    engines = [make_engine(**kw) for _ in range(n)]
    return Cluster([LocalTransport(ShardService(e, i, n)) for i, e in enumerate(engines)]), engines


def mutate_both(docs, *targets):
    """Same deletes + updates applied to every target (cluster and/or reference engine)."""
    live = {d["id"]: d for d in docs}
    for i in range(0, len(docs), 9):
        for t in targets: t.delete(i)
        live.pop(i, None)
    for i in range(0, len(docs), 13):
        if i in live:
            nd = {**live[i], "price": 7.0, "brand": "zeta", "qty": 3, "created": "2026-02-02T02:02:02Z"}
            for t in targets: t.index(nd)
            live[i] = nd
    return live


def loaded(n_shards, n_docs=400):
    docs = make_docs(n_docs)
    cluster, engines = local_cluster(n_shards)
    ref = make_engine()
    assert cluster.index_many(docs) == (n_docs, 0)
    for d in docs: ref.index(d)
    mutate_both(docs, cluster, ref)
    return cluster, engines, ref


def same_sorted(a, b):
    assert [h.parts["sort"] for h in a] == [h.parts["sort"] for h in b]
    groups = lambda hs: {k: {h.id for h in hs if tuple(h.parts["sort"]) == k} for k in {tuple(h.parts["sort"]) for h in hs}}
    assert groups(a) == groups(b)


def tmpdir_test(fn):
    def wrapper():
        d = tempfile.mkdtemp()
        try:
            fn(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    wrapper.__name__ = fn.__name__
    return wrapper


# ------------------------------------------------------------------ routing + topology
def test_routing_is_deterministic_uniform_and_stable_across_processes():
    assert shard_for("abc", 7) == shard_for("abc", 7) and shard_for(5, 3) == shard_for("5", 3)
    counts = np.bincount([shard_for(f"doc-{i}", 4) for i in range(8000)], minlength=4)
    assert counts.min() > 1800 and counts.max() < 2200, counts                      # ~2000 each (5 sigma)
    code = ("import sys; sys.path.insert(0, %r); from mini_es.routing import shard_for; "
            "print([shard_for(f'id{i}', 5) for i in range(30)])" % os.path.join(os.path.dirname(__file__), ".."))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONHASHSEED": "random"}).stdout
    assert json.loads(out) == [shard_for(f"id{i}", 5) for i in range(30)]


def test_cluster_refuses_misconfigured_topologies():
    engines = [make_engine() for _ in range(3)]
    svc = [ShardService(e, i, 3) for i, e in enumerate(engines)]
    lt = [LocalTransport(s) for s in svc]
    Cluster(lt)                                                                       # the correct one works
    for bad, fragment in ((list(reversed(lt)), "expected"), (lt[:2], "expected"), ([], "at least one")):
        try:
            Cluster(bad); assert False
        except ValueError as e:
            assert fragment in str(e), (fragment, str(e))
    odd = [make_engine(), make_engine(doc_values={"price": "int"}), make_engine()]
    try:
        Cluster([LocalTransport(ShardService(e, i, 3)) for i, e in enumerate(odd)]); assert False
    except ValueError as e:
        assert "configured differently" in str(e)


# ------------------------------------------------------------------ writes
def test_writes_land_on_exactly_the_routed_shard():
    cluster, engines = local_cluster(4)
    docs = make_docs(200)
    for d in docs[:100]:
        assert cluster.index(d) is True
    assert cluster.index(docs[0]) is False                                           # update, not create
    created, updated = cluster.index_many(docs[100:] + [docs[1]])
    assert (created, updated) == (100, 1)
    for d in docs:
        owner = shard_for(d["id"], 4)
        for i, e in enumerate(engines):
            assert (e.get(d["id"]) is not None) == (i == owner), (d["id"], i)
        assert cluster.get(d["id"])["title"] == d["title"]
    assert sum(e.stats()["live_docs"] for e in engines) == 200 == cluster.stats()["live_docs"]
    assert min(e.stats()["live_docs"] for e in engines) > 30                          # actually spread out
    assert cluster.delete(5) and not cluster.delete(5) and cluster.get(5) is None


def test_bulk_is_all_or_nothing_on_bad_input_across_shards():
    cluster, engines = local_cluster(4)
    cluster.index_many(make_docs(40))
    before = [e.stats()["live_docs"] for e in engines]
    batch = [{**d, "id": 1000 + i} for i, d in enumerate(make_docs(30))]
    batch[17] = {**batch[17], "price": "not a number"}                               # one bad doc, in one shard
    try:
        cluster.index_many(batch); assert False
    except ValueError as e:
        assert "price" in str(e)
    assert [e.stats()["live_docs"] for e in engines] == before                       # NO shard applied anything
    try:
        cluster.index_many([{"title": "no id"}]); assert False
    except ValueError:
        pass


# ------------------------------------------------------------------ search == single node
QUERIES = [
    ("red", {}), ("red big", {}), ("red big", {"operator": "and"}), ('"widget red"', {}),
    ("gre*", {}), ("bl?e", {}), ("slwo~2", {}), ("smal~1 red", {}), ("widget", {}),
    ("fast slow small", {"filters": {"brand": ["acme", "bolt"]}}),
    ("red", {"filters": {"price": {"gte": 50}, "created": {"gte": "2025-03-01"}}}),
]


def test_dfs_search_equals_single_node_scores_and_topk():
    cluster, engines, ref = loaded(4)
    for q, kw in QUERIES:
        for k in (1, 5, 25):
            a, b = cluster.search(q, k=k, **kw), ref.search(q, k=k, **kw)
            same_topk(a, b, (q, k, kw))
            assert all(h.source == ref.get(h.id) for h in a)                         # fetch phase got the right docs
    for q, kw in (("red", {"sort": ["price:asc"]}), ("widget", {"sort": ["brand:asc", "price:desc"]}),
                  ("blue", {"sort": ["created:desc", "_score"], "filters": {"qty": {"lt": 30}}})):
        same_sorted(cluster.search(q, k=1000, **kw), ref.search(q, k=1000, **kw))
    assert {h.id for h in cluster.search(filters={"brand": "acme"}, k=1000)} == \
           {h.id for h in ref.search(filters={"brand": "acme"}, k=1000)}                # filter-only, no scoring
    same_sorted(cluster.search(filters={"price": {"gte": 100}}, sort=["price:asc"], k=1000),
                ref.search(filters={"price": {"gte": 100}}, sort=["price:asc"], k=1000))
    assert len(cluster.search(filters={"brand": "acme"}, k=7)) == 7
    assert cluster.search("red", k=0) == []


def test_without_dfs_scores_drift_with_dfs_they_dont():
    n_shards, per = 4, 60
    buckets = {i: [] for i in range(n_shards)}
    j = 0
    while any(len(b) < per for b in buckets.values()):                               # craft a skew using the router
        s = shard_for(f"d{j}", n_shards)
        if len(buckets[s]) < per:
            buckets[s].append(f"d{j}")
        j += 1
    docs = []
    for s, ids in buckets.items():
        for n, doc_id in enumerate(ids):
            has_alpha = s == 0 or n < 3                  # 'alpha' is everywhere on shard 0, rare on the others
            docs.append({"id": doc_id, "title": "t", "body": ("alpha" if has_alpha else "beta") + " w1 w2"})
    cluster, _ = local_cluster(n_shards)
    cluster.index_many(docs)
    ref = make_engine()
    for d in docs: ref.index(d)
    k = per + 9
    want = ref.search("alpha", k=k)
    assert len(want) == k and len({round(h.score, 9) for h in want}) == 1            # all equal under global stats
    dfs = cluster.search("alpha", k=k)
    assert [round(h.score, 9) for h in dfs] == [round(h.score, 9) for h in want]
    qtf = cluster.search("alpha", k=k, search_type="query_then_fetch")
    assert max(h.score for h in qtf) / min(h.score for h in qtf) > 50               # shard-local idf: wildly different
    top9 = {h.id for h in qtf[:9]}
    assert top9 == {i for s in (1, 2, 3) for i in buckets[s][:3]}                    # rare-on-their-shard docs win unfairly
    try:
        cluster.search("alpha", search_type="nope"); assert False
    except ValueError:
        pass


# ------------------------------------------------------------------ aggregations == single node
def test_aggregations_equal_single_node():
    cluster, _, ref = loaded(4, 300)
    specs = [RICH, metric_cases([])[0][0]] + [c[0] for fn in (terms_cases, histogram_cases, date_cases, range_cases)
                                              for c in fn([])]
    for _, kw, _ in SCENARIOS:
        for spec in specs:
            assert_same(cluster.aggregate(spec, **kw), ref.aggregate(spec, **kw), str(kw))


def test_hll_sketches_merge_exactly_across_shards():
    n, distinct = 15_000, 9_000
    docs = [{"id": i, "title": "x", "body": "y", "user": f"u{i % distinct}"} for i in range(n)]
    cluster, _ = local_cluster(4, doc_values={"user": "keyword"})
    ref = make_engine(doc_values={"user": "keyword"})
    cluster.index_many(docs)
    for d in docs: ref.index(d)
    for thr in (3000, 500):
        spec = {"c": {"cardinality": {"field": "user", "precision_threshold": thr}}}
        got, want = cluster.aggregate(spec)["c"]["value"], ref.aggregate(spec)["c"]["value"]
        assert got == want                                       # register-max merge is exact: same sketch either way
        assert abs(got - distinct) / distinct < 0.07
    small = cluster.aggregate({"c": {"cardinality": {"field": "user"}}}, query="x", filters={"user": ["u1", "u2", "u1"]})
    assert small["c"]["value"] == 2


def test_search_with_aggs_and_error_semantics():
    cluster, _, ref = loaded(3, 200)
    hits, aggs = cluster.search_with_aggs({"b": {"terms": {"field": "brand"}}}, query="red", k=3)
    rh, raggs = ref.search_with_aggs({"b": {"terms": {"field": "brand"}}}, query="red", k=3)
    same_topk(hits, rh); assert_same(aggs, raggs)
    hits, aggs = cluster.search_with_aggs({"c": {"value_count": {"field": "brand"}}}, k=0)
    assert hits == [] and aggs == ref.aggregate({"c": {"value_count": {"field": "brand"}}})
    hits, _ = cluster.search_with_aggs({"c": {"value_count": {"field": "brand"}}}, k=5)
    assert len(hits) == 5                                        # match-all hits
    for fn in (lambda: cluster.aggregate({"x": {"nope": {"field": "price"}}}),
               lambda: cluster.search("red", filters={"nope": 1}),
               lambda: cluster.search("red", vector=[1.0, 2.0]),                 # vectors not enabled on these shards
               lambda: cluster.search(),
               lambda: cluster.search("red", sort=["nope:asc"]),
               lambda: cluster.search_with_aggs({"c": {"value_count": {"field": "brand"}}}, vector=[1.0])):
        try:
            fn(); assert False
        except ValueError as e:                                  # bad INPUT is a ValueError, never a ShardError
            assert not isinstance(e, ShardError)


def test_vector_and_hybrid_search_across_shards():
    rng = np.random.default_rng(0)
    centroids = {t: rng.standard_normal(8) for t in ("alpha", "beta", "gamma")}
    docs = []
    for i in range(240):
        t = ("alpha", "beta", "gamma")[i % 3]
        # a unique body length per doc => BM25 scores are all distinct, so rankings (and therefore RRF)
        # have no ties for the cluster and the single node to break differently
        docs.append({"id": i, "title": f"{t} doc {i}", "body": f"about {t} things " + "pad " * i, "brand": "ab"[i % 2],
                     "vector": (centroids[t] + 0.2 * rng.standard_normal(8)).tolist()})
    cluster, _ = local_cluster(3, vector_dim=8)
    ref = make_engine(vector_dim=8)
    cluster.index_many(docs)
    for d in docs: ref.index(d)
    q = (centroids["beta"] + 0.1 * rng.standard_normal(8)).tolist()
    for kw in ({}, {"filters": {"brand": "a"}}):
        a, b = cluster.search(vector=q, k=8, ef=400, **kw), ref.search(vector=q, k=8, ef=400, **kw)
        assert {h.id for h in a} == {h.id for h in b}                           # per-shard top-k merge == global top-k
        assert all(abs(x.score - y.score) < 1e-5 for x, y in zip(a, b))
    qa = (centroids["alpha"] + 0.1 * rng.standard_normal(8)).tolist()        # near the docs that also match the text
    for kw in ({}, {"filters": {"brand": "b"}}):
        a = cluster.search("alpha", vector=qa, k=10, ef=400, window=40, **kw)
        b = ref.search("alpha", vector=qa, k=10, ef=400, window=40, **kw)
        assert [h.id for h in a] == [h.id for h in b]                           # fusion of the globally merged lists
        assert all(abs(x.score - y.score) < 1e-9 for x, y in zip(a, b))
        text_ref = {h.id: h.score for h in ref.search("alpha", k=240, **kw)}
        vec_ref = {h.id: h.score for h in ref.search(vector=qa, k=240, ef=400, **kw)}
        for h in a:                                                           # each hit carries correct per-retriever scores
            if "bm25" in h.parts:
                assert abs(h.parts["bm25"] - text_ref[h.id]) < 1e-9
            if "vector" in h.parts:
                assert abs(h.parts["vector"] - vec_ref[h.id]) < 1e-5
        assert any("bm25" in h.parts and "vector" in h.parts for h in a)       # docs found by BOTH retrievers exist
    try:
        cluster.search("alpha", vector=[1.0], k=3); assert False
    except ValueError:
        pass


# ------------------------------------------------------------------ failures are loud, never partial
def test_failures_raise_instead_of_returning_partial_results():
    cluster, engines, ref = loaded(4, 300)
    t = cluster.transports
    live = sum(e.stats()["live_docs"] for e in engines)
    victim_ids = [d["id"] for d in make_docs(300) if shard_for(d["id"], 4) == 2 and engines[2].get(d["id"])]
    other_ids = [d["id"] for d in make_docs(300) if shard_for(d["id"], 4) != 2 and engines[0].get(d["id"])]
    t[2].down = True
    for fn in (lambda: cluster.search("red"), lambda: cluster.aggregate({"c": {"value_count": {"field": "price"}}}),
               lambda: cluster.get(victim_ids[0]), lambda: cluster.index({"id": victim_ids[0], "title": "x", "body": "y"}),
               lambda: cluster.terms("body", "r")):
        try:
            fn(); assert False
        except ShardUnavailable as e:
            assert "2" in str(e) or "down" in str(e)
    assert cluster.get(other_ids[0]) is not None                                   # healthy shards still serve their docs
    st = cluster.stats()                                                           # introspection never hides the outage
    assert st["failed_shards"] == [2] and "error" in st["shards"][2]
    assert st["live_docs"] == live - engines[2].stats()["live_docs"]
    before = [e.stats()["live_docs"] for e in engines]
    try:                                                                           # bulk touching the dead shard: nothing applied anywhere
        cluster.index_many([{"id": f"n{i}", "title": "x", "body": "y"} for i in range(60)]); assert False
    except ShardUnavailable:
        pass
    assert [e.stats()["live_docs"] for e in engines] == before
    t[2].down = False
    same_topk(cluster.search("red", k=10), ref.search("red", k=10))                # recovered: nothing was lost

    t[1].fail_next = 1                                                             # a transient blip fails that request only
    try:
        cluster.search("red"); assert False
    except ShardUnavailable:
        pass
    same_topk(cluster.search("red", k=10), ref.search("red", k=10))

    def die_mid_query(method, params):                                             # shard dies AFTER the DFS phase succeeded
        if method == "query_phase":
            t[3].down = True
    t[3].hook = die_mid_query
    try:
        cluster.search("red"); assert False
    except ShardUnavailable:
        pass
    t[3].hook, t[3].down = None, False

    def die_before_fetch(method, params):
        if method == "fetch":
            t[0].down = t[1].down = t[2].down = t[3].down = True
    for tr in t: tr.hook = die_before_fetch
    try:
        cluster.search("red"); assert False
    except ShardUnavailable:
        pass
    for tr in t: tr.hook, tr.down = None, False


def test_doc_deleted_between_query_and_fetch_is_dropped_not_an_error():
    cluster, engines, ref = loaded(3, 200)
    top = cluster.search("red", k=5)
    victim = top[0].id
    owner = cluster.shard_of(victim)

    def delete_before_fetch(method, params):
        if method == "fetch":
            engines[owner].delete(victim)
    cluster.transports[owner].hook = delete_before_fetch
    got = cluster.search("red", k=5)
    cluster.transports[owner].hook = None
    assert victim not in [h.id for h in got] and len(got) == 4
    assert [h.id for h in got] == [h.id for h in top[1:]]


# ------------------------------------------------------------------ admin + persistence
def test_terms_admin_broadcast_and_persistence():
    cluster, engines, ref = loaded(3, 200)
    assert cluster.terms("body", "gr") == ref.terms("body", "gr") and cluster.terms("title", "", 3) == ref.terms("title", "", 3)
    assert cluster.analyze("Red Widgets") == ref.analyze("Red Widgets")
    cluster.flush(); cluster.force_merge(); cluster.clear_caches()
    same_topk(cluster.search("red", k=10), ref.search("red", k=10))
    try:
        cluster.commit(); assert False
    except ValueError as e:
        assert "no data path" in str(e)
    d = tempfile.mkdtemp()
    try:
        paths = [os.path.join(d, f"s{i}") for i in range(3)]
        mk = lambda: [make_engine(path=p) for p in paths]
        engines = mk()
        c = Cluster([LocalTransport(ShardService(e, i, 3)) for i, e in enumerate(engines)])
        c.index_many(make_docs(150))
        c.commit()
        c.index({"id": 9999, "title": "after the commit", "body": "wal only"})     # lives only in shard 0..2's translog
        want = [(h.id, round(h.score, 9)) for h in c.search("red", k=10)]
        engines2 = mk()                                                              # "restart" without closing: crash-style
        c2 = Cluster([LocalTransport(ShardService(e, i, 3)) for i, e in enumerate(engines2)])
        assert [(h.id, round(h.score, 9)) for h in c2.search("red", k=10)] == want
        assert c2.get(9999)["title"] == "after the commit"
        for e in engines + engines2:
            e.close()
        try:                                                                         # data dirs can't be mounted into the wrong slot
            ShardService(make_engine(path=paths[1]), 2, 3); assert False
        except ValueError as e:
            assert "belongs to shard 1/3" in str(e)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_cluster_behind_the_http_api():
    cluster, engines = local_cluster(3)
    with TestClient(create_app(cluster)) as c:
        docs = [{"id": i, "title": f"widget {i % 3}", "body": "gadget", "price": float(10 * (i % 5)),
                 "brand": "ab"[i % 2], "created": f"2025-0{1 + i % 4}-15T12:00:00Z"} for i in range(60)]
        assert c.post("/_bulk", json={"docs": docs}).json() == {"created": 60, "updated": 0}
        assert c.put("/docs/7", json={"title": "widget 1", "body": "updated", "price": 1.0}).json()["result"] == "updated"
        assert c.get("/docs/7").json()["source"]["body"] == "updated" and c.get("/docs/nope").status_code == 404
        assert c.delete("/docs/8").json()["result"] == "deleted"
        r = c.post("/_search", json={"query": "widget", "k": 3, "search_type": "dfs_query_then_fetch",
                                     "aggs": {"b": {"terms": {"field": "brand"}}}}).json()
        assert len(r["hits"]) == 3
        assert sum(b["doc_count"] for b in r["aggregations"]["b"]["buckets"]) == 58   # 59 live docs; doc 7 lost its brand in the PUT
        st = c.get("/_stats").json()
        assert st["num_shards"] == 3 and st["live_docs"] == 59 and c.get("/").json()["docs"] == 59
        assert c.get("/_terms", params={"field": "body", "prefix": "gad"}).json()["terms"] == [{"term": "gadget", "doc_freq": 58}]
        assert c.post("/_search", json={"query": "x", "filters": {"nope": 1}}).status_code == 400
        assert c.post("/_cache/clear").status_code == 200 and c.post("/_flush").status_code == 200
        cluster.transports[1].down = True
        down = c.post("/_search", json={"query": "widget"})
        assert down.status_code == 503 and "shard" in down.json()["error"]
        assert c.get("/_stats").status_code == 200 and c.get("/_stats").json()["failed_shards"] == [1]
        cluster.transports[1].down = False
        assert c.post("/_search", json={"query": "widget"}).status_code == 200


# ------------------------------------------------------------------ real processes over HTTP
def test_real_shard_processes_over_http_with_crash_recovery():
    env = {"MINI_ES_FIELDS": "title,body", "MINI_ES_BOOSTS": "title=2", "MINI_ES_BUFFER_DOCS": "50",
           "MINI_ES_DOC_VALUES": "price=float,qty=int,brand=keyword,created=date"}
    docs = make_docs(150)
    ref = build_engine(env)                                     # same config function the shard processes use
    d = tempfile.mkdtemp()
    try:
        with LocalCluster(3, d, env) as lc:
            cluster = lc.cluster()
            assert cluster.index_many(docs) == (150, 0)
            for x in docs: ref.index(x)

            def check():
                for q, kw in (("red", {}), ("red big", {"operator": "and"}), ("gre*", {}),
                              ("widget", {"filters": {"brand": ["acme", "bolt"]}})):
                    same_topk(cluster.search(q, k=10, **kw), ref.search(q, k=10, **kw), q)
                same_sorted(cluster.search("red", k=1000, sort=["price:asc"]), ref.search("red", k=1000, sort=["price:asc"]))
                assert_same(cluster.aggregate(RICH), ref.aggregate(RICH))
                assert cluster.stats()["live_docs"] == ref.stats()["live_docs"]
            check()                                              # real HTTP == single node

            cluster.commit()
            extra = [{**x, "id": 5000 + x["id"]} for x in make_docs(30, seed=11)]
            cluster.index_many(extra)                            # NOT committed: only in each shard's translog
            for x in extra: ref.index(x)
            check()

            lc.kill(1)                                           # kill -9
            try:
                cluster.search("red"); assert False
            except ShardUnavailable:
                pass
            alive = next(x["id"] for x in docs if cluster.shard_of(x["id"]) == 0)
            assert cluster.get(alive) is not None                # other shards keep serving
            st = cluster.stats()
            assert st["failed_shards"] == [1] and st["live_docs"] < ref.stats()["live_docs"]

            lc.start_shard(1)                                    # same data dir: translog replay brings the 30 docs back
            check()
            lc.restart(2)                                        # graceful stop (commit) + start
            check()
            cluster.close()
        eng = build_engine({**env, "MINI_ES_PATH": os.path.join(d, "shard1")})   # shard 1's data, same config
        try:
            ShardService(eng, 0, 3); assert False                               # ...mounted into slot 0: refused
        except ValueError as e:
            assert "belongs to shard 1/3" in str(e)
        finally:
            eng.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
