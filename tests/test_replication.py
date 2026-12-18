import os, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from fastapi.testclient import TestClient
from mini_es import MiniES, simple_analyzer
from mini_es.api import create_app
from mini_es.cluster import Cluster, HttpTransport, LocalTransport
from mini_es.config import build_engine
from mini_es.errors import HistoryTrimmed, NotEnoughCopies, ShardUnavailable, StaleTerm
from mini_es.launcher import LocalCluster
from mini_es.reindex import reindex
from mini_es.routing import shard_for
from mini_es.shard import ShardService
from test_analytics import RICH, SCHEMA, assert_same, make_docs
from test_wand import same_topk


# ------------------------------------------------------------------ helpers
def make_engine(history_ops=2000, **kw):
    kw.setdefault("doc_values", SCHEMA)
    return MiniES(analyzer=simple_analyzer(), boosts={"title": 2.0}, max_buffered_docs=40,
                  merge_factor=99, cache_requests=0, history_ops=history_ops, **kw)


def replicated(n_shards, copies, min_in_sync=1, **kw):
    engines = [[make_engine(**kw) for _ in range(copies)] for _ in range(n_shards)]
    services = [[ShardService(e, s, n_shards) for e in row] for s, row in enumerate(engines)]
    transports = [[LocalTransport(svc, name=f"s{s}c{c}") for c, svc in enumerate(row)] for s, row in enumerate(services)]
    return Cluster(transports, min_in_sync_copies=min_in_sync), engines, services, transports


def snapshot(e):
    return {i: e.get(i) for i in e.all_ids()}


def assert_converged(row):
    snaps = [snapshot(e) for e in row]
    assert all(s == snaps[0] for s in snaps[1:]), [len(s) for s in snaps]
    st = [e.seq_state() for e in row]
    assert all((s["seq"], s["last_term"]) == (st[0]["seq"], st[0]["last_term"]) for s in st), st


def docs_for(shard, n_shards, count=10, prefix="x"):
    out, i = [], 0
    while len(out) < count:
        doc_id = f"{prefix}{i}"
        i += 1
        if shard_for(doc_id, n_shards) == shard:
            out.append({"id": doc_id, "title": f"widget {doc_id}", "body": "gadget red", "price": float(i % 50), "brand": "ab"[i % 2]})
    return out


# ------------------------------------------------------------------ engine primitives
def test_engine_sequence_numbers_terms_and_history():
    e = make_engine()
    for i in range(3):
        e.index({"id": i, "title": "t", "body": "b"})
    assert e.delete(1) and not e.delete(99)                          # a no-op delete consumes no sequence number
    assert e.seq_state()["seq"] == 4 and e.seq_state()["term"] == 0
    ops = e.ops_since(1)
    assert [(o["seq"], o["op"]) for o in ops] == [(2, "index"), (3, "index"), (4, "delete")]
    assert e.ops_since(4) == [] and e.term_at(0) == 0 and e.term_at(2) == 0
    e.set_primary_term(3)
    e.index({"id": 7, "title": "t", "body": "b"})
    assert e.term_at(5) == 3 and e.term_at(4) == 0 and e.seq_state()["last_term"] == 3
    for bad in (3, 2):
        try:
            e.set_primary_term(bad); assert False
        except StaleTerm:
            pass
    # replica side: in order, idempotent, gaps reported, stale terms refused, newer terms adopted
    r = make_engine()
    all_ops = e.ops_since(0)
    assert r.apply_ops(all_ops) == {"seq": 5, "gap": False}
    assert snapshot(r) == snapshot(e) and r.primary_term == 3 and r.seq_state()["last_term"] == 3
    assert r.apply_ops(all_ops) == {"seq": 5, "gap": False}                  # duplicates skipped
    fresh = make_engine()
    assert fresh.apply_ops([all_ops[3]]) == {"seq": 0, "gap": True}          # seq 4 before 1..3 -> gap, nothing applied
    assert fresh.stats()["live_docs"] == 0
    try:
        r.apply_ops([{"seq": 6, "term": 1, "op": "index", "doc": {"id": 9, "title": "x", "body": "y"}}]); assert False
    except StaleTerm:
        pass
    assert r.apply_ops([{"seq": 6, "term": 4, "op": "delete", "id": 7}]) == {"seq": 6, "gap": False}
    assert r.primary_term == 4 and r.get(7) is None
    big = make_engine(history_ops=0)                                         # the in-memory window (1024 ops) is bounded
    for i in range(1100):
        big.index({"id": i, "title": "t", "body": "b"})
    try:
        big.ops_since(0); assert False
    except HistoryTrimmed:
        pass
    assert len(big.ops_since(1090)) == 10 and big.term_at(10) is None and big.term_at(1100) == 0


def test_engine_history_survives_restart_and_commit_skips_applied_ops():
    d = tempfile.mkdtemp()
    try:
        e = make_engine(path=d, history_ops=50)
        e.set_primary_term(2)
        for i in range(30):
            e.index({"id": i, "title": "t", "body": "b"})
        e.commit()
        for i in range(30, 35):
            e.index({"id": i, "title": "t", "body": "b"})
        assert sum(1 for _ in open(os.path.join(d, "translog.jsonl"))) == 35     # retained tail + new ops
        e2 = make_engine(path=d, history_ops=50)                                  # crash-style reopen
        assert e2.seq_state()["seq"] == 35 and e2.primary_term == 2 and e2.stats()["live_docs"] == 35
        assert e2.stats()["buffer_docs"] == 5          # only the 5 post-commit ops were re-applied
        assert [o["seq"] for o in e2.ops_since(30)] == [31, 32, 33, 34, 35] and e2.term_at(10) == 2
        e2.close(); e.close()
        d2 = tempfile.mkdtemp()                         # history_ops=0: plain WAL behaviour, positions still persist
        try:
            p = make_engine(path=d2, history_ops=0)
            p.set_primary_term(5)
            for i in range(12):
                p.index({"id": i, "title": "t", "body": "b"})
            p.commit()
            assert os.path.getsize(os.path.join(d2, "translog.jsonl")) == 0
            p2 = make_engine(path=d2, history_ops=0)
            st = p2.seq_state()
            assert (st["seq"], st["last_term"], st["term"]) == (12, 5, 5) and p2.stats()["live_docs"] == 12
            p2.reset()
            assert p2.stats()["live_docs"] == 0 and p2.seq_state()["seq"] == 0 and p2.primary_term == 5
            p2.index({"id": "again", "title": "t", "body": "b"})
            assert p2.get("again") and make_engine(path=d2, history_ops=0).get("again")   # usable + durable after reset
        finally:
            shutil.rmtree(d2, ignore_errors=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_export_docs_carries_embeddings():
    e = make_engine(vector_dim=4)
    e.index({"id": 1, "title": "a", "body": "b", "vector": [1, 2, 3, 4], "price": 2.5})
    e.index({"id": 2, "title": "a", "body": "b"})
    docs = {d["id"]: d for d in e.export_docs([1, 2, 3])}
    assert set(docs) == {1, 2} and docs[1]["price"] == 2.5 and "vector" not in docs[2]
    v = np.array(docs[1]["vector"]); assert np.allclose(v, np.array([1, 2, 3, 4]) / np.linalg.norm([1, 2, 3, 4]), atol=1e-6)
    r = make_engine(vector_dim=4)
    r.load_docs(list(docs.values()))
    assert [h.id for h in r.search(vector=[1, 2, 3, 4], k=1)] == [1]


# ------------------------------------------------------------------ replication behaviour
def test_replicated_writes_reach_every_copy_and_reads_balance():
    cluster, engines, services, transports = replicated(2, 3)
    docs = make_docs(200)
    ref = make_engine()
    assert cluster.index_many(docs) == (200, 0)
    for d in docs: ref.index(d)
    for i in range(0, 200, 9):
        cluster.delete(i); ref.delete(i)
    for i in range(0, 200, 13):
        nd = {**docs[i], "price": 7.0, "brand": "zeta"}
        cluster.index(nd); ref.index(nd)
    for row in engines:
        assert_converged(row)
    assert sum(len(snapshot(row[0])) for row in engines) == ref.stats()["live_docs"]
    for q in ("red", "red big", "gre*"):
        for _ in range(6):
            same_topk(cluster.search(q, k=10), ref.search(q, k=10), q)
    for row in transports:
        assert all(t.calls["query_phase"] > 0 for t in row)                # reads rotate over ALL in-sync copies
    assert_same(cluster.aggregate(RICH), ref.aggregate(RICH))
    assert all(len(cluster.replication_view(g)["in_sync"]) == 3 for g in cluster.groups)


def test_replica_outage_is_survived_and_caught_up_from_the_op_log():
    cluster, engines, services, transports = replicated(2, 2)
    cluster.index_many(make_docs(40))
    transports[0][1].down = True
    more = [{**d, "id": 1000 + d["id"]} for d in make_docs(60, seed=5)]
    assert cluster.index_many(more) == (60, 0)                                 # writes keep succeeding
    assert cluster.groups[0].in_sync == {0} and cluster.groups[1].in_sync == {0, 1}
    assert len(cluster.search("red", k=500)) > 0                                # reads keep working
    transports[0][1].down = False
    report = cluster.heal()
    assert "op-log catch-up" in str(report[0]) and transports[0][1].calls["reset"] == 0
    assert cluster.groups[0].in_sync == {0, 1}
    for row in engines:
        assert_converged(row)


def test_primary_failover_keeps_every_acknowledged_write():
    cluster, engines, services, transports = replicated(2, 3)
    docs = make_docs(160)
    ref = make_engine()
    cluster.index_many(docs[:100])
    for d in docs[:100]: ref.index(d)
    transports[0][0].down = True                                               # shard 0's primary dies
    cluster.index_many(docs[100:])                                             # failover happens inside this write
    for d in docs[100:]: ref.index(d)
    g = cluster.groups[0]
    assert g.primary == 1 and g.term == 1 and g.in_sync == {1, 2}
    cluster.delete(3); ref.delete(3)
    nd = {**docs[10], "title": "changed after failover"}
    cluster.index(nd); ref.index(nd)
    for q in ("red", "changed", "widget"):
        same_topk(cluster.search(q, k=30), ref.search(q, k=30), q)             # nothing acknowledged was lost
    assert_same(cluster.aggregate(RICH), ref.aggregate(RICH))
    transports[0][0].down = False                                              # the old primary returns
    report = cluster.heal()
    assert "op-log catch-up" in str(report[0]) and transports[0][0].calls["reset"] == 0
    assert g.in_sync == {0, 1, 2} and g.primary == 1                          # it rejoins as a replica
    for row in engines:
        assert_converged(row)


def test_a_diverged_old_primary_is_rebuilt_not_trusted():
    for ghosts in (1, 2):                                                      # same position/diff history, then ahead
        cluster, engines, services, transports = replicated(1, 2)
        cluster.index_many(make_docs(20))
        g = cluster.groups[0]
        for k in range(ghosts):                                                # primary applies ops that were never acked
            services[0][0].p_index({"id": f"ghost{k}", "title": "unacked", "body": "never acknowledged"}, term=g.term)
        transports[0][0].down = True
        cluster.index({"id": "after", "title": "after failover", "body": "ok"})
        assert g.primary == 1 and cluster.get("ghost0") is None
        transports[0][0].down = False
        report = cluster.heal()
        assert "full copy" in str(report[0]) and transports[0][0].calls["reset"] == 1, report
        assert_converged(engines[0])
        assert engines[0][0].get("ghost0") is None and engines[0][0].get("after") is not None
        assert g.in_sync == {0, 1}


def test_a_stale_copy_is_never_promoted():
    cluster, engines, services, transports = replicated(1, 2)
    cluster.index_many(make_docs(10))
    transports[0][1].down = True
    cluster.index_many([{**d, "id": 100 + d["id"]} for d in make_docs(10, seed=2)])      # acked; replica is now stale
    assert cluster.groups[0].in_sync == {0}
    transports[0][0].down = True                                                # now the primary dies...
    transports[0][1].down = False                                               # ...and the stale replica is the only copy left
    for fn in (lambda: cluster.index({"id": "new", "title": "x", "body": "y"}), lambda: cluster.search("red"),
               lambda: cluster.get(100)):
        try:
            fn(); assert False
        except ShardUnavailable as e:
            assert "in-sync" in str(e) or "no copy" in str(e)
    assert cluster.groups[0].primary == 0                                        # the stale copy was NOT promoted
    assert engines[0][1].get(100) is None                                        # (it lacks acknowledged data)
    transports[0][0].down = False                                                # the real primary returns
    report = cluster.heal()
    assert cluster.groups[0].in_sync == {0, 1}, report
    assert cluster.get(100) is not None and cluster.index({"id": "new", "title": "x", "body": "y"}) is True
    assert_converged(engines[0])


def test_min_in_sync_copies():
    cluster, engines, services, transports = replicated(1, 2, min_in_sync=2)
    transports[0][1].down = True
    try:                                                                         # applied on the primary, then reported
        cluster.index({"id": "a", "title": "x", "body": "y"}); assert False
    except NotEnoughCopies:
        pass
    assert engines[0][0].get("a") is not None
    try:                                                                         # from now on refused BEFORE applying
        cluster.index({"id": "b", "title": "x", "body": "y"}); assert False
    except NotEnoughCopies:
        pass
    assert engines[0][0].get("b") is None
    transports[0][1].down = False
    cluster.heal()
    assert cluster.index({"id": "c", "title": "x", "body": "y"}) is True
    assert_converged(engines[0])


def test_full_copy_recovery_when_the_log_no_longer_reaches_back():
    cluster, engines, services, transports = replicated(1, 2, history_ops=0, vector_dim=4)
    rng = np.random.default_rng(0)
    transports[0][1].down = True
    docs = [{"id": i, "title": f"t{i}", "body": "common", "price": float(i % 90), "qty": i % 7, "brand": "ab"[i % 2],
             **({"vector": rng.standard_normal(4).tolist()} if i % 40 == 0 else {})} for i in range(1200)]
    for b in range(0, 1200, 200):
        cluster.index_many(docs[b:b + 200])                                      # 1200 ops > the 1024-op window
    transports[0][1].down = False
    report = cluster.heal()
    assert "full copy" in str(report[0]) and transports[0][1].calls["reset"] == 1
    a, b = engines[0]
    assert a.stats()["live_docs"] == b.stats()["live_docs"] == 1200 and a.seq_state()["seq"] == b.seq_state()["seq"]
    da = {d["id"]: d for d in a.export_docs(a.all_ids())}
    db = {d["id"]: d for d in b.export_docs(b.all_ids())}
    assert set(da) == set(db)
    for i, d in da.items():
        assert {k: v for k, v in d.items() if k != "vector"} == {k: v for k, v in db[i].items() if k != "vector"}
        assert ("vector" in d) == ("vector" in db[i])
        if "vector" in d:
            assert np.allclose(d["vector"], db[i]["vector"], atol=1e-6)
    spec = {"b": {"terms": {"field": "brand"}, "aggs": {"a": {"avg": {"field": "price"}}}}, "h": {"histogram": {"field": "qty", "interval": 2}}}
    assert_same(a.aggregate(spec), b.aggregate(spec))
    q = docs[40]["vector"]
    assert [h.id for h in a.search(vector=q, k=5, ef=200)] == [h.id for h in b.search(vector=q, k=5, ef=200)]
    cluster.index({"id": "next", "title": "post recovery", "body": "ok"})       # and it keeps replicating afterwards
    assert_converged(engines[0])


def test_term_fencing_rejects_a_deposed_primary():
    cluster, engines, services, transports = replicated(1, 2)
    cluster.index_many(make_docs(5))
    transports[0][0].down = True
    cluster.index({"id": "x", "title": "t", "body": "b"})                        # copy 1 is promoted at term 1
    assert cluster.groups[0].term == 1
    doc = {"id": "late", "title": "t", "body": "b"}
    try:
        services[0][1].p_index(doc, term=0); assert False                      # a write from the old regime
    except StaleTerm:
        pass
    try:
        services[0][1].replicate([{"seq": 99, "term": 0, "op": "index", "doc": doc}]); assert False
    except StaleTerm:
        pass
    try:
        services[0][1].promote(1); assert False                                # terms only move forward
    except StaleTerm:
        pass
    assert engines[0][1].get("late") is None


def test_coordinator_is_stateless_and_rediscovers_roles():
    cluster, engines, services, transports = replicated(2, 2)
    cluster.index_many(make_docs(40))
    direct = [docs_for(s, 2, 5, prefix=f"c{s}-") for s in range(2)]
    for s in range(2):                                                          # the coordinator "crashes" mid fan-out:
        for d in direct[s]:                                                     # primaries applied, replicas never got them
            services[s][0].p_index(d, term=cluster.groups[s].term)
    cluster2 = Cluster(transports)                                              # a brand-new coordinator
    for s in range(2):
        assert cluster2.groups[s].primary == 0 and cluster2.groups[s].in_sync == {0, 1}   # it resynced the lagging replicas
        assert all(cluster2.get(d["id"]) is not None for d in direct[s])
    for row in engines:
        assert_converged(row)
    transports[0][0].down = True
    cluster2.index({"id": "trigger-failover-0", "title": "t", "body": "b"} if shard_for("trigger-failover-0", 2) == 0
                   else docs_for(0, 2, 1, prefix="f")[0])
    assert cluster2.groups[0].primary == 1 and cluster2.groups[0].term == 1
    cluster3 = Cluster(transports)                                              # restart again, old primary still down
    assert cluster3.groups[0].primary == 1 and cluster3.groups[0].term == 1 and cluster3.groups[0].in_sync == {1}
    transports[0][0].down = False
    assert "rejoined" in str(cluster3.heal()[0])
    for row in engines:
        assert_converged(row)


def test_monitor_heals_in_the_background():
    cluster, engines, services, transports = replicated(1, 2)
    cluster.index_many(make_docs(10))
    transports[0][1].down = True
    cluster.index_many([{**d, "id": 100 + d["id"]} for d in make_docs(10, seed=3)])
    assert cluster.groups[0].in_sync == {0}
    transports[0][1].down = False
    cluster.start_monitor(0.05)
    try:
        deadline = time.time() + 5
        while cluster.groups[0].in_sync != {0, 1} and time.time() < deadline:
            time.sleep(0.05)
        assert cluster.groups[0].in_sync == {0, 1}
    finally:
        cluster.stop_monitor()
    assert_converged(engines[0])


def test_replication_state_is_visible_and_healable_through_the_api():
    cluster, engines, services, transports = replicated(2, 2)
    with TestClient(create_app(cluster)) as c:
        docs = [{"id": f"d{i}", "title": f"widget {i % 3}", "body": "gadget", "price": float(i % 10), "brand": "ab"[i % 2]} for i in range(60)]
        assert c.post("/_bulk", json={"docs": docs}).json()["created"] == 60
        transports[0][0].down = True
        assert c.post("/_search", json={"query": "widget", "k": 5}).status_code == 200      # replica answers
        mine = docs_for(0, 2, 1, prefix="api")[0]
        assert c.put(f"/docs/{mine['id']}", json={k: v for k, v in mine.items() if k != "id"}).json()["result"] == "created"
        rep = c.get("/_stats").json()["shards"][0]["replication"]
        assert rep["primary"] == 1 and rep["in_sync"] == [1] and rep["term"] == 1 and rep["recent_events"]
        transports[0][0].down = False
        healed = c.post("/_cluster/heal").json()
        assert "0" in healed and "rejoined" in str(healed["0"])
        assert c.get("/_stats").json()["shards"][0]["replication"]["in_sync"] == [0, 1]
        assert c.get(f"/docs/{mine['id']}").status_code == 200
    with TestClient(create_app(MiniES())) as single:
        assert single.post("/_cluster/heal").status_code == 400


def test_reindex_changes_the_shard_count():
    docs = make_docs(240)
    rng = np.random.default_rng(1)
    for i, d in enumerate(docs):
        if i % 5 == 0:
            d["vector"] = rng.standard_normal(4).tolist()
    mk = lambda n: replicated(n, 1, vector_dim=4)[0]
    old, new = mk(3), mk(5)
    old.index_many(docs)
    for i in range(0, 240, 11): old.delete(i)
    assert reindex(old, new) == old.stats()["live_docs"] == new.stats()["live_docs"]
    assert [s["live_docs"] for s in new.stats()["shards"]] != [s["live_docs"] for s in old.stats()["shards"]]
    for q, kw in (("red", {}), ("red big", {"operator": "and"}), ("widget", {"filters": {"brand": "acme"}})):
        same_topk(new.search(q, k=15, **kw), old.search(q, k=15, **kw), q)
    assert_same(new.aggregate(RICH), old.aggregate(RICH))
    probe = next(d for i, d in enumerate(docs) if i % 5 == 0 and i % 11 != 0)
    assert [h.id for h in new.search(vector=probe["vector"], k=3, ef=300)] == \
           [h.id for h in old.search(vector=probe["vector"], k=3, ef=300)]
    assert all(new.get(d["id"]) is not None for d in docs if d["id"] % 11 != 0)       # ids re-routed correctly
    single = make_engine(vector_dim=4)
    assert reindex(old, single) == old.stats()["live_docs"]                           # also down to one node
    same_topk(single.search("red", k=15), old.search("red", k=15))


# ------------------------------------------------------------------ real processes
def test_real_replicated_cluster_failover_and_heal():
    env = {"MINI_ES_FIELDS": "title,body", "MINI_ES_BOOSTS": "title=2", "MINI_ES_BUFFER_DOCS": "50",
           "MINI_ES_DOC_VALUES": "price=float,qty=int,brand=keyword,created=date"}
    docs = make_docs(120)
    ref = build_engine(env)
    d = tempfile.mkdtemp()
    try:
        with LocalCluster(2, d, env, replicas=2) as lc:
            cluster = lc.cluster()
            assert cluster.index_many(docs) == (120, 0)
            for x in docs: ref.index(x)
            cluster.commit()
            for q in ("red", "red big"):
                same_topk(cluster.search(q, k=10), ref.search(q, k=10), q)

            lc.kill(0, 0)                                                         # kill -9 shard 0's primary
            mine = docs_for(0, 2, 1, prefix="live")[0]
            t0 = time.time()
            assert cluster.index(mine) is True                                    # write: fails over, then succeeds
            took = (time.time() - t0) * 1000
            print(f"   failover + first write after kill -9: {took:.0f} ms")
            ref.index(mine)
            assert cluster.groups[0].primary == 1 and cluster.groups[0].term == 1
            for q in ("red", "live"):
                same_topk(cluster.search(q, k=10), ref.search(q, k=10), q)        # reads are served by survivors
            assert_same(cluster.aggregate(RICH), ref.aggregate(RICH))

            lc.start_shard(0, 0)                                                  # the old primary comes back
            report = cluster.heal()
            assert "rejoined" in str(report[0]), report
            assert cluster.groups[0].in_sync == {0, 1}
            states = []
            for c in range(2):
                t = HttpTransport(lc.url(0, c))
                states.append((set(t.call("all_ids")["ids"]), t.call("replica_state")["seq"]))
                t.close()
            assert states[0] == states[1]                                         # both copies hold the same docs at the same position
            cluster.index({**mine, "title": "second write"})                     # replicated to BOTH copies again
            ref.index({**mine, "title": "second write"})
            same_topk(cluster.search("second", k=5), ref.search("second", k=5))
            for c in range(2):                                                    # whichever copy serves it, same answer
                assert cluster.groups[0].in_sync == {0, 1}
                same_topk(cluster.search("second", k=5), ref.search("second", k=5))
            assert cluster.stats()["live_docs"] == ref.stats()["live_docs"]
            cluster.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
