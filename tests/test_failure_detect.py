import os, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es.cluster import HttpTransport
from mini_es.config import build_engine
from mini_es.launcher import LocalCluster
from test_analytics import make_docs
from test_replication import assert_converged, docs_for, replicated
from test_wand import same_topk


def load(cluster, n_shards, n=12):
    docs = [d for s in range(n_shards) for d in docs_for(s, n_shards, n)]
    assert cluster.index_many(docs)[0] == len(docs)
    return docs


# ------------------------------------------------------------------ logic (in-process, instant)
def test_hung_replica_is_dropped_only_after_repeated_timeouts_and_never_waited_on():
    cluster, engines, _, tr = replicated(1, 3)
    load(cluster, 1)
    tr[0][2].hung = True
    cluster.heal()                                           # first timeout: suspected, not yet declared dead
    g = cluster.groups[0]
    assert g.suspect == {2} and g.in_sync == {0, 1, 2}
    before = tr[0][2].calls["replicate"]
    cluster.index({"id": "w1", "title": "write after suspicion", "body": "b"})
    assert tr[0][2].calls["replicate"] == before             # the write never even tried the suspected copy
    assert g.in_sync == {0, 1}, g.in_sync                    # dropped before the ack, so the ack is still safe
    tr[0][2].hung = False
    report = cluster.heal()
    assert "rejoined" in str(report[0]) and g.in_sync == {0, 1, 2} and not g.suspect
    assert_converged(engines[0])


def test_repeated_probe_timeouts_declare_a_replica_dead():
    cluster, _, _, tr = replicated(1, 2)
    tr[0][1].hung = True
    r1 = cluster.heal()
    assert 0 not in r1 and cluster.groups[0].in_sync == {0, 1}      # one timeout is not enough
    r2 = cluster.heal()
    assert "dropped" in str(r2[0]) and cluster.groups[0].in_sync == {0}


def test_hung_primary_fails_over_after_threshold_but_a_hiccup_does_not():
    cluster, _, _, tr = replicated(1, 2)
    docs = load(cluster, 1)
    g = cluster.groups[0]
    tr[0][0].hung = True
    r = cluster.heal()
    assert "waiting" in str(r[0]) and g.primary == 0 and g.term == 0     # not yet
    tr[0][0].hung = False                                                # it was only a hiccup
    cluster.heal()
    assert g.primary == 0 and g.term == 0 and not g.suspect and g.in_sync == {0, 1}
    tr[0][0].hung = True
    cluster.heal()
    r = cluster.heal()                                                   # second consecutive timeout
    assert "failed over to copy 1" in str(r[0]) and g.primary == 1 and g.term == 1
    cluster.index({"id": "after", "title": "new primary", "body": "b"})
    assert len(docs) + 1 == cluster.stats()["live_docs"]


def test_write_to_a_suspected_primary_fails_over_immediately():
    cluster, _, _, tr = replicated(1, 2)
    load(cluster, 1)
    g = cluster.groups[0]
    tr[0][0].hung = True
    cluster.heal()                                           # suspected (one timeout)
    before = tr[0][0].calls["p_index"]
    assert cluster.index({"id": "fast", "title": "no waiting", "body": "b"}) is True
    assert g.primary == 1 and g.term == 1
    assert tr[0][0].calls["p_index"] == before               # the write never went to the hung primary


def test_connection_refused_is_dead_immediately():
    cluster, _, _, tr = replicated(1, 2)
    tr[0][0].down = True
    r = cluster.heal()                                       # no waiting for a second probe
    assert "failed over" in str(r[0]) and cluster.groups[0].primary == 1


def test_reads_skip_suspected_copies_when_others_exist():
    cluster, _, _, tr = replicated(2, 2)
    load(cluster, 2)
    tr[0][0].hung = True
    tr[1][1].hung = True
    cluster.heal()                                           # both suspected, neither dead yet
    for t in (tr[0][0], tr[1][1]):
        t.calls.clear()
    for _ in range(6):
        assert cluster.search("widget", k=5)
        assert cluster.aggregate({"b": {"terms": {"field": "brand"}}})
    assert tr[0][0].calls["query_phase"] == 0 and tr[1][1].calls["query_phase"] == 0
    assert tr[0][0].calls["agg_phase"] == 0 and tr[1][1].calls["agg_phase"] == 0
    assert sorted(cluster.replication_view(cluster.groups[0])["suspect"]) == [0]


def test_election_does_not_wait_on_or_promote_a_hung_copy():
    cluster, engines, _, tr = replicated(1, 3)
    docs = load(cluster, 1)
    g = cluster.groups[0]
    tr[0][1].hung = True
    cluster.heal()                                           # copy 1 suspected
    tr[0][0].down = True                                     # now the primary dies for real
    cluster.heal()
    assert g.primary == 2 and g.term == 1, (g.primary, g.term)
    assert 1 not in g.in_sync
    assert cluster.stats()["live_docs"] == len(docs)
    tr[0][1].hung = False
    tr[0][0].down = False
    cluster.heal()
    assert g.in_sync == {0, 1, 2}
    assert_converged(engines[0])


def test_all_copies_hung_gives_unavailable_not_stale_data():
    cluster, _, _, tr = replicated(1, 2)
    load(cluster, 1)
    for t in tr[0]:
        t.hung = True
    from mini_es.errors import ShardUnavailable
    try:
        cluster.search("widget"); assert False
    except ShardUnavailable:
        pass


# ------------------------------------------------------------------ real processes
def test_real_hung_process_is_detected_in_seconds_not_the_rpc_timeout():
    env = {"MINI_ES_FIELDS": "title,body", "MINI_ES_BUFFER_DOCS": "50",
           "MINI_ES_DOC_VALUES": "price=float,qty=int,brand=keyword,created=date"}
    docs = make_docs(60)
    ref = build_engine(env)
    d = tempfile.mkdtemp()
    try:
        with LocalCluster(1, d, env, replicas=2) as lc:
            cluster = lc.cluster(timeout=30.0, probe_timeout=0.7)       # data calls would wait 30 s
            assert cluster.index_many(docs) == (60, 0)
            for x in docs: ref.index(x)
            probe = HttpTransport(lc.url(0, 0), 30.0, 0.7)
            assert probe.probe() == "up"
            cluster.start_monitor(0.4)
            t0 = time.time()
            lc.pause(0, 0)                                              # SIGSTOP the primary: socket open, no answers
            assert probe.probe() == "timeout"
            while cluster.groups[0].primary != 1 and time.time() - t0 < 15:
                time.sleep(0.1)
            detect = time.time() - t0
            print(f"   hung primary detected and failed over in {detect:.1f} s (data-call timeout is 30 s)")
            assert cluster.groups[0].primary == 1 and cluster.groups[0].term == 1 and detect < 8
            t1 = time.time()
            mine = docs_for(0, 1, 1, prefix="live")[0]
            assert cluster.index(mine) is True
            ref.index(mine)
            assert time.time() - t1 < 3                                 # the write does not wait on the frozen node
            same_topk(cluster.search("widget", k=10), ref.search("widget", k=10))
            lc.resume(0, 0)                                             # it wakes up: it rejoins as a replica
            deadline = time.time() + 15
            while cluster.groups[0].in_sync != {0, 1} and time.time() < deadline:
                time.sleep(0.2)
            assert cluster.groups[0].in_sync == {0, 1} and not cluster.groups[0].suspect
            lc.kill(0, 1)
            probe_dead = HttpTransport(lc.url(0, 1), 30.0, 0.7)
            assert probe_dead.probe() == "down"                         # refused is definite, no timeout needed
            probe.close(); probe_dead.close(); cluster.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
