import os, random, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es.cluster import Cluster, LocalTransport
from mini_es.errors import NotLeader, ShardError, ShardUnavailable
from mini_es.ha import Coordinator
from mini_es.raft import SimNet
from mini_es.shard import ShardService
from test_raft import Clock
from test_replication import assert_converged, docs_for, make_engine


class HA:
    """Several coordinators (raft over an in-process network, fake clock) in front of shared in-process shard copies.
    Every coordinator has its OWN transports to the copies, so a partition between one coordinator and the shards
    can be simulated separately from a copy being down for everybody."""

    def __init__(self, n_coord=3, n_shards=1, copies=3, seed=0, persist=False, min_in_sync=1):
        self.clock, self.net, self.rng = Clock(), SimNet(), random.Random(seed)
        self.n_shards, self.seed, self.min_in_sync = n_shards, seed, min_in_sync
        self.engines = [[make_engine() for _ in range(copies)] for _ in range(n_shards)]
        self.services = [[ShardService(e, s, n_shards) for e in row] for s, row in enumerate(self.engines)]
        self.ids = [f"c{i}" for i in range(n_coord)]
        self.urls = {c: f"http://{c}" for c in self.ids}
        self.dir = tempfile.mkdtemp() if persist else None
        self.tr, self.coords = {}, {}
        for c in self.ids:
            self._make(c)

    def _make(self, c):
        self.tr[c] = [[LocalTransport(svc, name=f"{c}:s{s}c{k}") for k, svc in enumerate(row)]
                      for s, row in enumerate(self.services)]
        co = Coordinator(c, self.urls, self.tr[c], raft_path=os.path.join(self.dir, f"{c}.json") if self.dir else None,
                         election_timeout=(1.0, 2.0), heartbeat=0.3,
                         cluster_kwargs={"min_in_sync_copies": self.min_in_sync},
                         peer_transports={p: self.net.transport(c, p) for p in self.ids if p != c},
                         clock=self.clock, threaded=False, seed=hash((self.seed, c)) & 0xFFFF, snapshot_every=20)
        self.coords[c] = co
        self.net.nodes[c] = co.raft

    def crash(self, c):
        self.net.down.add(c)
        self.coords[c].cluster.deactivate()

    def restart(self, c):
        self.net.down.discard(c)
        self._make(c)

    def set_down(self, shard, copy, down=True):
        for c in self.ids:
            self.tr[c][shard][copy].down = down

    def step(self, dt=0.05):
        self.clock.t += dt
        order = [c for c in self.ids if c not in self.net.down]
        self.rng.shuffle(order)
        for c in order:
            self.coords[c].raft.tick(self.clock.t)
            self.coords[c].supervise()

    def run(self, secs, dt=0.05):
        for _ in range(int(secs / dt)):
            self.step(dt)

    def leader(self):
        ls = [c for c in self.ids if c not in self.net.down and self.coords[c].raft.is_ready_leader()
              and self.coords[c].cluster.active]
        return ls[0] if len(ls) == 1 else None

    def wait_leader(self, secs=20):
        for _ in range(int(secs / 0.05)):
            self.step()
            if self.leader():
                return self.coords[self.leader()]
        raise AssertionError("no active leader")

    def close(self):
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)


def test_only_the_leader_acts_and_cluster_state_is_replicated():
    h = HA()
    L = h.wait_leader()
    followers = [h.coords[c] for c in h.ids if h.coords[c] is not L]
    assert L.cluster.active and not any(f.cluster.active for f in followers)
    docs = docs_for(0, 1, 8)
    assert L.cluster.index_many(docs) == (8, 0)
    for f in followers:
        try:
            f.cluster.index({"id": "nope", "title": "t", "body": "b"}); assert False
        except NotLeader as e:
            assert e.leader == h.urls[L.id]                                 # tells the client where to go
        try:
            f.cluster.search("widget"); assert False
        except NotLeader:
            pass
    h.run(1)
    for c in h.coords.values():                                             # every coordinator holds the same state
        assert c.meta.groups["0"] == {"primary": 0, "term": 0, "in_sync": [0, 1, 2]}
    assert_converged(h.engines[0])
    assert L.status()["serving"] and not followers[0].status()["serving"]


def test_leader_crash_new_coordinator_continues_from_committed_state():
    h = HA()
    L = h.wait_leader()
    L.cluster.index_many(docs_for(0, 1, 10))
    h.set_down(0, 0)                                                        # shard primary dies; leader fails over
    L.cluster.heal()
    g = L.cluster.groups[0]
    assert g.primary == 1 and g.term == 1
    h.crash(L.id)
    L2 = h.wait_leader()
    assert L2 is not L
    g2 = L2.cluster.groups[0]
    assert (g2.primary, g2.term) == (1, 1)                                  # adopted, not re-derived
    assert len(L2.cluster.search("widget", k=20)) == 10
    L2.cluster.index_many(docs_for(0, 1, 5, prefix="more"))
    h.set_down(0, 0, False)
    L2.cluster.heal()
    assert g2.in_sync == {0, 1, 2}
    assert_converged(h.engines[0])
    assert len(L2.cluster.search("widget", k=50)) == 15


def test_a_copy_dropped_from_the_in_sync_set_is_never_promoted_after_a_coordinator_change():
    h = HA()
    L = h.wait_leader()
    L.cluster.index_many(docs_for(0, 1, 5))
    h.set_down(0, 2)
    w1 = {"id": "W1", "title": "widget acknowledged write", "body": "only on copies 0 and 1"}
    assert L.cluster.index(w1) is True                                      # acknowledged without copy 2
    assert L.cluster.groups[0].in_sync == {0, 1}
    assert L.meta.groups["0"]["in_sync"] == [0, 1]                          # ...and that was committed before the ack
    h.crash(L.id)
    h.set_down(0, 0); h.set_down(0, 1); h.set_down(0, 2, False)            # only the stale copy is left
    L2 = h.wait_leader()
    L2.cluster.heal()
    assert L2.cluster.groups[0].primary != 2
    try:
        L2.cluster.get("W1"); assert False, "must be unavailable, not stale"
    except ShardUnavailable:
        pass
    # the same situation WITHOUT consensus: a coordinator that rediscovers from the copies promotes the stale one
    trs = [LocalTransport(svc, name=f"naive{k}") for k, svc in enumerate(h.services[0])]
    trs[0].down = trs[1].down = True
    naive = Cluster([trs])
    assert naive.groups[0].primary == 2 and naive.get("W1") is None         # silently lost an acknowledged write
    naive.close()
    h.set_down(0, 0, False); h.set_down(0, 1, False)                       # the real copies come back
    L2.cluster.heal()
    assert L2.cluster.get("W1")["title"] == "widget acknowledged write"
    assert L2.cluster.groups[0].in_sync == {0, 1, 2} or L2.cluster.groups[0].in_sync == {0, 1}
    h.run(0.1); L2.cluster.heal()
    assert L2.cluster.groups[0].in_sync == {0, 1, 2}
    assert_converged(h.engines[0])


def test_partitioned_old_leader_stops_serving_and_acking_once_its_lease_is_gone():
    h = HA()
    L = h.wait_leader()
    L.cluster.index_many(docs_for(0, 1, 4))
    h.net.isolate(L.id)                                                     # raft partition; its shard links stay up
    h.run(0.7)                                                              # > 0.6 * election_timeout_min
    for op in (lambda: L.cluster.index({"id": "late", "title": "t", "body": "b"}),
               lambda: L.cluster.search("widget"), lambda: L.cluster.get("x0")):
        try:
            op(); assert False
        except NotLeader:
            pass
    h.run(6)
    L2 = h.wait_leader()
    assert L2 is not L and not L.cluster.active
    L2.cluster.index_many(docs_for(0, 1, 3, prefix="new"))
    h.net.heal(); h.run(5)
    try:
        L.cluster.index({"id": "x", "title": "t", "body": "b"}); assert False
    except NotLeader as e:
        assert e.leader == h.urls[h.leader() and L2.id]
    assert len(L2.cluster.search("widget", k=50)) == 7
    assert_converged(h.engines[0])


def test_a_shrink_that_cannot_be_committed_is_never_acknowledged():
    h = HA()
    L = h.wait_leader()
    L.cluster.index_many(docs_for(0, 1, 3))
    h.run(0.5)                                                              # followers learn the committed state
    h.net.isolate(L.id)                                                     # lease still valid for a moment (no clock tick)
    h.set_down(0, 2)
    try:
        L.cluster.index({"id": "unsafe", "title": "t", "body": "b"}); assert False, "must not be acknowledged"
    except NotLeader:
        pass                                                                # dropping copy 2 could not be made durable
    others = [h.coords[c] for c in h.ids if c != L.id]
    assert all(c.meta.groups["0"]["in_sync"] == [0, 1, 2] for c in others)


def test_a_write_is_not_acknowledged_if_the_lease_runs_out_while_it_is_in_flight():
    h = HA()
    L = h.wait_leader()
    L.cluster.index_many(docs_for(0, 1, 2))
    h.run(0.5)
    h.net.isolate(L.id)                                                     # nobody can take over before the lease ends
    fired = []
    def slow_primary(method, params):                                       # the write takes "longer than the lease"
        if method == "p_index" and not fired:
            fired.append(1)
            h.clock.t += 1.0
    h.tr[L.id][0][0].hook = slow_primary
    try:
        L.cluster.index({"id": "inflight", "title": "t", "body": "b"}); assert False, "acknowledged without a lease"
    except NotLeader:
        pass
    assert fired


def test_a_promotion_the_crashed_leader_never_recorded_is_reconciled():
    h = HA()
    L = h.wait_leader()
    L.cluster.index_many(docs_for(0, 1, 6))
    h.set_down(0, 0)
    def boom(*a, **k):
        raise NotLeader(None, "simulated crash before the cluster state was committed")
    L.bridge.record = boom
    try:
        L.cluster.heal(); assert False
    except NotLeader:
        pass
    assert h.services[0][1].engine.seq_state()["term"] == 1                # copy 1 WAS promoted on the shard...
    h.crash(L.id)
    L2 = h.wait_leader()                                                    # ...but the committed state says copy 0
    g = L2.cluster.groups[0]
    assert g.primary == 1 and g.term >= 2, (g.primary, g.term)             # re-elected from the committed in-sync set
    assert L2.cluster.index_many(docs_for(0, 1, 4, prefix="after")) == (4, 0)
    assert len(L2.cluster.search("widget", k=50)) == 10


def test_chaos_acknowledged_writes_survive_coordinator_crashes_partitions_and_copy_flaps():
    for seed in range(6):
        h = HA(n_coord=3, copies=3, seed=seed, persist=True)
        rng = random.Random(500 + seed)
        acked, n = [], [0]
        h.wait_leader()
        for step in range(300):
            r = rng.random()
            if r < 0.06:
                a, b = rng.sample(h.ids, 2); h.net.cut.add((a, b))
            elif r < 0.12:
                h.net.heal()
            elif r < 0.16 and len(h.net.down) < 1:
                h.crash(rng.choice(h.ids))
            elif r < 0.22 and h.net.down:
                h.restart(rng.choice(sorted(h.net.down)))
            elif r < 0.30:
                h.set_down(0, rng.randrange(3), rng.random() < 0.6)
            elif r < 0.75:
                for cid in h.ids:
                    co = h.coords[cid]
                    if cid in h.net.down or not co.cluster.active:
                        continue
                    n[0] += 1
                    doc = {"id": f"s{seed}-{n[0]}", "title": "widget chaos", "body": "b"}
                    try:
                        co.cluster.index(doc); acked.append(doc["id"])
                    except ShardError:
                        pass
            else:
                for cid in h.ids:
                    co = h.coords[cid]
                    if cid not in h.net.down and co.cluster.active:
                        try:
                            co.cluster.heal()
                        except ShardError:
                            pass
            h.run(0.2)
        h.net.heal()
        for c in sorted(h.net.down):
            h.restart(c)
        for k in range(3):
            h.set_down(0, k, False)
        L = h.wait_leader(30)
        for _ in range(6):
            h.run(0.5)
            L = h.coords[h.leader()]
            L.cluster.heal()
        missing = [d for d in acked if L.cluster.get(d) is None]
        assert not missing, (seed, "acknowledged writes lost", missing[:5], len(acked))
        assert_converged(h.engines[0])
        h.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
