import os, random, shutil, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es.raft import (LEADER, NotLeaderError, PeerUnavailable, ProposalFailed, RaftNode, SimNet)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class Sim:
    """N raft nodes over an in-process network with a fake clock; the state machine is just the list of commands."""

    def __init__(self, n=3, seed=0, snapshot_every=500, persist=False):
        self.clock, self.net, self.rng = Clock(), SimNet(), random.Random(seed)
        self.ids = [f"n{i}" for i in range(n)]
        self.dir = tempfile.mkdtemp() if persist else None
        self.snapshot_every, self.seed = snapshot_every, seed
        self.state = {i: [] for i in self.ids}
        self.nodes = {}
        for i in self.ids:
            self._make(i)

    def _make(self, i):
        self.state[i] = []
        st = self.state[i]

        def apply(cmd, i=i):
            if cmd.get("op") != "noop":
                self.state[i].append(cmd)

        def restore(s, i=i):
            self.state[i][:] = s

        node = RaftNode(i, {j: self.net.transport(i, j) for j in self.ids if j != i}, apply,
                        lambda i=i: list(self.state[i]), restore,
                        path=os.path.join(self.dir, f"{i}.json") if self.dir else None,
                        election_timeout=(1.0, 2.0), heartbeat=0.3, clock=self.clock,
                        seed=hash((self.seed, i, len(self.nodes) and self.clock.t)) & 0xFFFF,
                        snapshot_every=self.snapshot_every)
        self.nodes[i] = node
        self.net.nodes[i] = node

    def crash(self, i):
        self.net.down.add(i)

    def restart(self, i):                       # a new process reading the same disk
        self.net.down.discard(i)
        self._make(i)

    def step(self, dt=0.05):
        self.clock.t += dt
        order = [i for i in self.ids if i not in self.net.down]
        self.rng.shuffle(order)
        for i in order:
            self.nodes[i].tick(self.clock.t)

    def run(self, secs, dt=0.05, each=None):
        for _ in range(int(secs / dt)):
            self.step(dt)
            if each:
                each()

    def leaders(self):
        return [i for i in self.ids if i not in self.net.down and self.nodes[i].role == LEADER]

    def ready_leader(self):
        ls = [i for i in self.leaders() if self.nodes[i].is_ready_leader()]
        return ls[0] if len(ls) == 1 else None

    def wait_leader(self, secs=15):
        for _ in range(int(secs / 0.05)):
            self.step()
            r = self.ready_leader()
            if r:
                return r
        raise AssertionError("no leader elected")

    def close(self):
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)


def test_single_node_elects_itself_and_commits():
    s = Sim(1)
    ldr = s.wait_leader()
    assert s.nodes[ldr].propose({"x": 1}) >= 1 and s.state[ldr] == [{"x": 1}]


def test_election_is_stable_and_followers_agree():
    s = Sim(3)
    ldr = s.wait_leader()
    term = s.nodes[ldr].term
    s.run(30)
    assert s.leaders() == [ldr] and s.nodes[ldr].term == term           # no pointless re-elections
    assert {s.nodes[i].leader_id for i in s.ids} == {ldr}
    assert [i for i in s.ids if s.nodes[i].role != LEADER].__len__() == 2


def test_commands_replicate_and_apply_everywhere_in_order():
    s = Sim(3)
    ldr = s.wait_leader()
    for k in range(10):
        s.nodes[ldr].propose({"k": k})
    s.run(2)
    assert all(s.state[i] == [{"k": k} for k in range(10)] for i in s.ids)
    try:
        s.nodes[next(i for i in s.ids if i != ldr)].propose({"k": 99}); assert False
    except NotLeaderError as e:
        assert e.leader == ldr


def test_isolated_leader_cannot_commit_loses_lease_steps_down_and_is_replaced():
    s = Sim(3)
    old = s.wait_leader()
    s.nodes[old].propose({"a": 1}); s.run(1)
    s.net.isolate(old)
    try:
        s.nodes[old].propose({"lost": True}); assert False                   # no majority: not committed
    except ProposalFailed:
        pass
    s.run(0.7)                                                               # lease (0.6 s) has run out
    assert not s.nodes[old].is_ready_leader()
    s.run(4)
    assert s.nodes[old].role != LEADER                                        # check-quorum made it abdicate
    new = s.ready_leader()
    assert new and new != old and s.nodes[new].term > s.nodes[old].term - 1
    s.nodes[new].propose({"b": 2})
    s.net.heal(); s.run(5)
    assert all(s.state[i] == [{"a": 1}, {"b": 2}] for i in s.ids), s.state   # the isolated, uncommitted entry is gone


def test_at_most_one_valid_lease_at_any_instant_through_a_leader_change():
    s = Sim(5, seed=3)
    old = s.wait_leader()
    s.net.isolate(old)
    worst = []
    def check():
        live = [i for i in s.ids if s.nodes[i].status()["lease"] and i not in s.net.down]
        worst.append(len(live))
        assert len(live) <= 1, (s.clock.t, live)
    s.run(12, dt=0.01, each=check)
    s.net.heal(); s.run(6, dt=0.01, each=check)
    assert max(worst) == 1 and s.ready_leader()


def test_prevote_a_cut_off_node_does_not_disturb_the_cluster_when_it_returns():
    s = Sim(3)
    ldr = s.wait_leader()
    lone = next(i for i in s.ids if i != ldr)
    term = s.nodes[ldr].term
    s.net.isolate(lone)
    s.run(40)                                                                 # it keeps trying to elect itself
    assert s.nodes[lone].term == term                                         # ...but never bumps its term
    s.net.heal(); s.run(10)
    assert s.leaders() == [ldr] and s.nodes[ldr].term == term


def test_a_vote_survives_a_restart_so_no_double_voting():
    s = Sim(3, persist=True)
    n = s.nodes["n1"]
    s.clock.t += 10                                                           # long past any leader contact
    r = n.handle("request_vote", {"term": 5, "candidate": "n0", "last_index": 0, "last_term": 0})
    assert r["granted"] and n.term == 5
    s.restart("n1")
    r = s.nodes["n1"].handle("request_vote", {"term": 5, "candidate": "n2", "last_index": 0, "last_term": 0})
    assert not r["granted"] and s.nodes["n1"].term == 5 and s.nodes["n1"].voted_for == "n0"
    s.close()


def test_whole_cluster_restart_rebuilds_state_from_disk_incl_snapshots():
    s = Sim(3, persist=True, snapshot_every=6)
    ldr = s.wait_leader()
    for k in range(20):
        s.nodes[ldr].propose({"k": k})
    s.run(2)
    assert all(s.nodes[i].snap_index > 0 for i in s.ids)                      # compaction really happened
    for i in s.ids:
        s.crash(i)
    for i in s.ids:
        s.restart(i)
    ldr = s.wait_leader()
    s.run(3)
    assert all(s.state[i] == [{"k": k} for k in range(20)] for i in s.ids), s.state
    s.nodes[ldr].propose({"k": 20}); s.run(1)
    assert all(len(s.state[i]) == 21 for i in s.ids)
    s.close()


def test_lagging_follower_catches_up_through_install_snapshot():
    s = Sim(3, snapshot_every=5)
    ldr = s.wait_leader()
    lag = next(i for i in s.ids if i != ldr)
    s.net.isolate(lag)
    for k in range(40):
        s.nodes[ldr].propose({"k": k})
    assert s.nodes[ldr].snap_index > 0 and s.nodes[lag].snap_index == 0
    s.net.heal(); s.run(4)
    assert s.nodes[lag].snap_index > 0 and s.state[lag] == [{"k": k} for k in range(40)]


def test_chaos_safety_under_random_partitions_crashes_and_restarts():
    for seed in range(12):
        s = Sim(5, seed=seed, persist=True, snapshot_every=8)
        rng = random.Random(1000 + seed)
        leaders_by_term, acked, n_cmd = {}, [], [0]
        def invariants():
            for i in s.ids:
                if i in s.net.down:
                    continue
                nd = s.nodes[i]
                if nd.role == LEADER:                                        # election safety
                    assert leaders_by_term.setdefault(nd.term, i) == i, (seed, nd.term)
            assert sum(1 for i in s.ids if i not in s.net.down and s.nodes[i].status()["lease"]) <= 1, seed
            live = [s.state[i] for i in s.ids]
            for a in live:                                                   # state machine safety: prefix-consistent
                for b in live:
                    m = min(len(a), len(b))
                    assert a[:m] == b[:m], (seed, a, b)
        for step in range(400):
            r = rng.random()
            if r < 0.05:
                a, b = rng.sample(s.ids, 2); s.net.cut.add((a, b))
            elif r < 0.09:
                s.net.heal()
            elif r < 0.12:
                i = rng.choice(s.ids)
                if i not in s.net.down and len(s.net.down) < 2:
                    s.crash(i)
            elif r < 0.17 and s.net.down:
                s.restart(rng.choice(sorted(s.net.down)))
            elif r < 0.5:
                for i in s.leaders():
                    n_cmd[0] += 1
                    cmd = {"seed": seed, "n": n_cmd[0]}
                    try:
                        s.nodes[i].propose(cmd); acked.append(cmd)
                    except (ProposalFailed, NotLeaderError):
                        pass
            s.run(0.15, each=invariants)
        s.net.heal()
        for i in sorted(s.net.down):
            s.restart(i)
        s.run(30, each=invariants)
        s.wait_leader()
        s.run(5)
        final = s.state[s.ids[0]]
        assert all(s.state[i] == final for i in s.ids), seed                 # everyone converged
        assert all(c in final for c in acked), (seed, "an acknowledged command was lost")
        assert [c for c in final if c in acked] == acked, (seed, "acknowledged order changed")
        s.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
