"""A compact Raft: leader election (with pre-vote), log replication, snapshots, persistence and a leader lease.

It replicates the *cluster state* (which copy is primary for each shard, its term, and the in-sync set), small
JSON commands applied to a state machine the caller supplies, so a failed coordinator can be replaced without
losing the one thing that must never be forgotten: which copies are allowed to be promoted.

Safety rests on standard Raft (a command is committed once a majority has it and it is from the leader's own
term; leaders only win with an up-to-date log). On top of that:

* **Pre-vote**: a node that was cut off does not bump its term and disrupt a healthy leader when it comes back.
* **Leader stickiness**: a node that heard from a leader less than `election_timeout[0]` ago refuses to vote
  for anyone else. This is what makes the *lease* sound.
* **Leader lease**: a leader may act (promote a shard primary, ack a write) only while a majority acknowledged
  it within the last `0.6 * election_timeout[0]`, counted from when the heartbeat was SENT. No rival can be
  elected before that window closes. This assumes clocks run at roughly the same rate (not synchronised).
* **Check-quorum**: a leader that has heard from no majority for `election_timeout[0]` steps down.
* A new leader only reports `ready` after it has committed an entry of its own term, so everything committed by
  earlier leaders has been applied to its state machine first.

Time and the network are injected (`clock`, peer transports), so the algorithm can be driven deterministically
in tests (`threaded=False`, call `tick()` by hand) or run for real (`threaded=True`, a ticker thread).
Not implemented: membership changes (the peer set is fixed at start) and log batching beyond a simple cap.
"""
import copy
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

FOLLOWER, CANDIDATE, LEADER = "follower", "candidate", "leader"
MAX_BATCH = 256


class PeerUnavailable(Exception):
    """A peer did not answer (down, partitioned, timed out)."""


class NotLeaderError(Exception):
    def __init__(self, leader=None):
        super().__init__("not the leader" + (f" (leader is {leader})" if leader else ""))
        self.leader = leader


class ProposalFailed(Exception):
    """A command was not committed. Its outcome is UNKNOWN if leadership was lost mid-flight."""


class RaftNode:
    def __init__(self, node_id: str, peers: dict, apply, snapshot, restore, path: str | None = None,
                 election_timeout=(1.0, 2.0), heartbeat: float = 0.3, clock=time.monotonic,
                 seed=None, snapshot_every: int = 500, threaded: bool = False):
        self.id = node_id
        self.peers = dict(peers)                       # peer id -> transport with .call(method, args) -> dict
        self.apply_fn, self.snapshot_fn, self.restore_fn = apply, snapshot, restore
        self.path = path
        self.eto_min, self.eto_max = election_timeout
        self.heartbeat = heartbeat
        self.lease_duration = 0.6 * self.eto_min
        self.clock = clock
        self.rng = random.Random(seed)
        self.snapshot_every = snapshot_every
        self.threaded = threaded
        self.majority = (len(self.peers) + 1) // 2 + 1

        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.term = 0
        self.voted_for = None
        self.snap_index = 0
        self.snap_term = 0
        self.snap_state = None
        self.log: list[dict] = []                      # entries {"t": term, "c": command}; log[0] is index snap_index + 1
        self.commit = 0
        self.applied = 0
        self._load()

        self.role = FOLLOWER
        self.leader_id = None
        now = clock()
        self.last_contact = now                        # a restarted node does not vote for ~one timeout
        self.deadline = now + self._timeout()
        self.hb_due = 0.0
        self.next_index: dict = {}
        self.match_index: dict = {}
        self.ack_time: dict = {}
        self.noop_index = 0
        self.leader_since = 0.0
        self.ready = False
        self._stop = threading.Event()
        self._thread = None
        self._pool = ThreadPoolExecutor(max_workers=max(len(self.peers), 1),
                                        thread_name_prefix=f"raft-{node_id}") if threaded and self.peers else None

    # ------------------------------------------------------------ persistence
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.term, self.voted_for = d["term"], d["voted_for"]
        self.snap_index, self.snap_term, self.snap_state = d["snap_index"], d["snap_term"], d["snap_state"]
        self.log = d["log"]
        if self.snap_state is not None:
            self.restore_fn(copy.deepcopy(self.snap_state))
        self.commit = self.applied = self.snap_index   # re-applied as the leader's commit index reaches us

    def _persist(self) -> None:
        if not self.path:
            return
        data = {"term": self.term, "voted_for": self.voted_for, "snap_index": self.snap_index,
                "snap_term": self.snap_term, "snap_state": self.snap_state, "log": self.log}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    # ------------------------------------------------------------ log helpers (call with the lock held)
    def _last_index(self) -> int:
        return self.snap_index + len(self.log)

    def _term_at(self, i: int) -> int:
        if i == self.snap_index:
            return self.snap_term
        return self.log[i - self.snap_index - 1]["t"]

    def _timeout(self) -> float:
        return self.rng.uniform(self.eto_min, self.eto_max)

    def _step_down(self, term: int, now: float) -> None:
        changed = False
        if term > self.term:
            self.term, self.voted_for, changed = term, None, True
        if self.role != FOLLOWER:
            self.role, self.ready = FOLLOWER, False
            self.deadline = now + self._timeout()
        if changed:
            self._persist()
        self.cv.notify_all()

    def _up_to_date(self, last_index: int, last_term: int) -> bool:
        mine = self._term_at(self._last_index())
        return last_term > mine or (last_term == mine and last_index >= self._last_index())

    # ------------------------------------------------------------ status
    def _quorum_time(self, now: float) -> float:
        times = sorted([now] + [self.ack_time.get(p, float("-inf")) for p in self.peers], reverse=True)
        return times[self.majority - 1]

    def _lease_ok(self, now: float) -> bool:
        return self.role == LEADER and now < self._quorum_time(now) + self.lease_duration

    def is_leader(self) -> bool:
        with self.lock:
            return self.role == LEADER

    def is_ready_leader(self) -> bool:
        """Leader, caught up with everything committed before it, and the lease is valid right now."""
        with self.lock:
            return self.role == LEADER and self.ready and self._lease_ok(self.clock())

    def status(self) -> dict:
        with self.lock:
            return {"id": self.id, "role": self.role, "term": self.term, "leader": self.leader_id,
                    "commit": self.commit, "last_index": self._last_index(), "ready": self.ready,
                    "lease": self._lease_ok(self.clock())}

    # ------------------------------------------------------------ driving it
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"raft-{self.id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._pool:
            self._pool.shutdown(wait=False)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:                           # the ticker must survive anything a peer can do
                pass
            self._stop.wait(self.heartbeat / 4)

    def tick(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        with self.lock:
            role = self.role
        if role == LEADER:
            self._leader_tick(now)
            return
        with self.lock:
            due = now >= self.deadline
        if due:
            self._start_election(now)

    # ------------------------------------------------------------ network helper
    def _broadcast(self, method: str, make_args) -> dict:
        """Call every peer (concurrently when threaded); returns peer -> reply, or None if unreachable."""
        def one(p):
            try:
                return self.peers[p].call(method, make_args(p))
            except PeerUnavailable:
                return None
        if self._pool:
            futs = {p: self._pool.submit(one, p) for p in self.peers}
            return {p: f.result() for p, f in futs.items()}
        return {p: one(p) for p in self.peers}

    # ------------------------------------------------------------ elections
    def _start_election(self, now: float) -> None:
        with self.lock:
            self.deadline = now + self._timeout()
            prospective = self.term + 1
            li, lt = self._last_index(), self._term_at(self._last_index())
        if self.peers:                                  # pre-vote: would a majority vote for me? (changes no term)
            replies = self._broadcast("pre_vote", lambda p: {"term": prospective, "candidate": self.id,
                                                             "last_index": li, "last_term": lt})
            if 1 + sum(1 for r in replies.values() if r and r["granted"]) < self.majority:
                return
        with self.lock:
            if self.role == LEADER or self.term + 1 != prospective:
                return                                  # something happened while we were asking
            self.term, self.role, self.voted_for = prospective, CANDIDATE, self.id
            self.leader_id = None
            self._persist()
            term = self.term
            li, lt = self._last_index(), self._term_at(self._last_index())
        replies = self._broadcast("request_vote", lambda p: {"term": term, "candidate": self.id,
                                                             "last_index": li, "last_term": lt})
        with self.lock:
            if self.role != CANDIDATE or self.term != term:
                return
            votes = 1
            for r in replies.values():
                if r is None:
                    continue
                if r["term"] > self.term:
                    self._step_down(r["term"], now)
                    return
                votes += 1 if r["granted"] else 0
            if votes >= self.majority:
                self._become_leader(now)
        self._replicate_round()

    def _become_leader(self, now: float) -> None:
        self.role, self.leader_id, self.ready = LEADER, self.id, False
        last = self._last_index()
        self.next_index = {p: last + 1 for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        self.ack_time = {}
        self.leader_since = now
        self.log.append({"t": self.term, "c": {"op": "noop"}})          # commit barrier for the new term
        self.noop_index = self._last_index()
        self._persist()
        self.hb_due = now
        self._advance_commit()

    # ------------------------------------------------------------ leader: replication
    def _leader_tick(self, now: float) -> None:
        with self.lock:
            if self.role != LEADER:
                return
            if now - max(self._quorum_time(now), self.leader_since) > self.eto_min:   # check-quorum: cut off from a majority
                self._step_down(self.term, now)
                return
            if now < self.hb_due:
                return
            self.hb_due = now + self.heartbeat
        self._replicate_round()

    def _replicate_round(self) -> None:
        if not self.peers:
            with self.lock:
                self._advance_commit()
            return
        for _ in range(8):                              # keep going while a lagging follower is catching up
            with self.lock:
                if self.role != LEADER:
                    return
                term, sent = self.term, self.clock()
                reqs = {}
                for p in self.peers:
                    ni = self.next_index[p]
                    if ni <= self.snap_index:
                        reqs[p] = ("install_snapshot", {"term": term, "leader": self.id, "snap_index": self.snap_index,
                                                        "snap_term": self.snap_term, "state": self.snap_state})
                    else:
                        prev = ni - 1
                        entries = self.log[ni - self.snap_index - 1: ni - self.snap_index - 1 + MAX_BATCH]
                        reqs[p] = ("append_entries", {"term": term, "leader": self.id, "prev_index": prev,
                                                      "prev_term": self._term_at(prev), "entries": entries,
                                                      "commit": self.commit})
            replies = {}
            def one(p):
                try:
                    return self.peers[p].call(reqs[p][0], copy.deepcopy(reqs[p][1]))
                except PeerUnavailable:
                    return None
            if self._pool:
                futs = {p: self._pool.submit(one, p) for p in self.peers}
                replies = {p: f.result() for p, f in futs.items()}
            else:
                replies = {p: one(p) for p in self.peers}
            more = False
            with self.lock:
                if self.role != LEADER or self.term != term:
                    return
                for p, r in replies.items():
                    if r is None:
                        continue
                    if r["term"] > self.term:
                        self._step_down(r["term"], self.clock())
                        return
                    self.ack_time[p] = max(self.ack_time.get(p, float("-inf")), sent)    # it recognised us as leader
                    if r["success"]:
                        self.match_index[p] = max(self.match_index[p], r["match"])
                        self.next_index[p] = self.match_index[p] + 1
                        more = more or self.next_index[p] <= self._last_index()
                    else:
                        self.next_index[p] = max(1, min(r["hint"] + 1, self.next_index[p] - 1))
                        more = True
                self._advance_commit()
            if not more:
                return

    def _advance_commit(self) -> None:
        last = self._last_index()
        for n in range(last, self.commit, -1):
            if n <= self.snap_index or self._term_at(n) != self.term:
                break                                    # only entries of the current term commit by counting
            have = 1 + sum(1 for p in self.peers if self.match_index.get(p, 0) >= n)
            if have >= self.majority:
                self.commit = n
                break
        self._apply_committed()
        if self.role == LEADER and not self.ready and self.commit >= self.noop_index:
            self.ready = True
        self.cv.notify_all()

    def _apply_committed(self) -> None:
        while self.applied < self.commit:
            self.applied += 1
            self.apply_fn(copy.deepcopy(self.log[self.applied - self.snap_index - 1]["c"]))
        if self.applied - self.snap_index >= self.snapshot_every:
            self._compact()

    def _compact(self) -> None:
        state = self.snapshot_fn()
        cut = self.applied - self.snap_index
        self.snap_term = self._term_at(self.applied)
        self.log = self.log[cut:]
        self.snap_index, self.snap_state = self.applied, state
        self._persist()

    # ------------------------------------------------------------ client side: propose
    def propose(self, command: dict, timeout: float = 5.0) -> int:
        """Replicate `command`; returns once it is COMMITTED (applied on this leader). Raises NotLeaderError or
        ProposalFailed (no majority, or leadership lost: then the command may or may not survive)."""
        with self.lock:
            if self.role != LEADER:
                raise NotLeaderError(self.leader_id)
            term = self.term
            self.log.append({"t": term, "c": command})
            idx = self._last_index()
            self._persist()
            self.hb_due = 0.0
        self._replicate_round()
        end = time.monotonic() + timeout
        with self.lock:
            while True:
                if self.commit >= idx:
                    if self._term_at(idx) != term:       # our slot was overwritten by a later leader
                        raise ProposalFailed("entry was overwritten after a leadership change")
                    return idx
                if self.role != LEADER or self.term != term:
                    raise ProposalFailed("lost leadership before the command committed (outcome unknown)")
                remaining = end - time.monotonic()
                if not self.threaded or remaining <= 0:
                    raise ProposalFailed("no majority acknowledged the command")
                self.cv.wait(min(remaining, 0.05))

    # ------------------------------------------------------------ RPC handlers (follower side)
    def handle(self, method: str, args: dict) -> dict:
        return getattr(self, "_rpc_" + method)(args)

    def _heard_recently(self, now: float) -> bool:
        if self.role == LEADER:
            return self._lease_ok(now)
        return now - self.last_contact < self.eto_min

    def _rpc_pre_vote(self, a: dict) -> dict:
        with self.lock:
            now = self.clock()
            ok = (a["term"] > self.term and self._up_to_date(a["last_index"], a["last_term"])
                  and not self._heard_recently(now))
            return {"term": self.term, "granted": ok}

    def _rpc_request_vote(self, a: dict) -> dict:
        with self.lock:
            now = self.clock()
            if self._heard_recently(now) and a["candidate"] != self.leader_id:
                return {"term": self.term, "granted": False}           # leader stickiness: don't even adopt the term
            if a["term"] < self.term:
                return {"term": self.term, "granted": False}
            if a["term"] > self.term:
                self._step_down(a["term"], now)
            ok = self.voted_for in (None, a["candidate"]) and self._up_to_date(a["last_index"], a["last_term"])
            if ok:
                self.voted_for = a["candidate"]
                self.deadline = now + self._timeout()
                self._persist()
            return {"term": self.term, "granted": ok}

    def _accept_leader(self, a: dict, now: float) -> bool:
        if a["term"] < self.term:
            return False
        if a["term"] > self.term or self.role != FOLLOWER:
            self._step_down(a["term"], now)
        self.leader_id = a["leader"]
        self.last_contact = now
        self.deadline = now + self._timeout()
        return True

    def _rpc_append_entries(self, a: dict) -> dict:
        with self.lock:
            now = self.clock()
            if not self._accept_leader(a, now):
                return {"term": self.term, "success": False, "hint": 0}
            prev, prev_term, entries = a["prev_index"], a["prev_term"], a["entries"]
            if prev < self.snap_index:                   # the part already inside our snapshot is committed: skip it
                entries = entries[self.snap_index - prev:]
                prev, prev_term = self.snap_index, self.snap_term
            if prev > self._last_index():
                return {"term": self.term, "success": False, "hint": self._last_index()}
            if self._term_at(prev) != prev_term:
                return {"term": self.term, "success": False, "hint": prev - 1}
            changed = False
            for k, e in enumerate(entries):
                i = prev + 1 + k
                if i <= self._last_index():
                    if self._term_at(i) == e["t"]:
                        continue
                    del self.log[i - self.snap_index - 1:]               # conflict: drop our uncommitted suffix
                    changed = True
                self.log.extend(copy.deepcopy(entries[k:]))
                changed = True
                break
            if changed:
                self._persist()
            match = prev + len(entries)
            if a["commit"] > self.commit:
                self.commit = min(a["commit"], match)
                self._apply_committed()
            return {"term": self.term, "success": True, "match": match}

    def _rpc_install_snapshot(self, a: dict) -> dict:
        with self.lock:
            now = self.clock()
            if not self._accept_leader(a, now):
                return {"term": self.term, "success": False, "hint": 0}
            si, st = a["snap_index"], a["snap_term"]
            if si <= self.commit:
                return {"term": self.term, "success": True, "match": self.commit}
            if si <= self._last_index() and self._term_at(si) == st:
                self.log = self.log[si - self.snap_index:]               # we already hold the suffix: keep it
            else:
                self.log = []
            self.snap_index, self.snap_term, self.snap_state = si, st, copy.deepcopy(a["state"])
            self.restore_fn(copy.deepcopy(a["state"]))
            self.commit = self.applied = si
            self._persist()
            return {"term": self.term, "success": True, "match": si}


# ---------------------------------------------------------------------- transports
class HttpRaftTransport:
    """Peer calls over HTTP to the coordinator's /_raft/<method> endpoint."""

    def __init__(self, base_url: str, timeout: float = 0.5):
        import httpx
        self._httpx = httpx
        self.name = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.name, timeout=timeout)

    def call(self, method: str, args: dict) -> dict:
        try:
            r = self._client.post(f"/_raft/{method}", json=args)
            r.raise_for_status()
            return r.json()
        except self._httpx.HTTPError as exc:
            raise PeerUnavailable(f"{self.name}: {exc.__class__.__name__}") from None

    def close(self) -> None:
        self._client.close()


class SimNet:
    """In-process 'network' for tests: directly calls the peer's handler unless the link is cut or the node is down."""

    def __init__(self):
        self.nodes: dict[str, RaftNode] = {}
        self.cut: set = set()
        self.down: set = set()

    def transport(self, src: str, dst: str):
        net = self

        class _T:
            name = dst

            def call(self, method, args):
                if src in net.down or dst in net.down or (src, dst) in net.cut or (dst, src) in net.cut:
                    raise PeerUnavailable(f"{src}->{dst}")
                return copy.deepcopy(net.nodes[dst].handle(method, copy.deepcopy(args)))
        return _T()

    def isolate(self, node: str) -> None:
        for other in self.nodes:
            if other != node:
                self.cut.add((node, other))

    def heal(self) -> None:
        self.cut.clear()
