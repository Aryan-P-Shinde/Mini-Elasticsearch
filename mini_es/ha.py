"""High-availability coordinators: several coordinator processes, one leader at a time (Raft), the cluster state
(primary / term / in-sync set per shard) replicated through the Raft log.

              clients ──► any coordinator ──(307)──► the leader ──► shard copies
                                  │                      │
                                  └── Raft over HTTP ────┘   (leader election + the committed cluster state)

Only the *ready* leader (elected, caught up, lease valid) acts on shards: it serves requests, promotes
primaries and rejoins copies. Followers answer clients with a 307 redirect to the leader.

Why the cluster state is replicated and not just rediscovered from the copies: a copy that was dropped from the
in-sync set missed acknowledged writes, but after a coordinator crash nothing on the copies says so. If its
siblings are down and a new coordinator trusted whatever it finds, it would promote that stale copy and lose
acknowledged writes. The committed in-sync set is what prevents that (the shard is then unavailable instead).
The ordering rules that make it sound are in `Cluster._record`: a shrink is committed BEFORE the write that
caused it is acknowledged, a growth only AFTER the copy is really in sync.
"""
import copy
import threading
import time

from .cluster import Cluster
from .errors import NotLeader
from .raft import (HttpRaftTransport, NotLeaderError, ProposalFailed, RaftNode)

RAFT_METHODS = ("pre_vote", "request_vote", "append_entries", "install_snapshot")


class ClusterMeta:
    """The Raft state machine: the last committed (primary, term, in_sync) of every shard."""

    def __init__(self):
        self.groups: dict[str, dict] = {}

    def apply(self, cmd: dict) -> None:
        if cmd.get("op") == "group":
            self.groups[str(cmd["shard"])] = {"primary": cmd["primary"], "term": cmd["term"],
                                              "in_sync": list(cmd["in_sync"])}

    def snapshot(self) -> dict:
        return copy.deepcopy(self.groups)

    def restore(self, state: dict) -> None:
        self.groups = copy.deepcopy(state)


class HaBridge:
    """What a Cluster sees of consensus: am I the ready leader, make this state durable, what is committed."""

    def __init__(self, coord: "Coordinator"):
        self.coord = coord

    def ready(self) -> bool:
        return self.coord.raft.is_ready_leader()

    def leader_hint(self):
        return self.coord.leader_url()

    def record(self, shard: int, primary: int, term: int, in_sync: list) -> None:
        try:
            self.coord.raft.propose({"op": "group", "shard": shard, "primary": primary, "term": term,
                                     "in_sync": in_sync}, timeout=self.coord.propose_timeout)
        except NotLeaderError as exc:
            raise NotLeader(self.coord.url_of(exc.leader)) from None
        except ProposalFailed as exc:
            raise NotLeader(self.leader_hint(), str(exc)) from None

    def recorded(self) -> dict:
        with self.coord.raft.lock:
            return self.coord.meta.snapshot()


class Coordinator:
    """One coordinator process: a RaftNode, the replicated ClusterMeta, and a Cluster that only acts while leading."""

    def __init__(self, node_id: str, urls: dict, shards, raft_path: str | None = None,
                 election_timeout=(1.0, 2.0), heartbeat: float = 0.3, monitor_secs: float = 2.0,
                 cluster_kwargs: dict | None = None, peer_transports: dict | None = None,
                 clock=time.monotonic, threaded: bool = True, seed=None, propose_timeout: float = 5.0,
                 snapshot_every: int = 500, raft_rpc_timeout: float = 0.5):
        self.id, self.urls = node_id, dict(urls)
        self.monitor_secs, self.propose_timeout, self.threaded = monitor_secs, propose_timeout, threaded
        self.meta = ClusterMeta()
        peers = {n: (peer_transports[n] if peer_transports else HttpRaftTransport(u, raft_rpc_timeout))
                 for n, u in self.urls.items() if n != node_id}
        self.raft = RaftNode(node_id, peers, self.meta.apply, self.meta.snapshot, self.meta.restore,
                             path=raft_path, election_timeout=election_timeout, heartbeat=heartbeat, clock=clock,
                             seed=seed, snapshot_every=snapshot_every, threaded=threaded)
        self.bridge = HaBridge(self)
        self.cluster = Cluster(shards, ha=self.bridge, **(cluster_kwargs or {}))
        self.cluster.coordinator, self.cluster.mount = self, self.mount     # create_app() calls cluster.mount(app)
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------ leadership
    def url_of(self, node_id):
        return self.urls.get(node_id) if node_id else None

    def leader_url(self):
        with self.raft.lock:
            return self.url_of(self.raft.leader_id)

    def supervise(self) -> None:
        """One step: start acting when the leadership is ready, stop acting the moment it is not."""
        ready = self.raft.is_ready_leader()
        if ready and not self.cluster.active:
            try:
                self.cluster.activate()
                self.last_error = None
            except Exception as exc:                     # e.g. lost leadership half way: stay passive, try again
                self.last_error = f"{exc.__class__.__name__}: {exc}"
                self.cluster.deactivate()
        elif not ready and self.cluster.active:
            self.cluster.deactivate()

    def start(self) -> None:
        self.raft.start()
        self._stop.clear()

        def loop():
            while not self._stop.wait(0.2):
                try:
                    self.supervise()
                except Exception as exc:
                    self.last_error = f"{exc.__class__.__name__}: {exc}"
        self._thread = threading.Thread(target=loop, name=f"coordinator-{self.id}", daemon=True)
        self._thread.start()
        self.cluster.start_monitor(self.monitor_secs)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.cluster.stop_monitor()
        self.raft.stop()

    def status(self) -> dict:
        st = self.raft.status()
        return {**st, "node": self.id, "leader_url": self.leader_url(), "active": self.cluster.active,
                "serving": self.cluster.active and st["ready"] and st["lease"], "last_error": self.last_error,
                "shards": [self.cluster.replication_view(g) for g in self.cluster.groups] if self.cluster.active else None}

    # ------------------------------------------------------------ HTTP
    def mount(self, app) -> None:
        from fastapi.responses import JSONResponse, RedirectResponse

        @app.middleware("http")
        async def leader_gate(request, call_next):
            path = request.url.path
            if path.startswith("/_raft/") or path.startswith("/_ha/"):
                return await call_next(request)
            if self.cluster.active and self.raft.is_ready_leader():
                return await call_next(request)
            leader = self.leader_url()
            if leader and leader != self.urls[self.id]:
                query = f"?{request.url.query}" if request.url.query else ""
                return RedirectResponse(f"{leader}{path}{query}", status_code=307)
            return JSONResponse({"error": "no leader is ready yet; retry shortly"}, status_code=503,
                                headers={"retry-after": "1"})

        @app.post("/_raft/{method}")
        def raft_rpc(method: str, body: dict):           # sync def: runs in the threadpool (it fsyncs)
            if method not in RAFT_METHODS:
                return JSONResponse({"error": f"unknown raft method {method}"}, status_code=404)
            return self.raft.handle(method, body)

        @app.get("/_ha/status")
        def ha_status():
            return self.status()
