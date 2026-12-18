"""Coordinator: turns shard GROUPS (a primary + replicas each) into one index.

Routing:     doc id -> shard group (hash % N), see routing.py
Search:      [DFS: collect term stats from every shard, sum them] -> query phase on every shard (ids +
             scores only) -> merge to the global top-k -> fetch phase (sources for the winners only, from
             the shards that own them). Reads go to any IN-SYNC copy, round-robin, failing over on error.
Writes:      primary applies (assigns a sequence number + the current primary term) -> the coordinator
             forwards the numbered ops to every in-sync replica -> ack when ALL in-sync copies have it. A
             replica that can't be reached is dropped from the in-sync set BEFORE the client is acked, so
             an acknowledged write is on every copy that is allowed to be promoted.
Failover:    primary unreachable -> promote the in-sync copy with the highest sequence number under a new,
             higher term (a deposed primary is fenced out by the term), then bring the other in-sync copies
             level. Never promotes an out-of-sync copy: if no in-sync copy is left the shard is unavailable
             rather than silently losing acknowledged writes.
Healing:     heal() fails over dead primaries, drops dead replicas, and rejoins copies that came back:
             catch up from the primary's op log when the histories agree, otherwise full copy.
Coordinator: stateless. On start it rediscovers roles from the copies (highest term, then sequence number).
             Run exactly ONE coordinator per cluster (two could fail over differently).
Failures:    a shard group that can't answer fails the request (ShardUnavailable); results are never
             silently partial. Bad input surfaces as ValueError, as on a single node.

Transports are the only thing that touches the network. `HttpTransport` is the real one; `LocalTransport`
runs the very same shard service in-process, sending the same JSON, so tests can inject failures at exact
moments without ports or timing.
"""
import heapq
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx

from .analytics import finalize_all, parse_aggs
from .engine import Hit, MiniES, _json_default, parse_sort
from .errors import NeedsRecovery, NotEnoughCopies, ShardError, ShardUnavailable, StaleTerm, NotLeader
from .routing import shard_for

SEARCH_TYPES = ("dfs_query_then_fetch", "query_then_fetch")


# ---------------------------------------------------------------- transports
class LocalTransport:
    """Calls a ShardService in-process. JSON round-trips both ways, so it can't hide
    serialization bugs. Test knobs: `down`, `fail_next`, `hook(method, params)`."""

    def __init__(self, service, name: str | None = None):
        self.service = service
        self.name = name or f"local:{service.shard_id}"
        self.down = False
        self.hung = False                        # simulates a process that accepts connections but never answers
        self.fail_next = 0
        self.hook = None
        self.calls: Counter = Counter()

    def call(self, method: str, **params):
        self.calls[method] += 1
        if self.hook:
            self.hook(method, params)
        if self.down:
            raise ShardUnavailable(f"{self.name} is down")
        if self.hung:
            raise ShardUnavailable(f"{self.name}: ReadTimeout: simulated hang")
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ShardUnavailable(f"{self.name}: injected failure")
        params = json.loads(json.dumps(params, default=_json_default))
        return json.loads(json.dumps(self.service.call(method, params), default=_json_default))

    def probe(self) -> str:
        """Cheap liveness check: "up", "down" (refused / reset: definitely gone) or "timeout" (no answer)."""
        self.calls["probe"] += 1
        if self.down:
            return "down"
        return "timeout" if self.hung else "up"

    def close(self):
        pass


class HttpTransport:
    """`timeout` bounds a data call (a search over a big shard can legitimately take a while); `probe_timeout`
    bounds the liveness ping, which takes no engine lock, so a node that is merely busy still answers it and
    only a hung or unreachable one does not. `connect_timeout` bounds connection set-up."""

    def __init__(self, base_url: str, timeout: float = 30.0, probe_timeout: float = 2.0,
                 connect_timeout: float = 3.0):
        self.base_url = base_url.rstrip("/")
        self.name = self.base_url
        self._probe_timeout = httpx.Timeout(probe_timeout, connect=min(connect_timeout, probe_timeout))
        self._client = httpx.Client(base_url=self.base_url,
                                    timeout=httpx.Timeout(timeout, connect=min(connect_timeout, timeout)))

    def probe(self) -> str:
        try:
            r = self._client.post("/shard/ping", content="{}", headers={"content-type": "application/json"},
                                  timeout=self._probe_timeout)
        except httpx.TimeoutException:
            return "timeout"
        except httpx.HTTPError:                  # refused, reset, DNS...: nothing is listening
            return "down"
        return "up" if r.status_code == 200 else "down"

    def call(self, method: str, **params):
        try:
            r = self._client.post(f"/shard/{method}", content=json.dumps(params, default=_json_default),
                                  headers={"content-type": "application/json"})
        except httpx.HTTPError as exc:           # refused, reset, timed out...
            raise ShardUnavailable(f"{self.name}: {exc.__class__.__name__}: {exc}") from None
        if r.status_code == 400:
            raise ValueError(r.json().get("error", r.text))
        if r.status_code == 409:
            raise StaleTerm(r.json().get("error", r.text))
        if r.status_code != 200:
            raise ShardError(f"{self.name}: HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    def close(self):
        self._client.close()


def _sum_numeric(dicts: list[dict]) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = _sum_numeric([x for x in (out.get(k), v) if x])
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
    return out


class Group:
    """One shard slot: its copies and the coordinator's view of who leads and who is in sync."""

    def __init__(self, shard: int, copies: list):
        self.shard, self.copies = shard, copies
        self.primary, self.term = 0, 0
        self.in_sync: set[int] = set(range(len(copies)))
        self.lock = threading.RLock()            # serializes writes, failover and recovery for this shard
        self.events: list[str] = []
        self.rr = 0
        self.suspect: set[int] = set()           # copies that recently failed a call or probe: skipped when others exist
        self.slow: dict[int, int] = {}           # copy -> consecutive probe timeouts

    def log(self, msg: str) -> None:
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")
        del self.events[:-50]


# ---------------------------------------------------------------- coordinator
class Cluster:
    """Drop-in for MiniES: the same methods, so `create_app(cluster)` serves a whole cluster.
    `shards` = one transport per shard (no replicas) or a list of copy-transports per shard."""
    is_cluster = True
    path = None

    def __init__(self, shards, max_workers: int | None = None, min_in_sync_copies: int = 1,
                 suspect_after: int = 2, ha=None):
        specs = [list(s) if isinstance(s, (list, tuple)) else [s] for s in shards]
        if not specs or any(not s for s in specs):
            raise ValueError("a cluster needs at least one shard, each with at least one copy")
        self.groups = [Group(i, c) for i, c in enumerate(specs)]
        self.num_shards = len(self.groups)
        self.min_in_sync = min_in_sync_copies
        self.suspect_after = max(1, suspect_after)       # consecutive probe TIMEOUTS before a copy is declared dead
        total = sum(len(g.copies) for g in self.groups)
        self._probe_pool = ThreadPoolExecutor(max_workers=max(total, 2), thread_name_prefix="shard-probe")
        self._pool = ThreadPoolExecutor(max_workers=max_workers or max(self.num_shards, 2),
                                        thread_name_prefix="shard-rpc")
        self._repl_pool = ThreadPoolExecutor(max_workers=max(total, 2), thread_name_prefix="shard-repl")
        self._monitor = None
        self._monitor_stop = threading.Event()
        self.ha = ha          # HA bridge (see ha.py): leadership + durable cluster state; None = single coordinator
        self.active = ha is None                         # an HA coordinator acts on shards only while it leads
        self._verify_topology()
        if ha is None:
            self._probe_all()                            # a hung copy must not stall start-up
            for g in self.groups:
                self._discover(g)
            self.heal()

    @property
    def transports(self) -> list:
        """Copy 0 of every shard (the initial primaries)."""
        return [g.copies[0] for g in self.groups]

    # ------------------------------------------------------------ startup
    def _verify_topology(self) -> None:
        probes = [(g, ci, self._pool.submit(g.copies[ci].call, "info"))
                  for g in self.groups for ci in range(len(g.copies))]
        infos: dict = {}
        for g, ci, f in probes:
            try:
                infos[(g.shard, ci)] = f.result()
            except ShardError:
                pass                              # a copy being down at startup is fine if a sibling answers
        for g in self.groups:
            if not any(k[0] == g.shard for k in infos):
                raise ShardUnavailable(f"shard {g.shard}: no copy is reachable")
        ref = None
        for (shard, ci), info in sorted(infos.items()):
            t = self.groups[shard].copies[ci]
            if info["shard_id"] != shard or info["num_shards"] != self.num_shards:
                raise ValueError(f"transport #{shard} ({t.name}) is shard {info['shard_id']}/{info['num_shards']}, "
                                 f"expected {shard}/{self.num_shards}")
            if ref is None:
                ref = info
                continue
            for key in ("fields", "doc_values", "vector", "vector_field"):
                if info[key] != ref[key]:
                    raise ValueError(f"shard {shard} is configured differently from shard 0 ({key}: "
                                     f"{info[key]} vs {ref[key]})")
        self.fields = tuple(ref["fields"])
        self.dv_schema = ref["doc_values"]
        self.vec_cfg = ref["vector"]
        self.vector_field = ref["vector_field"]
        self.max_buckets = ref["max_buckets"]

    def _discover(self, g: Group) -> None:
        """Rebuild roles from the copies themselves: the highest (term, seq) leads; copies at exactly its
        position are in sync; anything else waits for heal()."""
        states = {}
        for i, t in enumerate(g.copies):
            if i in g.suspect:                           # failed its start-up probe: heal() rejoins it if it recovers
                continue
            try:
                states[i] = t.call("replica_state")
            except ShardError:
                pass
        best = max(states, key=lambda i: (states[i]["term"], states[i]["seq"], -i))
        g.primary, g.term = best, states[best]["term"]
        ref = states[best]
        g.in_sync = {i for i, st in states.items()
                     if i == best or (st["seq"] == ref["seq"] and st["last_term"] == ref["last_term"])}

    # ------------------------------------------------------------ high availability (see ha.py)
    def _require_leader(self) -> None:
        """Every action on shards needs a leader that is ready and whose lease is valid RIGHT NOW."""
        if self.ha is not None and not (self.active and self.ha.ready()):
            raise NotLeader(self.ha.leader_hint())

    def _record(self, g: Group) -> None:
        """Make this shard's (primary, term, in-sync set) durable through consensus. Called BEFORE the change
        matters to anyone: a shrink before the write is acked, a growth only once the copy really is in sync."""
        if self.ha is None:
            return
        try:
            self.ha.record(g.shard, g.primary, g.term, sorted(g.in_sync))
        except NotLeader:
            raise
        except Exception as exc:
            raise NotLeader(self.ha.leader_hint(), f"cluster state could not be committed: {exc}") from exc

    def _add_in_sync(self, g: Group, i: int) -> None:
        g.in_sync.add(i)
        try:
            self._record(g)
        except Exception:
            g.in_sync.discard(i)                         # not durable, so not in sync as far as anyone may rely on
            raise

    def activate(self) -> None:
        """Called when this coordinator becomes the ready leader: adopt the committed cluster state, reconcile it
        with the copies, and start acting. The committed in-sync sets are what stop a stale copy being promoted."""
        recorded = self.ha.recorded()
        self._probe_all()
        for g in self.groups:
            with g.lock:
                r = recorded.get(str(g.shard))
                if r is None:
                    self._discover(g)                    # first leader ever for this shard: derive it from the copies
                else:
                    g.primary, g.term, g.in_sync = r["primary"], r["term"], set(r["in_sync"])
        self.active = True
        for g in self.groups:
            if recorded.get(str(g.shard)) is None:
                with g.lock:
                    self._record(g)
        self.heal()

    def deactivate(self) -> None:
        self.active = False

    # ------------------------------------------------------------ liveness
    @staticmethod
    def _probe_one(t) -> str:
        if hasattr(t, "probe"):
            return t.probe()
        try:                                             # a transport without a probe: any answer means "up"
            t.call("replica_state")
            return "up"
        except ShardError:
            return "down"

    def _note_probe(self, g: Group, i: int, st: str) -> str:
        """Record a probe result -> "up" | "down" | "slow" (timed out, but not yet often enough to be declared dead)."""
        if st == "up":
            g.slow.pop(i, None)
            g.suspect.discard(i)
            return "up"
        g.suspect.add(i)
        if st == "down":
            g.slow.pop(i, None)
            return "down"
        g.slow[i] = g.slow.get(i, 0) + 1
        return "down" if g.slow[i] >= self.suspect_after else "slow"

    def _probe_up(self, g: Group, i: int) -> bool:
        """Is copy i answering right now? (a suspected copy gets one more probe before it is trusted or dropped)"""
        return self._note_probe(g, i, self._probe_one(g.copies[i])) == "up"

    def _probe_all(self) -> dict:
        """Probe every copy of every shard concurrently: one hung node costs one probe timeout, not one per call."""
        futs = {(g.shard, i): self._probe_pool.submit(self._probe_one, t)
                for g in self.groups for i, t in enumerate(g.copies)}
        out = {}
        for (si, i), f in futs.items():
            try:
                st = f.result()
            except Exception:                            # a probe must never raise
                st = "down"
            out[(si, i)] = self._note_probe(self.groups[si], i, st)
        return out

    # ------------------------------------------------------------ reads
    def _restore_primary(self, g: Group) -> None:
        """No in-sync copy is listed (the primary failed with nobody to promote). If that same primary is
        reachable again it still holds every acknowledged write, so it simply resumes."""
        with g.lock:
            if g.in_sync:
                return
            if not self._probe_up(g, g.primary):
                return
            try:
                g.copies[g.primary].call("replica_state")
            except ShardError:
                return
            self._add_in_sync(g, g.primary)
            g.log(f"copy {g.primary} is reachable again and was the last primary: restored")

    def _read_order(self, g: Group) -> list[int]:
        ins = sorted(list(g.in_sync))
        if not ins:
            self._restore_primary(g)
            ins = sorted(list(g.in_sync))
            if not ins:
                raise ShardUnavailable(f"shard {g.shard}: no in-sync copy is available")
        g.rr += 1
        k = g.rr % len(ins)
        order = ins[k:] + ins[:k]
        return [i for i in order if i not in g.suspect] + [i for i in order if i in g.suspect]   # sick copies last

    def _pick_copies(self) -> dict[int, int]:
        """One in-sync copy per shard for a whole request: all phases of a search then hit the same copy
        (a consistent view), and load rotates per REQUEST (rotating per call aliases with the phase count)."""
        pick = {}
        for g in self.groups:
            ins = sorted(list(g.in_sync))
            ins = [i for i in ins if i not in g.suspect] or ins
            if ins:
                g.rr += 1
                pick[g.shard] = ins[g.rr % len(ins)]
        return pick

    def _read(self, shard: int, method: str, _prefer: int | None = None, **params):
        self._require_leader()
        g = self.groups[shard]
        last = None
        order = self._read_order(g)
        if _prefer in order:
            order = [_prefer] + [i for i in order if i != _prefer]
        for i in order:
            try:
                res = g.copies[i].call(method, **params)
                g.suspect.discard(i)                     # it just answered: not sick
                g.slow.pop(i, None)
                return res
            except ShardError as exc:
                if isinstance(exc, ShardUnavailable):
                    g.suspect.add(i)
                last = exc
        raise ShardUnavailable(f"shard {shard}: no copy answered '{method}': {last}")

    def _gather(self, method, shards, per_shard, common, prefer=None):
        idxs = list(range(self.num_shards)) if shards is None else list(shards)
        futs = [(i, self._pool.submit(self._read, i, method, (prefer or {}).get(i),
                                      **{**common, **((per_shard or {}).get(i) or {})}))
                for i in idxs]
        results, errors, user_error = [], {}, None
        for i, f in futs:
            try:
                results.append(f.result())
            except ShardError as exc:
                errors[i] = exc
                results.append(None)
            except ValueError as exc:            # bad input: same message from every shard, report one
                user_error = user_error or exc
                results.append(None)
        if user_error:
            raise user_error
        return results, errors

    def _scatter(self, method, shards=None, per_shard=None, _prefer=None, **common) -> list:
        """Ask every (given) shard concurrently; ANY shard group failing fails the request."""
        results, errors = self._gather(method, shards, per_shard, common, _prefer)
        if errors:
            first = next(iter(errors.values()))
            if isinstance(first, NotLeader):             # not a shard problem: keep the type so callers can redirect
                raise first
            raise ShardUnavailable(f"shard(s) {sorted(errors)} failed during '{method}': {first}")
        return results

    def _scatter_tolerant(self, method, **common):
        return self._gather(method, None, None, common)

    def shard_of(self, doc_id) -> int:
        return shard_for(doc_id, self.num_shards)

    # ------------------------------------------------------------ writes + replication
    def _write(self, shard: int, method: str, params: dict, ops_of):
        """Primary applies, then every in-sync replica gets the numbered ops. Serialized per shard."""
        g = self.groups[shard]
        with g.lock:
            self._require_leader()
            if not g.in_sync:
                self._restore_primary(g)
            if len(g.in_sync) < self.min_in_sync:
                raise NotEnoughCopies(f"shard {shard}: {len(g.in_sync)} in-sync copies, "
                                      f"min_in_sync_copies is {self.min_in_sync}")
            if g.primary in g.suspect and not self._probe_up(g, g.primary):
                # it failed before and is not answering now: fail over at once instead of waiting out the RPC timeout
                self._on_primary_failure(g, ShardUnavailable(f"copy {g.primary} did not answer a health probe"))
            res = None
            for _ in range(len(g.copies) + 2):
                try:
                    res = g.copies[g.primary].call(method, term=g.term, **params)
                    break
                except StaleTerm:                 # we were behind: adopt the shard's term and retry
                    g.term = g.copies[g.primary].call("replica_state")["term"]
                except ShardUnavailable as exc:
                    self._on_primary_failure(g, exc)
            if res is None:
                raise ShardUnavailable(f"shard {shard}: could not find a working primary")
            ops = ops_of(res)
            if ops:
                self._replicate(g, ops)
            if len(g.in_sync) < self.min_in_sync:
                raise NotEnoughCopies(f"shard {shard}: write applied, but only {len(g.in_sync)} in-sync "
                                      f"copies remain (min_in_sync_copies={self.min_in_sync})")
            self._require_leader()                       # the lease must still hold at the moment we acknowledge
            return res

    def _replicate(self, g: Group, ops: list[dict]) -> None:
        replicas = []
        for i in sorted(g.in_sync):
            if i == g.primary:
                continue
            if i in g.suspect and not self._probe_up(g, i):
                self._mark_out(g, i, "suspected hung or unreachable")    # dropped BEFORE the ack, as always
                continue
            replicas.append(i)
        futs = [(i, self._repl_pool.submit(self._send_ops, g, i, ops)) for i in replicas]
        for i, f in futs:
            try:
                f.result()
            except ShardError as exc:             # incl. StaleTerm/NeedsRecovery: it can't be trusted to be current
                if isinstance(exc, ShardUnavailable):
                    g.suspect.add(i)
                self._mark_out(g, i, f"{exc.__class__.__name__}: {exc}")

    def _send_ops(self, g: Group, i: int, ops: list[dict]):
        copy, primary = g.copies[i], g.copies[g.primary]
        r = copy.call("replicate", ops=ops)
        for _ in range(3):
            if not r["gap"]:
                return r
            missing = primary.call("ops_since", seq=r["seq"], limit=5000)
            if missing.get("trimmed"):
                raise NeedsRecovery(f"copy {i} is behind the retained history")
            r = copy.call("replicate", ops=missing["ops"])
        raise NeedsRecovery(f"copy {i} cannot catch up")

    def _mark_out(self, g: Group, i: int, reason: str) -> None:
        if i in g.in_sync:
            g.in_sync.discard(i)
            g.log(f"copy {i} removed from the in-sync set ({reason})")
            self._record(g)                              # durable BEFORE the write that dropped it is acknowledged

    def _on_primary_failure(self, g: Group, exc: Exception) -> None:
        g.log(f"primary (copy {g.primary}) failed: {exc}")
        g.in_sync.discard(g.primary)
        g.suspect.add(g.primary)
        self._elect(g)

    def _elect(self, g: Group) -> None:
        """Promote the in-sync copy with the highest sequence number, under a new higher term."""
        cands = []
        for i in sorted(g.in_sync):
            if i in g.suspect and not self._probe_up(g, i):
                continue                              # hung or gone: don't wait on it, and don't promote it
            try:
                st = g.copies[i].call("replica_state")
            except ShardError:
                continue
            cands.append((st["seq"], -i, i, st["term"]))
        if not cands:
            raise ShardUnavailable(f"shard {g.shard}: no in-sync copy is available "
                                   f"(promoting a stale copy would lose acknowledged writes)")
        _, _, best, _ = max(cands)
        new_term = max([g.term] + [c[3] for c in cands]) + 1
        g.copies[best].call("promote", term=new_term)
        g.primary, g.term = best, new_term
        g.log(f"copy {best} promoted to primary at term {new_term}")
        for i in sorted(g.in_sync):
            if i == best:
                continue
            if i in g.suspect and not self._probe_up(g, i):
                self._mark_out(g, i, "after failover: not answering")
                continue
            try:
                self._catch_up(g, i)
            except NotLeader:
                raise
            except ShardError as exc:             # incl. NeedsRecovery
                self._mark_out(g, i, f"after failover: {exc}")
        self._record(g)                               # the new primary and term are durable before any write uses them

    def _catch_up(self, g: Group, i: int) -> None:
        """Bring copy i level with the primary from the op log. NeedsRecovery if the histories disagree
        or the log no longer reaches back; ShardUnavailable if the copy can't be reached."""
        primary, copy = g.copies[g.primary], g.copies[i]
        ps, rs = primary.call("replica_state"), copy.call("replica_state")
        if rs["seq"] > ps["seq"]:
            raise NeedsRecovery("copy is ahead of the primary (it applied ops that were never acknowledged)")
        if rs["seq"] == ps["seq"]:
            if rs["last_term"] != ps["last_term"]:
                raise NeedsRecovery("same position, different history")
            return
        if primary.call("term_at", seq=rs["seq"])["term"] != rs["last_term"]:
            raise NeedsRecovery("histories diverged (or the shared point is no longer retained)")
        seq = rs["seq"]
        while seq < ps["seq"]:
            r = primary.call("ops_since", seq=seq, limit=5000)
            if r.get("trimmed"):
                raise NeedsRecovery("history trimmed")
            if not r["ops"]:
                break
            out = copy.call("replicate", ops=r["ops"])
            if out["gap"]:
                raise NeedsRecovery("gap while catching up")
            seq = out["seq"]

    def _full_recover(self, g: Group, i: int, batch: int = 500) -> None:
        """Copy the primary's docs (with embeddings) into copy i. Writes to this shard wait (g.lock)."""
        primary, copy = g.copies[g.primary], g.copies[i]
        ps = primary.call("replica_state")
        ids = primary.call("all_ids")["ids"]
        copy.call("reset")
        for b in range(0, len(ids), batch):
            copy.call("load_docs", docs=primary.call("export", ids=ids[b:b + batch])["docs"])
        copy.call("finish_snapshot", seq=ps["seq"], last_term=ps["last_term"], term=g.term)
        self._catch_up(g, i)

    def _rejoin(self, g: Group, i: int) -> str:
        try:
            self._catch_up(g, i)
            how = "op-log catch-up"
        except NeedsRecovery:
            self._full_recover(g, i)
            how = "full copy"
        self._add_in_sync(g, i)
        g.log(f"copy {i} rejoined the in-sync set ({how})")
        return how

    def heal(self) -> dict:
        """One maintenance pass; returns what it did per shard. Safe to call any time (also from a monitor).

        Starts with a concurrent liveness probe of every copy. A connection that is refused counts as dead at
        once; a probe that merely TIMES OUT must repeat `suspect_after` times (default 2) first, so a hiccup does
        not cause a failover. Suspected copies are skipped by reads and dropped from writes meanwhile."""
        if self.ha is not None and not (self.active and self.ha.ready()):
            return {}                                    # only the ready leader may touch shard roles
        state = self._probe_all()
        report: dict[int, list[str]] = {}
        for g in self.groups:
            with g.lock:
                acts: list[str] = []
                pst = state[(g.shard, g.primary)]
                if pst == "slow":
                    report[g.shard] = [f"primary (copy {g.primary}) is not answering; waiting for another probe"]
                    continue
                if pst == "up":
                    if not g.in_sync:
                        self._add_in_sync(g, g.primary)
                        acts.append(f"copy {g.primary} restored as the only in-sync copy")
                else:
                    try:
                        self._on_primary_failure(g, ShardUnavailable(f"copy {g.primary} is not answering probes"))
                        acts.append(f"failed over to copy {g.primary} (term {g.term})")
                    except NotLeader:
                        raise
                    except ShardUnavailable as e2:
                        report[g.shard] = [f"unavailable: {e2}"]
                        continue
                for i in sorted(g.in_sync):
                    if i != g.primary and state[(g.shard, i)] == "down":
                        self._mark_out(g, i, "unreachable")
                        acts.append(f"copy {i} dropped (unreachable)")
                for i in range(len(g.copies)):
                    if i in g.in_sync or state[(g.shard, i)] != "up":
                        continue
                    try:
                        acts.append(f"copy {i} rejoined ({self._rejoin(g, i)})")
                    except NotLeader:
                        raise
                    except ShardUnavailable:
                        pass                       # went away again mid-recovery; try again next pass
                if acts:
                    report[g.shard] = acts
        return report

    def start_monitor(self, interval: float = 2.0) -> None:
        """Run heal() periodically in a background thread."""
        if self._monitor is not None:
            return
        self._monitor_stop.clear()

        def loop():
            while not self._monitor_stop.wait(interval):
                try:
                    self.heal()
                except Exception:                # a monitor must never die
                    pass
        self._monitor = threading.Thread(target=loop, name="cluster-monitor", daemon=True)
        self._monitor.start()

    def stop_monitor(self) -> None:
        self._monitor_stop.set()
        if self._monitor is not None:
            self._monitor.join(timeout=5)
            self._monitor = None

    def replication_view(self, g: Group) -> dict:
        return {"primary": g.primary, "term": g.term, "in_sync": sorted(g.in_sync), "suspect": sorted(g.suspect),
                "copies": [t.name for t in g.copies], "recent_events": g.events[-5:]}

    # ------------------------------------------------------------ document writes / gets
    def index(self, doc: dict) -> bool:
        if "id" not in doc:
            raise ValueError("doc needs an 'id'")
        res = self._write(self.shard_of(doc["id"]), "p_index", {"doc": doc},
                          lambda r: [{"seq": r["seq"], "term": r["term"], "op": "index", "doc": doc}])
        return res["created"]

    def index_many(self, docs: list[dict]) -> tuple[int, int]:
        groups: dict[int, list] = {}
        for d in docs:
            if "id" not in d:
                raise ValueError("doc needs an 'id'")
            groups.setdefault(self.shard_of(d["id"]), []).append(d)
        involved = sorted(groups)
        self._scatter("validate", shards=involved, per_shard={i: {"docs": groups[i]} for i in involved})

        def run(i):
            batch = groups[i]

            def ops_of(r):
                first = r["last_seq"] - len(batch) + 1
                return [{"seq": first + k, "term": r["term"], "op": "index", "doc": d} for k, d in enumerate(batch)]
            return self._write(i, "p_bulk", {"docs": batch}, ops_of)
        futs = [(i, self._pool.submit(run, i)) for i in involved]
        created = updated = 0
        errors, user_error = {}, None
        for i, f in futs:
            try:
                r = f.result()
                created, updated = created + r["created"], updated + r["updated"]
            except ShardError as exc:
                errors[i] = exc
            except ValueError as exc:
                user_error = user_error or exc
        if user_error:
            raise user_error
        if errors:
            raise ShardUnavailable(f"shard(s) {sorted(errors)} failed during bulk: {next(iter(errors.values()))}")
        return created, updated

    def delete(self, doc_id) -> bool:
        res = self._write(self.shard_of(doc_id), "p_delete", {"id": doc_id},
                          lambda r: [{"seq": r["seq"], "term": r["term"], "op": "delete", "id": doc_id}]
                          if r["seq"] is not None else [])
        return res["deleted"]

    def get(self, doc_id):
        return self._read(self.shard_of(doc_id), "get", id=doc_id)["source"]

    # ------------------------------------------------------------ search
    @staticmethod
    def _merge_stats(parts: list[dict]) -> dict:
        out = {"n": sum(p["n"] for p in parts), "len": {}, "df": {}}
        for p in parts:
            for f, v in p["len"].items():
                out["len"][f] = out["len"].get(f, 0) + v
            for f, d in p["df"].items():
                tgt = out["df"].setdefault(f, {})
                for t, c in d.items():
                    tgt[t] = tgt.get(t, 0) + c
        return out

    @staticmethod
    def _ranked(results, key, limit):
        """Global top-`limit` of one list kind, by score (ties: lower shard, earlier rank)."""
        cands = [(h["score"], -si, -rank, si, h)
                 for si, r in enumerate(results) for rank, h in enumerate(r.get(key, []))]
        return [(si, h) for _, _, _, si, h in heapq.nlargest(limit, cands, key=lambda c: c[:3])]

    @staticmethod
    def _sorted(results, k, sort_spec):
        """Same stable multi-key sort the engine uses (missing values last)."""
        cands = [(h["score"], si, rank, h) for si, r in enumerate(results) for rank, h in enumerate(r["single"])]
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        for pos in reversed(range(len(sort_spec))):
            keyed = [(c[3]["parts"]["sort"][pos], c) for c in cands]
            present = [kv for kv in keyed if kv[0] is not None]
            missing = [kv[1] for kv in keyed if kv[0] is None]
            present.sort(key=lambda kv: kv[0], reverse=sort_spec[pos][1])
            cands = [kv[1] for kv in present] + missing
        return [(c[1], c[3]) for c in cands[:k]]

    def search(self, query: str | None = None, k: int = 10, operator: str = "or", vector=None,
               ef: int = 64, fusion: str = "rrf", rrf_k: int = 60, window: int | None = None,
               weights=(1.0, 1.0), filters: dict | None = None, sort=None,
               search_type: str = "dfs_query_then_fetch") -> list[Hit]:
        """Same semantics as MiniES.search. `search_type`: with "dfs_query_then_fetch" (default)
        term statistics are pooled across shards first, so BM25 scores equal a single index's;
        "query_then_fetch" skips that round trip but scores each shard against its own stats."""
        if search_type not in SEARCH_TYPES:
            raise ValueError(f"search_type must be one of {SEARCH_TYPES}")
        has_text = bool(query and query.strip())
        sort_spec = parse_sort(sort, self.dv_schema)
        if not has_text and vector is None and not filters and not sort_spec:
            raise ValueError("provide a query, a vector, filters, or sort")
        if sort_spec and vector is not None:
            raise ValueError("sort is only supported for text-only and filter-only queries")
        if k <= 0:
            return []
        prefer = self._pick_copies()
        stats = None
        if has_text and search_type == "dfs_query_then_fetch":
            stats = self._merge_stats(self._scatter("collect_stats", _prefer=prefer, query=query, operator=operator))
        vec = [float(x) for x in vector] if vector is not None else None
        results = self._scatter("query_phase", _prefer=prefer, query=query, k=k, operator=operator, vector=vec, ef=ef,
                                fusion=fusion, rrf_k=rrf_k, window=window, weights=list(weights),
                                filters=filters, sort=sort, stats=stats)
        mk = lambda h: Hit(h["id"], h["score"], None, h["parts"])
        if has_text and vec is not None:                                  # hybrid: merge each list, THEN fuse
            win = max(window or 100, k)
            text, vecs = self._ranked(results, "text", win), self._ranked(results, "vector", win)
            owner = {h["id"]: si for si, h in text + vecs}
            fused = MiniES._fuse([mk(h) for _, h in text], [mk(h) for _, h in vecs], k, fusion, rrf_k, tuple(weights))
            pairs = [(owner[h.id], h) for h in fused]
        elif sort_spec:
            pairs = [(si, mk(h)) for si, h in self._sorted(results, k, sort_spec)]
        elif has_text or vec is not None:
            pairs = [(si, mk(h)) for si, h in self._ranked(results, "single", k)]
        else:                                                             # filter-only, no sort: shard order
            pairs = [(si, mk(h)) for si, r in enumerate(results) for h in r["single"]][:k]
        return self._fetch(pairs, prefer)

    def _fetch(self, pairs, prefer=None) -> list[Hit]:
        """Fetch phase: sources for the winners only, from the shards that own them."""
        by_shard: dict[int, list] = {}
        for si, h in pairs:
            by_shard.setdefault(si, []).append(h.id)
        sources: dict = {}
        if by_shard:
            shards = sorted(by_shard)
            for r in self._scatter("fetch", shards=shards, per_shard={i: {"ids": by_shard[i]} for i in shards},
                                   _prefer=prefer):
                for doc_id, src in r["sources"]:
                    sources[doc_id] = src
        out = []
        for _, h in pairs:
            src = sources.get(h.id)
            if src is not None:                   # deleted between the two phases: drop it, like ES
                h.source = src
                out.append(h)
        return out

    def search_with_aggs(self, aggs: dict, query: str | None = None, k: int = 10, operator: str = "or",
                         vector=None, filters: dict | None = None, sort=None, **search_kwargs):
        if vector is not None:
            raise ValueError("aggregations are not supported together with a vector query")
        parse_aggs(aggs, self.dv_schema, self.max_buckets)
        if k <= 0:
            hits = []
        elif bool(query and query.strip()) or filters or sort:
            hits = self.search(query, k=k, operator=operator, filters=filters, sort=sort, **search_kwargs)
        else:                                                             # match-all: first k docs
            res = self._scatter("match_all", k=k)
            pairs = [(si, Hit(h["id"], 0.0, None, {})) for si, r in enumerate(res) for h in r["hits"]][:k]
            hits = self._fetch(pairs)
        return hits, self.aggregate(aggs, query, filters, operator)

    # ------------------------------------------------------------ aggregations / introspection
    def aggregate(self, aggs: dict, query: str | None = None, filters: dict | None = None,
                  operator: str = "or") -> dict:
        plan = parse_aggs(aggs, self.dv_schema, self.max_buckets)
        parts = self._scatter("agg_phase", aggs=aggs, query=query, filters=filters, operator=operator)
        merged = {name: agg.merge([agg.from_wire(p[name]) for p in parts]) for name, agg in plan.items()}
        return finalize_all(plan, merged)

    def terms(self, field: str, prefix: str = "", limit: int = 20) -> list[tuple[str, int]]:
        acc: dict[str, int] = {}
        for r in self._scatter("terms", field=field, prefix=prefix, limit=limit):
            for t, df in r["terms"]:
                acc[t] = acc.get(t, 0) + df
        return sorted(acc.items())[:limit]

    def analyze(self, text: str, which: str = "index") -> list[dict]:
        return self._read(0, "analyze", text=text, which=which)["tokens"]

    def scan_docs(self, batch: int = 500):
        """Yield every live doc (source + embedding) in batches: the input to reindex()."""
        for g in self.groups:
            ids = self._read(g.shard, "all_ids")["ids"]
            for b in range(0, len(ids), batch):
                docs = self._read(g.shard, "export", ids=ids[b:b + batch])["docs"]
                if docs:
                    yield docs

    def stats(self) -> dict:
        """Never fails wholesale: unreachable shards are reported, not hidden."""
        results, errors = self._scatter_tolerant("stats")
        ok = [r for r in results if r is not None]
        shards = []
        for i, r in enumerate(results):
            view = self.replication_view(self.groups[i])
            shards.append({**r, "replication": view} if r is not None else {"error": str(errors[i]), "replication": view})
        return {"num_shards": self.num_shards, "failed_shards": sorted(errors),
                "live_docs": sum(r["live_docs"] for r in ok),
                "doc_values": self.dv_schema, "vector": self.vec_cfg,
                "cache": _sum_numeric([r["cache"] for r in ok]), "shards": shards}

    def _broadcast(self, method: str) -> None:
        """Admin op on EVERY copy. A dead in-sync copy fails the call; a dead out-of-sync one is already known."""
        futs = [(g, ci, self._pool.submit(g.copies[ci].call, method))
                for g in self.groups for ci in range(len(g.copies))
                if ci in g.in_sync or ci not in g.suspect]            # don't wait on a copy already known dead
        errs = []
        for g, ci, f in futs:
            try:
                f.result()
            except ShardError as exc:
                if ci in g.in_sync:
                    errs.append((g.shard, ci, exc))
        if errs:
            raise ShardUnavailable(f"'{method}' failed on {[(s, c) for s, c, _ in errs]}: {errs[0][2]}")

    def flush(self):
        self._broadcast("flush")

    def commit(self):
        self._broadcast("commit")

    def force_merge(self):
        self._broadcast("force_merge")

    def clear_caches(self):
        self._broadcast("clear_caches")

    def close(self):
        self.stop_monitor()
        self._pool.shutdown(wait=False)
        self._repl_pool.shutdown(wait=False)
        self._probe_pool.shutdown(wait=False)
        for g in self.groups:
            for t in g.copies:
                t.close()
