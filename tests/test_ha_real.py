import os, shutil, signal, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import httpx
from mini_es.launcher import LocalCluster, PROJECT_ROOT, free_port
from test_analytics import make_docs


class Coordinators:
    """Three real server_ha.py processes in front of real shard processes."""

    def __init__(self, lc, tmp, n=3):
        self.lc, self.tmp = lc, tmp
        self.ids = [f"c{i}" for i in range(n)]
        self.ports = {c: free_port() for c in self.ids}
        self.urls = {c: f"http://127.0.0.1:{p}" for c, p in self.ports.items()}
        self.procs = {}

    def start(self, c):
        shards = ",".join("|".join(self.lc.url(i, k) for k in range(self.lc.replicas)) for i in range(self.lc.num_shards))
        env = {**os.environ, "MINI_ES_NODE_ID": c, "MINI_ES_NODES": ",".join(f"{k}={u}" for k, u in self.urls.items()),
               "MINI_ES_SHARDS": shards, "MINI_ES_RAFT_DIR": os.path.join(self.tmp, "raft"),
               "MINI_ES_ELECTION_MIN": "0.8", "MINI_ES_ELECTION_MAX": "1.6", "MINI_ES_HEARTBEAT": "0.2",
               "MINI_ES_RAFT_TIMEOUT": "0.3", "MINI_ES_MONITOR_SECS": "0.4", "MINI_ES_PROBE_TIMEOUT": "0.7",
               "PYTHONPATH": PROJECT_ROOT}
        log = open(os.path.join(self.tmp, f"{c}.log"), "ab")
        self.procs[c] = subprocess.Popen([sys.executable, "-m", "uvicorn", "server_ha:app", "--host", "127.0.0.1",
                                          "--port", str(self.ports[c]), "--log-level", "warning"],
                                         env=env, stdout=log, stderr=log, cwd=PROJECT_ROOT)
        deadline = time.time() + 40
        while time.time() < deadline:
            if self.procs[c].poll() is not None:
                raise RuntimeError(f"{c} exited:\n" + open(os.path.join(self.tmp, f"{c}.log")).read()[-1500:])
            try:
                if httpx.get(self.urls[c] + "/_ha/status", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.1)
        raise RuntimeError(f"{c} did not start")

    def status(self, c):
        try:
            return httpx.get(self.urls[c] + "/_ha/status", timeout=1).json()
        except httpx.HTTPError:
            return None

    def serving(self):
        out = [c for c in self.ids if self.procs.get(c) and self.procs[c].poll() is None
               and (self.status(c) or {}).get("serving")]
        return out

    def wait_serving(self, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            s = self.serving()
            if len(s) == 1:
                return s[0]
            time.sleep(0.1)
        raise AssertionError(f"no single serving leader: {[self.status(c) for c in self.ids]}")

    def kill(self, c):
        self.procs[c].kill(); self.procs[c].wait()

    def stop(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in self.procs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


def put(client, base, doc, retries=60):
    """A client that follows redirects and rides out a leader change (503 / refused) like a real one would."""
    last = None
    for _ in range(retries):
        try:
            r = client.put(f"{base}/docs/{doc['id']}", json={k: v for k, v in doc.items() if k != "id"})
            if r.status_code == 200:
                return True
            last = r.status_code
        except httpx.HTTPError as e:
            last = e.__class__.__name__
        time.sleep(0.1)
    raise AssertionError(f"write {doc['id']} never succeeded: {last}")


def test_real_coordinator_failover_keeps_every_acknowledged_write():
    env = {"MINI_ES_FIELDS": "title,body", "MINI_ES_BUFFER_DOCS": "50",
           "MINI_ES_DOC_VALUES": "price=float,qty=int,brand=keyword,created=date"}
    tmp = tempfile.mkdtemp()
    docs = make_docs(40)
    try:
        with LocalCluster(1, os.path.join(tmp, "data"), env, replicas=3) as lc:
            co = Coordinators(lc, tmp)
            for c in co.ids:
                co.start(c)
            leader = co.wait_serving()
            followers = [c for c in co.ids if c != leader]
            with httpx.Client(follow_redirects=True, timeout=10) as cl:
                for d in docs[:20]:
                    put(cl, co.urls[followers[0]], d)                    # written THROUGH a follower: 307 -> leader
                r = httpx.get(co.urls[followers[0]] + "/_ha/status", timeout=2).json()
                assert r["leader_url"] == co.urls[leader] and not r["serving"]
                raw = httpx.put(co.urls[followers[0]] + "/docs/zz", json={"title": "t", "body": "b"}, timeout=5)
                assert raw.status_code == 307 and raw.headers["location"].startswith(co.urls[leader])

                t0 = time.time()
                co.kill(leader)                                          # kill -9 the leading coordinator
                for d in docs[20:30]:
                    put(cl, co.urls[followers[1]], d)
                took = time.time() - t0
                new = co.wait_serving()
                print(f"   leader killed; first write through the survivors succeeded after {took:.1f} s")
                assert new != leader and took < 20

                lc.kill(0, 0)                                            # now the shard primary dies too
                for d in docs[30:]:
                    put(cl, co.urls[new], d)
                st = httpx.get(co.urls[new] + "/_ha/status", timeout=2).json()
                assert st["shards"][0]["primary"] != 0 and st["shards"][0]["term"] >= 1, st["shards"]

                co.start(leader)                                         # the killed coordinator comes back
                deadline = time.time() + 20
                while time.time() < deadline:
                    s = co.status(leader)
                    if s and s["leader_url"] == co.urls[new] and not s["serving"]:
                        break
                    time.sleep(0.2)
                s = co.status(leader)
                assert s["leader_url"] == co.urls[new] and s["role"] == "follower", s

                got = {d["id"] for d in docs if cl.get(f"{co.urls[leader]}/docs/{d['id']}").status_code == 200}
                assert got == {d["id"] for d in docs}, f"lost: {sorted({d['id'] for d in docs} - got)[:5]}"
                found = cl.post(co.urls[leader] + "/_search", json={"query": "widget", "k": 5}).json()
                assert len(found["hits"]) == 5                          # a follower serves reads by redirecting too
            co.stop()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
