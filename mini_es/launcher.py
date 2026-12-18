"""Run shard processes locally.

  python -m mini_es.launcher --shards 3 --replicas 2 --data ./data --port 9200

starts 3 x 2 shard processes (ports picked automatically, data in ./data/shard0..2 and shard0_r1..2_r1),
a coordinator API on :9200 and a background health monitor that fails over and heals. Engine settings come from the MINI_ES_* env vars and are
passed to every shard identically. Also usable as a library (tests do this):
`with LocalCluster(3, tmpdir) as lc: cluster = lc.cluster()`.
"""
import argparse
import os
import signal
import socket
import subprocess
import sys
import time

import httpx

from .cluster import Cluster, HttpTransport

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalCluster:
    """num_shards x replicas shard processes. Copy 0 of shard i lives in `shard{i}` (data dir), copy c>0 in
    `shard{i}_r{c}`; every method takes the shard number and (optionally) the copy number."""

    def __init__(self, num_shards: int, data_dir: str, engine_env: dict | None = None,
                 host: str = "127.0.0.1", replicas: int = 1):
        self.num_shards, self.replicas, self.data_dir, self.host = num_shards, replicas, data_dir, host
        self.engine_env = {"MINI_ES_HISTORY_OPS": "10000", **(engine_env or {})}   # op history for catch-up
        self.ports = [free_port() for _ in range(num_shards * replicas)]
        self.procs: list[subprocess.Popen | None] = [None] * (num_shards * replicas)
        os.makedirs(data_dir, exist_ok=True)

    def _p(self, i: int, c: int) -> int:
        return i * self.replicas + c

    def dir(self, i: int, c: int = 0) -> str:
        return os.path.join(self.data_dir, f"shard{i}" if c == 0 else f"shard{i}_r{c}")

    def url(self, i: int, c: int = 0) -> str:
        return f"http://{self.host}:{self.ports[self._p(i, c)]}"

    def _log_path(self, i: int, c: int = 0) -> str:
        return self.dir(i, c) + ".log"

    def start_shard(self, i: int, c: int = 0, timeout: float = 40.0) -> None:
        p = self._p(i, c)
        env = {**os.environ, **self.engine_env,
               "MINI_ES_PATH": self.dir(i, c),
               "MINI_ES_SHARD_ID": str(i), "MINI_ES_NUM_SHARDS": str(self.num_shards),
               "MINI_ES_HOST": self.host, "MINI_ES_PORT": str(self.ports[p]),
               "PYTHONPATH": PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
        with open(self._log_path(i, c), "ab") as log:
            self.procs[p] = subprocess.Popen([sys.executable, "-m", "mini_es.shard_server"], env=env,
                                             stdout=log, stderr=log, cwd=PROJECT_ROOT)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.procs[p].poll() is not None:
                raise RuntimeError(f"shard {i} copy {c} exited early:\n{self._tail(i, c)}")
            try:
                if httpx.get(self.url(i, c) + "/shard/_health", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.1)
        raise RuntimeError(f"shard {i} copy {c} not healthy after {timeout}s:\n{self._tail(i, c)}")

    def _tail(self, i: int, c: int = 0) -> str:
        try:
            with open(self._log_path(i, c), "rb") as f:
                return f.read()[-2000:].decode(errors="replace")
        except OSError:
            return ""

    def start(self) -> "LocalCluster":
        for i in range(self.num_shards):
            for c in range(self.replicas):
                self.start_shard(i, c)
        return self

    def kill(self, i: int, c: int = 0) -> None:
        """kill -9: no graceful shutdown, no final commit (crash simulation)."""
        p = self.procs[self._p(i, c)]
        if p and p.poll() is None:
            p.kill()
            p.wait()

    def pause(self, i: int, c: int = 0) -> None:
        """SIGSTOP: the process stays alive and keeps its socket open but never answers (a hung node)."""
        p = self.procs[self._p(i, c)]
        if p and p.poll() is None:
            p.send_signal(signal.SIGSTOP)

    def resume(self, i: int, c: int = 0) -> None:
        p = self.procs[self._p(i, c)]
        if p and p.poll() is None:
            p.send_signal(signal.SIGCONT)

    def stop_shard(self, i: int, c: int = 0, timeout: float = 20.0) -> None:
        """SIGTERM: uvicorn shuts down gracefully and the shard commits."""
        p = self.procs[self._p(i, c)]
        if p and p.poll() is None:
            p.send_signal(signal.SIGCONT)                # a paused process would never see the SIGTERM
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def restart(self, i: int, c: int = 0) -> None:
        self.stop_shard(i, c)
        self.start_shard(i, c)

    def stop(self) -> None:
        for i in range(self.num_shards):
            for c in range(self.replicas):
                self.stop_shard(i, c)

    def cluster(self, timeout: float = 30.0, probe_timeout: float = 2.0, **kw) -> Cluster:
        return Cluster([[HttpTransport(self.url(i, c), timeout, probe_timeout) for c in range(self.replicas)]
                        for i in range(self.num_shards)], **kw)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def main() -> None:
    import uvicorn
    from .api import create_app
    ap = argparse.ArgumentParser(description="Start local shard processes + a coordinator API")
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--replicas", type=int, default=1, help="copies per shard (1 = no replication)")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9200)
    args = ap.parse_args()
    lc = LocalCluster(args.shards, args.data, host=args.host, replicas=args.replicas).start()
    cluster = lc.cluster()
    cluster.start_monitor(2.0)
    try:
        for i in range(args.shards):
            for c in range(args.replicas):
                print(f"shard {i} copy {c}: {lc.url(i, c)}  pid={lc.procs[lc._p(i, c)].pid}  data={lc.dir(i, c)}", flush=True)
        uvicorn.run(create_app(cluster), host=args.host, port=args.port, log_level="warning")
    finally:
        cluster.close()
        lc.stop()


if __name__ == "__main__":
    main()
