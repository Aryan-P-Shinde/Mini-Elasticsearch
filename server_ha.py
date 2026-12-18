"""One member of a highly available coordinator group (several of these replace the single server_cluster.py):

  MINI_ES_NODE_ID=a MINI_ES_NODES=a=http://h1:9200,b=http://h2:9200,c=http://h3:9200 \\
  MINI_ES_SHARDS='http://s0:9300|http://s0r:9301,http://s1:9302|http://s1r:9303' \\
  MINI_ES_RAFT_DIR=/var/lib/mini-es/raft  uvicorn server_ha:app --port 9200

Run an odd number (3 tolerates 1 failure, 5 tolerates 2) and give every member the same MINI_ES_NODES and
MINI_ES_SHARDS. They elect one leader (Raft); only the leader acts on shards, the others answer clients with a
307 redirect to it (use `curl -L` / follow redirects; Raft endpoints live under /_raft, status at /_ha/status).
The members' view of each shard's primary, term and in-sync set is committed through Raft and persisted in
MINI_ES_RAFT_DIR, so a replacement leader can never promote a copy that missed acknowledged writes.

Env (besides the shard settings of server_cluster.py): MINI_ES_NODE_ID, MINI_ES_NODES (id=url,... INCLUDING this
member) | MINI_ES_RAFT_DIR (default: in memory only, which is NOT safe across restarts) |
MINI_ES_ELECTION_MIN / _MAX (default 1.0 / 2.0 seconds) | MINI_ES_HEARTBEAT (default 0.3) |
MINI_ES_RAFT_TIMEOUT (default 0.5, per peer RPC; keep it well under MINI_ES_ELECTION_MIN / 2).
"""
import os

from mini_es.api import create_app
from mini_es.cluster import HttpTransport
from mini_es.ha import Coordinator

node_id = os.environ["MINI_ES_NODE_ID"]
urls = dict(item.split("=", 1) for item in os.environ["MINI_ES_NODES"].split(",") if item.strip())
if node_id not in urls:
    raise SystemExit(f"MINI_ES_NODES must include this member ({node_id})")
_rpc = float(os.environ.get("MINI_ES_RPC_TIMEOUT", "30"))
_probe = float(os.environ.get("MINI_ES_PROBE_TIMEOUT", "2"))
shards = [[HttpTransport(u.strip(), _rpc, _probe) for u in group.split("|") if u.strip()]
          for group in os.environ["MINI_ES_SHARDS"].split(",") if group.strip()]
raft_dir = os.environ.get("MINI_ES_RAFT_DIR")
if raft_dir:
    os.makedirs(raft_dir, exist_ok=True)

coordinator = Coordinator(
    node_id, urls, shards,
    raft_path=os.path.join(raft_dir, f"{node_id}.raft.json") if raft_dir else None,
    election_timeout=(float(os.environ.get("MINI_ES_ELECTION_MIN", "1.0")),
                      float(os.environ.get("MINI_ES_ELECTION_MAX", "2.0"))),
    heartbeat=float(os.environ.get("MINI_ES_HEARTBEAT", "0.3")),
    monitor_secs=float(os.environ.get("MINI_ES_MONITOR_SECS", "2")),
    cluster_kwargs={"min_in_sync_copies": int(os.environ.get("MINI_ES_MIN_IN_SYNC", "1")),
                    "suspect_after": int(os.environ.get("MINI_ES_SUSPECT_AFTER", "2"))},
    raft_rpc_timeout=float(os.environ.get("MINI_ES_RAFT_TIMEOUT", "0.5")))
coordinator.start()
app = create_app(coordinator.cluster)
