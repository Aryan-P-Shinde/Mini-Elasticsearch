"""Coordinator for shard processes you started yourself (python -m mini_es.shard_server, one per shard copy):

  MINI_ES_SHARDS="http://h1:9301|http://h2:9301,http://h3:9302|http://h4:9302" \
      uvicorn server_cluster:app --port 9200

`,` separates SHARDS (this order is the shard numbering: shard 0 first), `|` separates the COPIES of one
shard (the first one starts as primary). One URL per shard = no replication. Each shard verifies it was
started as that slot and the coordinator refuses to start if they don't line up.

Env: MINI_ES_SHARDS (required) | MINI_ES_MIN_IN_SYNC (default 1) | MINI_ES_MONITOR_SECS (default 2; the
background failover/heal loop, only started when some shard has replicas) | MINI_ES_RPC_TIMEOUT (default 30,
seconds for a data call) | MINI_ES_PROBE_TIMEOUT (default 2, seconds for the liveness ping) |
MINI_ES_SUSPECT_AFTER (default 2: consecutive ping timeouts before a copy is declared dead).
Run exactly ONE of these per cluster; for several, with leader election and failover, use server_ha.py.
"""
import os

from mini_es.api import create_app
from mini_es.cluster import Cluster, HttpTransport

_rpc = float(os.environ.get("MINI_ES_RPC_TIMEOUT", "30"))
_probe = float(os.environ.get("MINI_ES_PROBE_TIMEOUT", "2"))
shards = [[HttpTransport(u.strip(), _rpc, _probe) for u in group.split("|") if u.strip()]
          for group in os.environ["MINI_ES_SHARDS"].split(",") if group.strip()]
cluster = Cluster(shards, min_in_sync_copies=int(os.environ.get("MINI_ES_MIN_IN_SYNC", "1")),
                  suspect_after=int(os.environ.get("MINI_ES_SUSPECT_AFTER", "2")))
if any(len(copies) > 1 for copies in shards):
    cluster.start_monitor(float(os.environ.get("MINI_ES_MONITOR_SECS", "2")))
app = create_app(cluster)
